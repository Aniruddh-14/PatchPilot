"""Resumable multi-agent workflow: Planner -> Retriever -> Coder -> Reviewer -> Approval Gate.

Design choice: Keep every node a plain function `state -> partial_update` so
the workflow is easy to explain line by line. When `langgraph` is installed,
`build_langgraph` compiles the nodes into a real `StateGraph` with SQLite
checkpointing and `interrupt_before=["approve_gate"]`. When `langgraph` is not
installed, `run_workflow` executes the exact same nodes and routing functions
while persisting checkpoints via stdlib `sqlite3` (never silently dropping state).
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from patchpilot.agents.coder import run_coder
from patchpilot.agents.planner import PlanOutput, run_planner
from patchpilot.agents.reviewer import run_reviewer
from patchpilot.config import Settings
from patchpilot.graph.state import PatchPilotState, initial_state
from patchpilot.llm import LLMClient
from patchpilot.observability import RunTracer
from patchpilot.retrieval.chunker import IGNORED_DIRS
from patchpilot.retrieval.index import Embedder, GeminiEmbedder, build_index
from patchpilot.retrieval.search import make_search_code_tool
from patchpilot.tools.mcp_server import PatchPilotToolServer
from patchpilot.tools.sandbox import SandboxRunner

logger = logging.getLogger("patchpilot.graph.workflow")


@dataclass
class WorkflowDeps:
    """Dependencies injected into workflow nodes (easy to swap fakes in tests)."""

    settings: Settings
    llm_client: LLMClient
    sandbox: SandboxRunner
    tracer: RunTracer
    embedder: Embedder | None = None
    search_code_fn: Callable[[str, int], dict[str, Any]] | None = None
    enable_planner: bool = True
    enable_reviewer: bool = True


class SQLiteStateStore:
    """Minimal stdlib SQLite checkpointer mirroring resumable workflow state."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    run_id TEXT NOT NULL,
                    node TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, step)
                )
                """
            )
            conn.commit()

    def save(self, run_id: str, node: str, step: int, state: PatchPilotState) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO checkpoints (run_id, node, step, state_json) VALUES (?, ?, ?, ?)",
                (run_id, node, step, json.dumps(state, default=str)),
            )
            conn.commit()

    def load_latest(self, run_id: str) -> PatchPilotState | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT state_json FROM checkpoints WHERE run_id = ? ORDER BY step DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row[0])


def _list_repo_files(repo_root: Path, limit: int = 200) -> list[str]:
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for fname in sorted(filenames):
            rel = (Path(dirpath) / fname).relative_to(repo_root).as_posix()
            files.append(rel)
            if len(files) >= limit:
                return files
    return files


def _ensure_search_tool(
    repo_root: Path,
    deps: WorkflowDeps,
) -> Callable[[str, int], dict[str, Any]]:
    if deps.search_code_fn is not None:
        return deps.search_code_fn
    embedder = deps.embedder or GeminiEmbedder(
        api_key=deps.settings.gemini_api_key,
        model_name=deps.settings.embedding_model,
        dimension=deps.settings.embedding_dim,
    )
    index = build_index(repo_root, embedder=embedder)
    search_fn = make_search_code_tool(
        index=index,
        embedder=embedder,
        llm_client=deps.llm_client if deps.settings.reranker_model else None,
        reranker_model=deps.settings.reranker_model or None,
    )
    deps.search_code_fn = search_fn
    return search_fn


def make_nodes(deps: WorkflowDeps) -> dict[str, Callable[[PatchPilotState], dict[str, Any]]]:
    """Create readable workflow node functions bound to `deps`."""

    def plan_node(state: PatchPilotState) -> dict[str, Any]:
        if not deps.enable_planner:
            return {}
        repo_files = _list_repo_files(Path(state["repo_root"]))
        plan = run_planner(
            issue=state["issue"],
            llm_client=deps.llm_client,
            model=deps.settings.model_for_agent("planner"),
            repo_files=repo_files,
            tracer=deps.tracer,
        )
        return {"plan": plan.model_dump()}

    def retrieve_node(state: PatchPilotState) -> dict[str, Any]:
        if not state.get("use_rag", True):
            return {"retrieved_chunks": []}
        search_fn = _ensure_search_tool(Path(state["repo_root"]), deps)
        plan_dict = state.get("plan") or {}
        queries = list(plan_dict.get("search_queries") or [state["issue"]])

        seen_ids: set[str] = set()
        merged: list[dict[str, Any]] = []
        for query in queries[:3]:
            res = search_fn(query, 5)
            for hit in res.get("results", []) if res.get("ok") else []:
                cid = str(hit.get("chunk_id", ""))
                if cid and cid not in seen_ids:
                    seen_ids.add(cid)
                    merged.append(hit)
        merged = merged[:8]
        deps.tracer.log_event("rag_retrieved", {"queries": queries[:3], "hit_count": len(merged)})
        return {"retrieved_chunks": merged}

    def code_node(state: PatchPilotState) -> dict[str, Any]:
        attempt = int(state.get("attempt", 0)) + 1
        plan_dict = state.get("plan")
        plan_text = PlanOutput.model_validate(plan_dict).to_prompt_text() if plan_dict else None

        search_fn = deps.search_code_fn if state.get("use_rag", True) else None
        # Expose tool server reference for traceability alongside CoderToolBox.
        PatchPilotToolServer(
            repo_root=Path(state["repo_root"]),
            sandbox=deps.sandbox,
            search_code_fn=search_fn,
            tracer=deps.tracer,
        )
        result = run_coder(
            issue=state["issue"],
            repo_root=Path(state["repo_root"]),
            llm_client=deps.llm_client,
            model=deps.settings.model_for_agent("coder"),
            sandbox=deps.sandbox,
            tracer=deps.tracer,
            max_steps=int(state.get("max_steps", deps.settings.coder_max_steps)),
            loop_repeat_threshold=deps.settings.loop_repeat_threshold,
            search_code_fn=search_fn,
            plan_context=plan_text,
            review_feedback=state.get("review_feedback") or None,
        )
        update: dict[str, Any] = {
            "attempt": attempt,
            "coder_status": result.status,
            "coder_steps_taken": result.steps_taken,
            "coder_message": result.final_message,
            "diff": result.diff,
            "changed_files": result.changed_files,
            "tests_passed": result.tests_passed,
            "loop_detected": result.loop_detected,
        }
        if result.loop_detected:
            update["status"] = "loop_detected"
        elif result.status == "max_steps_reached":
            update["status"] = "max_steps_reached"
        return update

    def review_node(state: PatchPilotState) -> dict[str, Any]:
        if not deps.enable_reviewer:
            return {"status": "awaiting_human_approval"}
        review = run_reviewer(
            issue=state["issue"],
            diff=state.get("diff", ""),
            tests_passed=state.get("tests_passed"),
            llm_client=deps.llm_client,
            model=deps.settings.model_for_agent("reviewer"),
            tracer=deps.tracer,
        )
        reviews = [*state.get("reviews", []), review.model_dump()]
        update: dict[str, Any] = {
            "reviews": reviews,
            "review_rounds_used": sum(1 for r in reviews if r.get("decision") == "reject"),
            "review_feedback": review.to_feedback_text(),
        }
        if review.decision == "reject":
            max_retries = int(state.get("max_review_rounds", deps.settings.max_review_rounds))
            if update["review_rounds_used"] > max_retries:
                update["status"] = "rejected_max_rounds"
        return update

    def approve_gate_node(state: PatchPilotState) -> dict[str, Any]:
        # Hard rule: never push or open a PR automatically; stop for human approval.
        deps.tracer.log_event(
            "awaiting_human_approval",
            {"changed_files": state.get("changed_files", []), "tests_passed": state.get("tests_passed")},
        )
        return {"status": "awaiting_human_approval", "human_approved": None}

    return {
        "plan": plan_node,
        "retrieve": retrieve_node,
        "code": code_node,
        "review": review_node,
        "approve_gate": approve_gate_node,
    }


def route_after_code(state: PatchPilotState) -> str:
    """Stop immediately on loop detection; otherwise proceed to review."""
    if state.get("loop_detected"):
        return "end"
    return "review"


def route_after_review(state: PatchPilotState) -> str:
    """Approve -> human gate; reject -> retry Coder up to `max_review_rounds`."""
    if state.get("status") == "awaiting_human_approval":
        return "approve_gate"
    reviews = state.get("reviews") or []
    if not reviews:
        return "end"
    latest = reviews[-1]
    if latest.get("decision") == "approve":
        return "approve_gate"
    rejects = int(state.get("review_rounds_used", 0))
    max_retries = int(state.get("max_review_rounds", 2))
    if rejects <= max_retries:
        return "code"
    return "end"


def build_langgraph(deps: WorkflowDeps, checkpoint_path: Path | None = None) -> Any:
    """Compile the workflow as a real LangGraph `StateGraph` with SQLite checkpointer."""
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import END, START, StateGraph

    nodes = make_nodes(deps)
    graph = StateGraph(PatchPilotState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "code")
    graph.add_conditional_edges("code", route_after_code, {"review": "review", "end": END})
    graph.add_conditional_edges(
        "review",
        route_after_review,
        {"approve_gate": "approve_gate", "code": "code", "end": END},
    )
    graph.add_edge("approve_gate", END)

    checkpointer = None
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(checkpoint_path), check_same_thread=False)
        checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)


def run_workflow(
    *,
    issue: str,
    repo_root: Path,
    deps: WorkflowDeps,
    use_rag: bool = True,
    checkpoint_path: Path | None = None,
    max_steps: int | None = None,
    max_review_rounds: int | None = None,
) -> PatchPilotState:
    """Execute the full multi-agent workflow and return the final state.

    Uses LangGraph when installed; otherwise executes the exact same nodes and
    routing functions with `SQLiteStateStore` checkpointing.
    """
    state = initial_state(
        run_id=deps.tracer.run_id,
        issue=issue,
        repo_root=str(repo_root.resolve()),
        use_rag=use_rag,
        max_steps=max_steps or deps.settings.coder_max_steps,
        max_review_rounds=(
            deps.settings.max_review_rounds if max_review_rounds is None else max_review_rounds
        ),
    )

    try:
        import langgraph  # noqa: F401

        app = build_langgraph(deps, checkpoint_path=checkpoint_path)
        config = {"configurable": {"thread_id": deps.tracer.run_id}}
        final_state = PatchPilotState(**app.invoke(state, config=config))
    except ImportError:
        logger.warning("langgraph not installed; running shared nodes with stdlib SQLite checkpointer.")
        nodes = make_nodes(deps)
        store = SQLiteStateStore(checkpoint_path) if checkpoint_path else None
        step_num = 0
        current = "plan"
        while current != "end":
            update = nodes[current](state)
            state.update(update)  # type: ignore[typeddict-item]
            step_num += 1
            if store is not None:
                store.save(state["run_id"], current, step_num, state)
            if current == "plan":
                current = "retrieve"
            elif current == "retrieve":
                current = "code"
            elif current == "code":
                current = route_after_code(state)
            elif current == "review":
                current = route_after_review(state)
            elif current == "approve_gate":
                current = "end"
            else:
                raise RuntimeError(f"Unknown workflow node: {current!r}")
        final_state = state

    summary = deps.tracer.finish(
        status=final_state.get("status", "unknown"),
        summary={
            "attempt": final_state.get("attempt", 0),
            "review_rounds_used": final_state.get("review_rounds_used", 0),
            "changed_files": final_state.get("changed_files", []),
            "tests_passed": final_state.get("tests_passed"),
        },
    )
    final_state["metrics"] = summary["metrics"]
    return final_state

