"""Minimal Streamlit UI for PatchPilot (extended incrementally across Phases 1–4).

Design choice: Keep pure helper functions (`validate_repo_path`, `load_trace_steps`,
`run_coder_session`) separate from Streamlit rendering so the logic is unit-testable
without a browser. Steps are read from `RunTracer`'s JSONL log so later phases
(RAG chunks, Planner, Reviewer, PR approval gate) plug into the same timeline
instead of rebuilding the page.

Run with:
    streamlit run patchpilot/app/ui.py
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from patchpilot.agents.coder import CoderResult, run_coder
from patchpilot.config import Settings, load_settings
from patchpilot.llm import LLMClient, build_llm_client
from patchpilot.observability import RunTracer
from patchpilot.tools.git_tools import clone_clean_repo
from patchpilot.tools.sandbox import (
    DockerSandbox,
    SandboxConfig,
    SandboxRunner,
    is_docker_available,
)


@dataclass(frozen=True)
class TraceStep:
    """Normalized view of one event from a run's JSONL trace log."""

    event_type: str
    summary: str
    details: dict[str, Any]
    ok: bool | None = None


@dataclass
class SessionOutput:
    """Everything the UI displays after running PatchPilot."""

    run_id: str
    workspace_path: str
    result: CoderResult
    steps: list[TraceStep]
    metrics: dict[str, Any]
    trace_path: str
    initial_hits: list[dict[str, Any]] | None = None
    plan: dict[str, Any] | None = None
    reviews: list[dict[str, Any]] | None = None
    workflow_status: str | None = None


def validate_repo_path(raw_path: str) -> tuple[Path | None, str | None]:
    """Validate that the supplied path points to an existing local Git repository."""
    cleaned = raw_path.strip()
    if not cleaned:
        return None, "Repository path is required."
    path = Path(cleaned).expanduser().resolve()
    if not path.exists():
        return None, f"Repository path does not exist: {path}"
    if not path.is_dir():
        return None, f"Repository path is not a directory: {path}"
    if not (path / ".git").exists():
        return None, f"Directory is not a Git repository (missing .git): {path}"
    return path, None


def load_trace_steps(trace_path: Path) -> list[TraceStep]:
    """Parse a `RunTracer` JSONL file into ordered `TraceStep` records for display."""
    if not trace_path.exists():
        return []
    steps: list[TraceStep] = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        event_type = str(event.get("event_type", "event"))
        if event_type == "tool_call":
            tool_name = event.get("tool_name", "unknown")
            ok = bool(event.get("ok", False))
            latency = event.get("latency_seconds", 0.0)
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary=f"Tool `{tool_name}` ({'ok' if ok else 'error'}, {latency}s)",
                    details={
                        "arguments": event.get("arguments", {}),
                        "result": event.get("result_preview", ""),
                    },
                    ok=ok,
                )
            )
        elif event_type == "llm_call":
            agent = event.get("agent", "agent")
            model = event.get("model", "")
            calls = event.get("tool_calls", [])
            action_note = f" -> {', '.join(calls)}" if calls else " -> final answer"
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary=f"LLM `{agent}` ({model}){action_note}",
                    details={
                        "input_tokens": event.get("input_tokens", 0),
                        "output_tokens": event.get("output_tokens", 0),
                        "estimated_cost_usd": event.get("estimated_cost_usd", 0.0),
                        "latency_seconds": event.get("latency_seconds", 0.0),
                    },
                    ok=True,
                )
            )
        elif event_type == "plan_created":
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary="Planner generated repair plan",
                    details={
                        "hypothesis": event.get("hypothesis", ""),
                        "steps": event.get("steps", []),
                        "search_queries": event.get("search_queries", []),
                        "target_files_hint": event.get("target_files_hint", []),
                    },
                    ok=True,
                )
            )
        elif event_type == "review_completed":
            decision = str(event.get("decision", "reject"))
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary=f"Reviewer verdict: `{decision}`",
                    details={
                        "decision": decision,
                        "tests_pass": event.get("tests_pass"),
                        "diff_minimal": event.get("diff_minimal"),
                        "no_unrelated_changes": event.get("no_unrelated_changes"),
                        "matches_issue": event.get("matches_issue"),
                        "reasons": event.get("reasons", []),
                    },
                    ok=(decision == "approve"),
                )
            )
        elif event_type == "awaiting_human_approval":
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary="Paused at human approval gate (no push performed)",
                    details={
                        "changed_files": event.get("changed_files", []),
                        "tests_passed": event.get("tests_passed"),
                    },
                    ok=True,
                )
            )
        elif event_type == "loop_detected":
            steps.append(
                TraceStep(
                    event_type=event_type,
                    summary=f"Loop detected on `{event.get('tool_name', '')}`",
                    details={"arguments": event.get("arguments", {})},
                    ok=False,
                )
            )
    return steps


def run_coder_session(
    *,
    repo_path: Path,
    issue: str,
    settings: Settings,
    model_override: str | None = None,
    max_steps: int | None = None,
    llm_client: LLMClient | None = None,
    sandbox: SandboxRunner | None = None,
    keep_workspace: bool = True,
    use_rag: bool = False,
    embedder: Any | None = None,
    multi_agent: bool = False,
) -> SessionOutput:
    """Clone into a clean temp workspace, run single- or multi-agent PatchPilot, return UI data.

    Always clones into a fresh temp directory so the user's source repo stays
    untouched and embedded Git credentials are stripped before sandbox mounting.
    """
    if not issue.strip():
        raise ValueError("Issue description must not be empty.")

    if sandbox is None:
        docker_ok, reason = is_docker_available()
        if not docker_ok:
            raise RuntimeError(
                f"Docker sandbox is not available ({reason}). "
                "Start Docker Desktop and build docker/sandbox.Dockerfile first."
            )
        sandbox = DockerSandbox(
            SandboxConfig(
                image=settings.sandbox_image,
                timeout_seconds=settings.sandbox_timeout_seconds,
                memory_limit=settings.sandbox_memory_limit,
                cpus=settings.sandbox_cpus,
                pids_limit=settings.sandbox_pids_limit,
                tmpfs_mb=settings.sandbox_tmpfs_mb,
            )
        )

    client = llm_client or build_llm_client(settings)
    if model_override and model_override.strip():
        settings = settings.model_copy(update={"coder_model": model_override.strip()})
    model = settings.model_for_agent("coder")
    step_limit = max_steps or settings.coder_max_steps

    temp_root = Path(tempfile.mkdtemp(prefix="patchpilot_ui_"))
    workspace = temp_root / "repo"
    clone_res = clone_clean_repo(repo_path, workspace)
    if not clone_res["ok"]:
        shutil.rmtree(temp_root, ignore_errors=True)
        raise RuntimeError(f"Failed to prepare clean repo copy: {clone_res['error']}")

    # Strip any local .env accidentally committed/present so the sandbox never receives secrets.
    env_file = workspace / ".env"
    if env_file.exists():
        env_file.unlink()

    tracer = RunTracer(run_name="ui-multi-agent" if multi_agent else "ui-coder", settings=settings)
    initial_hits: list[dict[str, Any]] | None = None
    plan: dict[str, Any] | None = None
    reviews: list[dict[str, Any]] | None = None
    workflow_status: str | None = None
    try:
        if multi_agent:
            from patchpilot.graph.workflow import WorkflowDeps, run_workflow

            deps = WorkflowDeps(
                settings=settings,
                llm_client=client,
                sandbox=sandbox,
                tracer=tracer,
                embedder=embedder,
            )
            ckpt_path = settings.trace_log_dir / "checkpoints.sqlite"
            final_state = run_workflow(
                issue=issue,
                repo_root=workspace,
                deps=deps,
                use_rag=use_rag,
                checkpoint_path=ckpt_path,
                max_steps=step_limit,
            )
            plan = final_state.get("plan")
            reviews = final_state.get("reviews", [])
            workflow_status = final_state.get("status")
            if use_rag:
                initial_hits = final_state.get("retrieved_chunks", [])
            result = CoderResult(
                status=final_state.get("coder_status", "completed"),  # type: ignore[arg-type]
                steps_taken=int(final_state.get("coder_steps_taken", 0)),
                final_message=str(final_state.get("coder_message", "")),
                diff=str(final_state.get("diff", "")),
                changed_files=list(final_state.get("changed_files", [])),
                tests_passed=final_state.get("tests_passed"),
                loop_detected=bool(final_state.get("loop_detected", False)),
            )
            metrics = final_state.get("metrics", tracer.metrics.to_dict())
        else:
            search_code_fn = None
            if use_rag:
                from patchpilot.retrieval.index import GeminiEmbedder, build_index
                from patchpilot.retrieval.search import make_search_code_tool

                rag_embedder = embedder or GeminiEmbedder(
                    api_key=settings.gemini_api_key,
                    model_name=settings.embedding_model,
                    dimension=settings.embedding_dim,
                )
                index = build_index(workspace, embedder=rag_embedder)
                search_code_fn = make_search_code_tool(index=index, embedder=rag_embedder)
                initial = search_code_fn(issue, 5)
                initial_hits = initial.get("results", []) if initial.get("ok") else []
                tracer.log_event(
                    "rag_indexed",
                    {"chunks": len(index.chunks), "initial_hits": len(initial_hits)},
                )

            result = run_coder(
                issue=issue,
                repo_root=workspace,
                llm_client=client,
                model=model,
                sandbox=sandbox,
                tracer=tracer,
                max_steps=step_limit,
                loop_repeat_threshold=settings.loop_repeat_threshold,
                search_code_fn=search_code_fn,
            )
            summary = tracer.finish(
                status=result.status,
                summary={"changed_files": result.changed_files, "tests_passed": result.tests_passed},
            )
            metrics = summary["metrics"]
            workflow_status = result.status
    except Exception as exc:
        tracer.finish(status="error", summary={"error": str(exc)})
        if not keep_workspace:
            shutil.rmtree(temp_root, ignore_errors=True)
        raise

    steps = load_trace_steps(tracer.log_path)
    if not keep_workspace:
        shutil.rmtree(temp_root, ignore_errors=True)

    return SessionOutput(
        run_id=tracer.run_id,
        workspace_path=str(workspace),
        result=result,
        steps=steps,
        metrics=metrics,
        trace_path=str(tracer.log_path),
        initial_hits=initial_hits,
        plan=plan,
        reviews=reviews,
        workflow_status=workflow_status,
    )


def _render_sidebar(settings: Settings) -> tuple[str, int, bool, bool]:
    """Render shared settings controls reused across all phases."""
    import streamlit as st

    with st.sidebar:
        st.header("Configuration")
        multi_agent = st.checkbox(
            "Multi-agent workflow (Plan → RAG → Code → Review)",
            value=True,
            help="Runs Planner, Retriever, Coder (max 15 steps), and rubric Reviewer (max 2 retries).",
        )
        model = st.text_input("Coder model", value=settings.model_for_agent("coder"))
        max_steps = st.number_input(
            "Max steps",
            min_value=1,
            max_value=50,
            value=settings.coder_max_steps,
            step=1,
        )
        use_rag = st.checkbox(
            "Enable RAG (search_code)",
            value=True,
            help="Build hybrid BM25 + vector index and expose search_code to the Coder.",
        )
        st.divider()
        docker_ok, docker_msg = is_docker_available()
        if docker_ok:
            st.success(f"Docker running ({docker_msg})")
        else:
            st.error("Docker daemon stopped — sandbox unavailable.")
        if settings.gemini_api_key:
            st.success("GEMINI_API_KEY configured")
        else:
            st.warning("GEMINI_API_KEY missing in .env")
        st.caption(f"Trace logs: `{settings.trace_log_dir}`")
    return model, int(max_steps), use_rag, multi_agent


def _render_plan(plan: dict[str, Any] | None) -> None:
    """Render Phase 3 Planner JSON output."""
    import streamlit as st

    if not plan:
        return
    st.subheader("Planner Output")
    st.markdown(f"**Hypothesis:** {plan.get('hypothesis', '')}")
    steps = plan.get("steps", [])
    if steps:
        st.markdown("**Steps:**")
        for idx, step in enumerate(steps, start=1):
            st.write(f"{idx}. {step}")
    hints = plan.get("target_files_hint", [])
    queries = plan.get("search_queries", [])
    if hints:
        st.caption("Likely files: " + ", ".join(f"`{h}`" for h in hints))
    if queries:
        st.caption("Search queries: " + ", ".join(f"`{q}`" for q in queries))


def _render_reviews(reviews: list[dict[str, Any]] | None) -> None:
    """Render Phase 3 Reviewer rubric rounds."""
    import streamlit as st

    if not reviews:
        return
    st.subheader("Reviewer Rubric")
    for idx, rev in enumerate(reviews, start=1):
        decision = str(rev.get("decision", "reject"))
        with st.expander(f"Round {idx}: `{decision.upper()}`", expanded=(idx == len(reviews))):
            cols = st.columns(4)
            cols[0].metric("Tests pass", "Yes" if rev.get("tests_pass") else "No")
            cols[1].metric("Diff minimal", "Yes" if rev.get("diff_minimal") else "No")
            cols[2].metric("No unrelated", "Yes" if rev.get("no_unrelated_changes") else "No")
            cols[3].metric("Matches issue", "Yes" if rev.get("matches_issue") else "No")
            reasons = rev.get("reasons", [])
            if reasons:
                st.markdown("**Reasons:**")
                for reason in reasons:
                    st.write(f"- {reason}")


def _render_retrieved_chunks(hits: list[dict[str, Any]] | None) -> None:
    """Render Phase 2 hybrid RAG search hits with ranks and code snippets."""
    import streamlit as st

    if hits is None:
        return
    st.subheader("Retrieved Code (RAG)")
    if not hits:
        st.info("No matching code chunks returned.")
        return

    for rank, hit in enumerate(hits, start=1):
        label = (
            f"#{rank} `{hit['path']}:{hit['start_line']}-{hit['end_line']}` "
            f"({hit['symbol']}) · score `{hit['score']:.4f}`"
        )
        with st.expander(label, expanded=rank == 1):
            st.caption(
                f"BM25 rank: `{hit.get('bm25_rank')}` · "
                f"Dense rank: `{hit.get('dense_rank')}` · "
                f"Reranked: `{hit.get('reranked', False)}`"
            )
            st.code(hit.get("content", ""), language="python")


def _render_steps(steps: list[TraceStep]) -> None:
    """Render the ordered agent/tool timeline (reused and enriched in Phases 2–4)."""
    import streamlit as st

    st.subheader("Execution Steps")
    if not steps:
        st.info("No trace steps recorded.")
        return

    for idx, step in enumerate(steps, start=1):
        expanded = step.event_type == "tool_call"
        with st.expander(f"{idx}. {step.summary}", expanded=expanded):
            if step.event_type == "tool_call":
                st.markdown("**Arguments**")
                st.json(step.details.get("arguments", {}))
                st.markdown("**Result**")
                raw_result = str(step.details.get("result", ""))
                try:
                    st.json(json.loads(raw_result))
                except json.JSONDecodeError:
                    st.code(raw_result or "(empty)")
            else:
                st.json(step.details)


def _render_output(output: SessionOutput) -> None:
    """Render summary metrics, plan, RAG hits, reviewer rubric, steps, and diff."""
    import streamlit as st

    res = output.result
    m = output.metrics
    cols = st.columns(5)
    cols[0].metric("Status", output.workflow_status or res.status)
    cols[1].metric("Steps", res.steps_taken)
    tests_label = "Pass" if res.tests_passed is True else ("Fail" if res.tests_passed is False else "Not run")
    cols[2].metric("Tests", tests_label)
    cols[3].metric("Tokens", m["input_tokens"] + m["output_tokens"])
    cols[4].metric("Est. Cost", f"${m['estimated_cost_usd']:.4f}")

    st.caption(
        f"Run `{output.run_id}` · Elapsed `{m['elapsed_seconds']}s` · "
        f"Clean workspace: `{output.workspace_path}` · Trace: `{output.trace_path}`"
    )

    if output.workflow_status == "awaiting_human_approval":
        st.success(
            "Approved by Reviewer — paused at the human approval gate. "
            "No GitHub push/PR performed (Phase 4 adds explicit Approve & Open PR button)."
        )
    elif output.workflow_status == "rejected_max_rounds":
        st.error("Stopped after maximum review rejection rounds.")
    elif output.workflow_status == "loop_detected":
        st.warning("Aborted early due to repeated identical tool call (loop detection).")

    if res.final_message:
        st.markdown("### Agent Summary")
        st.write(res.final_message)

    _render_plan(output.plan)
    _render_retrieved_chunks(output.initial_hits)
    _render_reviews(output.reviews)

    # Phase 4 extension slot: explicit human approval & GitHub PR creation button.

    _render_steps(output.steps)

    st.subheader("Final Diff")
    if res.changed_files:
        st.caption("Changed files: " + ", ".join(f"`{f}`" for f in res.changed_files))
    if res.diff.strip():
        st.code(res.diff, language="diff")
    else:
        st.info("No file changes produced.")


def main() -> None:
    """Streamlit entrypoint."""
    import streamlit as st

    st.set_page_config(page_title="PatchPilot", layout="wide")
    st.title("PatchPilot")
    st.caption("Phase 3: Planner → Hybrid RAG → Coder (Docker Sandbox) → Rubric Reviewer → Approval Gate")

    settings = load_settings()
    model_override, max_steps, use_rag, multi_agent = _render_sidebar(settings)

    with st.form("patchpilot_run_form"):
        repo_input = st.text_input(
            "Local repository path",
            placeholder="/path/to/git/repo",
            help="Cloned into a clean temp directory; your original repo is never modified.",
        )
        issue_input = st.text_area(
            "Issue description",
            height=140,
            placeholder="Describe the bug and expected behavior...",
        )
        submitted = st.form_submit_button("Run PatchPilot", type="primary")

    if submitted:
        repo_path, err = validate_repo_path(repo_input)
        if err:
            st.error(err)
            return
        if not issue_input.strip():
            st.error("Please enter an issue description.")
            return

        with st.spinner("Running PatchPilot against clean repo copy..."):
            try:
                st.session_state["last_output"] = run_coder_session(
                    repo_path=repo_path,  # type: ignore[arg-type]
                    issue=issue_input,
                    settings=settings,
                    model_override=model_override,
                    max_steps=max_steps,
                    use_rag=use_rag,
                    multi_agent=multi_agent,
                )
            except Exception as exc:
                st.error(f"Run failed: {exc}")
                return

    if "last_output" in st.session_state:
        _render_output(st.session_state["last_output"])


if __name__ == "__main__":
    main()

