"""Integration tests for the multi-agent PatchPilot workflow & SQLite checkpoints."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from patchpilot.config import Settings
from patchpilot.evals.retrieval_eval import HashingEmbedder
from patchpilot.graph.workflow import SQLiteStateStore, WorkflowDeps, run_workflow
from patchpilot.llm import LLMResponse, TokenUsage, ToolCall
from patchpilot.observability import RunTracer
from patchpilot.tools.sandbox import TestResult

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


def _init_repo(dest: Path) -> None:
    shutil.copytree(
        FIXTURE_TOY_REPO, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=dest, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=dest, check=True, capture_output=True)


class _PassingSandbox:
    def run_tests(self, repo_root: Path, test_args: list[str] | None = None) -> TestResult:
        return TestResult(
            ok=True,
            passed=True,
            exit_code=0,
            stdout="4 passed",
            stderr="",
            timed_out=False,
            duration_seconds=0.05,
            backend="stub",
        )


class _ScriptedMultiAgentLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate_step(self, **kwargs: Any) -> LLMResponse:
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


def _plan_response() -> LLMResponse:
    return LLMResponse(
        interaction_id="p1",
        text=json.dumps(
            {
                "hypothesis": "apply_discount subtracts flat percent instead of percent of price.",
                "steps": ["Edit billing.py", "Run tests"],
                "search_queries": ["apply_discount percentage"],
                "target_files_hint": ["billing.py"],
            }
        ),
        usage=TokenUsage(input_tokens=60, output_tokens=30),
    )


def _review_response(decision: str, reasons: list[str], minimal: bool = True) -> LLMResponse:
    return LLMResponse(
        interaction_id=f"rev-{decision}",
        text=json.dumps(
            {
                "decision": decision,
                "tests_pass": True,
                "diff_minimal": minimal,
                "no_unrelated_changes": minimal,
                "matches_issue": True,
                "reasons": reasons,
            }
        ),
        usage=TokenUsage(input_tokens=80, output_tokens=20),
    )


def test_workflow_happy_path_reaches_human_approval_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    ckpt = tmp_path / "ckpt.sqlite"
    settings = Settings(_env_file=None, reranker_model="")
    tracer = RunTracer(run_name="wf-happy", run_id="wfhappy", log_dir=tmp_path / "traces")

    llm = _ScriptedMultiAgentLLM(
        [
            _plan_response(),
            LLMResponse(
                interaction_id="c1",
                text="",
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="edit_file",
                        arguments={
                            "path": "billing.py",
                            "old_text": "return round(price - percent, 2)",
                            "new_text": "return round(price * (1 - percent / 100), 2)",
                        },
                    )
                ],
            ),
            LLMResponse(
                interaction_id="c2",
                text="",
                tool_calls=[ToolCall(id="t2", name="run_tests", arguments={})],
            ),
            LLMResponse(interaction_id="c3", text="Fixed discount formula.", tool_calls=[]),
            _review_response("approve", ["Clean minimal fix."]),
        ]
    )

    deps = WorkflowDeps(
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandbox(),
        tracer=tracer,
        embedder=HashingEmbedder(dimension=64),
    )
    final = run_workflow(
        issue="apply_discount(200, 20) returns 180 instead of 160.",
        repo_root=repo,
        deps=deps,
        use_rag=True,
        checkpoint_path=ckpt,
    )

    assert final["status"] == "awaiting_human_approval"
    assert final["human_approved"] is None
    assert final["attempt"] == 1
    assert final["review_rounds_used"] == 0
    assert final["tests_passed"] is True
    assert len(final["retrieved_chunks"]) >= 1
    assert final["changed_files"] == ["billing.py"]
    assert ckpt.exists()
    try:
        import sqlite3

        from langgraph.checkpoint.sqlite import SqliteSaver

        with sqlite3.connect(str(ckpt)) as conn:
            saver = SqliteSaver(conn)
            tup = saver.get_tuple({"configurable": {"thread_id": "wfhappy"}})
        assert tup is not None
        assert tup.checkpoint["channel_values"]["status"] == "awaiting_human_approval"
    except ImportError:
        saved = SQLiteStateStore(ckpt).load_latest("wfhappy")
        assert saved is not None and saved["status"] == "awaiting_human_approval"


def test_workflow_reject_retries_then_approves(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    settings = Settings(_env_file=None, reranker_model="", max_review_rounds=2)
    tracer = RunTracer(run_name="wf-retry", run_id="wfretry", log_dir=tmp_path / "traces")

    llm = _ScriptedMultiAgentLLM(
        [
            _plan_response(),
            # Attempt 1: edits file + runs tests -> reviewer rejects
            LLMResponse(
                interaction_id="c1",
                text="",
                tool_calls=[
                    ToolCall(
                        id="t1",
                        name="edit_file",
                        arguments={
                            "path": "billing.py",
                            "old_text": "return round(price - percent, 2)",
                            "new_text": "return round(price * (1 - percent / 100), 2)  # temp comment",
                        },
                    )
                ],
            ),
            LLMResponse(interaction_id="c2", text="", tool_calls=[ToolCall(id="t2", name="run_tests", arguments={})]),
            LLMResponse(interaction_id="c3", text="Attempt 1 done.", tool_calls=[]),
            _review_response("reject", ["Remove temp comment."], minimal=False),
            # Attempt 2: cleans up comment + runs tests -> reviewer approves
            LLMResponse(
                interaction_id="c4",
                text="",
                tool_calls=[
                    ToolCall(
                        id="t3",
                        name="edit_file",
                        arguments={
                            "path": "billing.py",
                            "old_text": "return round(price * (1 - percent / 100), 2)  # temp comment",
                            "new_text": "return round(price * (1 - percent / 100), 2)",
                        },
                    )
                ],
            ),
            LLMResponse(interaction_id="c5", text="", tool_calls=[ToolCall(id="t4", name="run_tests", arguments={})]),
            LLMResponse(interaction_id="c6", text="Cleaned comment.", tool_calls=[]),
            _review_response("approve", ["Minimal fix verified."]),
        ]
    )

    deps = WorkflowDeps(
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandbox(),
        tracer=tracer,
    )
    final = run_workflow(
        issue="Fix apply_discount percentage math.",
        repo_root=repo,
        deps=deps,
        use_rag=False,
    )

    assert final["status"] == "awaiting_human_approval"
    assert final["attempt"] == 2
    assert final["review_rounds_used"] == 1
    assert len(final["reviews"]) == 2
    assert final["reviews"][0]["decision"] == "reject"
    assert final["reviews"][1]["decision"] == "approve"


def test_workflow_stops_after_max_review_rejections(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    settings = Settings(_env_file=None, reranker_model="", max_review_rounds=2)
    tracer = RunTracer(run_name="wf-maxrej", run_id="wfmaxrej", log_dir=tmp_path / "traces")

    llm = _ScriptedMultiAgentLLM(
        [
            _plan_response(),
            # Attempt 1 -> reject 1
            LLMResponse(interaction_id="c1", text="try 1", tool_calls=[]),
            _review_response("reject", ["Still wrong."], minimal=False),
            # Attempt 2 -> reject 2
            LLMResponse(interaction_id="c2", text="try 2", tool_calls=[]),
            _review_response("reject", ["Still wrong."], minimal=False),
            # Attempt 3 -> reject 3 -> stop!
            LLMResponse(interaction_id="c3", text="try 3", tool_calls=[]),
            _review_response("reject", ["Still wrong."], minimal=False),
        ]
    )

    deps = WorkflowDeps(
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandbox(),
        tracer=tracer,
    )
    final = run_workflow(
        issue="Fix apply_discount",
        repo_root=repo,
        deps=deps,
        use_rag=False,
    )

    assert final["status"] == "rejected_max_rounds"
    assert final["attempt"] == 3
    assert final["review_rounds_used"] == 3


def test_workflow_aborts_immediately_on_loop_detection(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    settings = Settings(_env_file=None, reranker_model="", loop_repeat_threshold=2)
    tracer = RunTracer(run_name="wf-loop", run_id="wfloop", log_dir=tmp_path / "traces")

    repeated = LLMResponse(
        interaction_id="cloop",
        text="",
        tool_calls=[ToolCall(id="t1", name="read_file", arguments={"path": "billing.py"})],
    )
    llm = _ScriptedMultiAgentLLM([_plan_response(), repeated, repeated])

    deps = WorkflowDeps(
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandbox(),
        tracer=tracer,
    )
    final = run_workflow(
        issue="Fix apply_discount",
        repo_root=repo,
        deps=deps,
        use_rag=False,
    )

    assert final["status"] == "loop_detected"
    assert final["loop_detected"] is True
    assert final["reviews"] == []

