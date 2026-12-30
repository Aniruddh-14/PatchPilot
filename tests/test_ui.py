"""Unit tests for the minimal Phase 1 Streamlit UI helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from patchpilot.app.ui import load_trace_steps, run_coder_session, validate_repo_path
from patchpilot.config import Settings
from patchpilot.llm import LLMResponse, TokenUsage, ToolCall
from patchpilot.observability import RunTracer
from patchpilot.tools.sandbox import TestResult

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


def _init_git_repo(dest: Path) -> None:
    shutil.copytree(
        FIXTURE_TOY_REPO, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=dest, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=dest, check=True, capture_output=True)


class _ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = responses
        self._idx = 0

    def generate_step(self, **kwargs: Any) -> LLMResponse:
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


class _PassingSandboxStub:
    def run_tests(self, repo_root: Path, test_args: list[str] | None = None) -> TestResult:
        return TestResult(
            ok=True,
            passed=True,
            exit_code=0,
            stdout="4 passed",
            stderr="",
            timed_out=False,
            duration_seconds=0.1,
            backend="stub",
        )


def test_validate_repo_path_checks_existence_and_git(tmp_path: Path) -> None:
    path, err = validate_repo_path("")
    assert path is None and err is not None

    path, err = validate_repo_path(str(tmp_path / "missing"))
    assert path is None and "does not exist" in (err or "")

    not_git = tmp_path / "plain_dir"
    not_git.mkdir()
    path, err = validate_repo_path(str(not_git))
    assert path is None and "not a Git repository" in (err or "")

    valid = tmp_path / "repo"
    _init_git_repo(valid)
    path, err = validate_repo_path(str(valid))
    assert err is None and path == valid.resolve()


def test_load_trace_steps_parses_llm_tool_and_loop_events(tmp_path: Path) -> None:
    tracer = RunTracer(run_name="ui-parse", run_id="uiparse", log_dir=tmp_path)
    tracer.log_llm_call("coder", "gemini-4-neon", 100, 20, 0.2, ["read_file"])
    tracer.log_tool_call("read_file", {"path": "billing.py"}, True, 0.01, '{"ok": true}')
    tracer.log_event("loop_detected", {"tool_name": "read_file", "arguments": {"path": "billing.py"}})

    steps = load_trace_steps(tracer.log_path)
    assert [s.event_type for s in steps] == ["llm_call", "tool_call", "loop_detected"]
    assert steps[1].ok is True
    assert steps[1].details["arguments"] == {"path": "billing.py"}
    assert steps[2].ok is False


def test_run_coder_session_clones_clean_repo_and_returns_steps_and_diff(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    _init_git_repo(src_repo)
    # Add a .env file to ensure the session strips it before running.
    (src_repo / ".env").write_text("GEMINI_API_KEY=should_not_enter\n", encoding="utf-8")

    settings = Settings(_env_file=None, trace_log_dir=tmp_path / "traces", gemini_api_key="fake")
    llm = _ScriptedLLM(
        [
            LLMResponse(
                interaction_id="i1",
                text="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="edit_file",
                        arguments={
                            "path": "billing.py",
                            "old_text": "return round(price - percent, 2)",
                            "new_text": "return round(price * (1 - percent / 100), 2)",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=50, output_tokens=15),
            ),
            LLMResponse(
                interaction_id="i2",
                text="",
                tool_calls=[ToolCall(id="c2", name="run_tests", arguments={})],
                usage=TokenUsage(input_tokens=60, output_tokens=10),
            ),
            LLMResponse(
                interaction_id="i3",
                text="Discount formula fixed.",
                tool_calls=[],
                usage=TokenUsage(input_tokens=70, output_tokens=10),
            ),
        ]
    )

    out = run_coder_session(
        repo_path=src_repo,
        issue="Fix apply_discount percentage math.",
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandboxStub(),
        keep_workspace=False,
    )

    assert out.result.status == "completed"
    assert out.result.tests_passed is True
    assert "+    return round(price * (1 - percent / 100), 2)" in out.result.diff
    assert any(s.event_type == "tool_call" and "edit_file" in s.summary for s in out.steps)
    assert any(s.event_type == "tool_call" and "run_tests" in s.summary for s in out.steps)
    assert out.metrics["tool_calls"] == 2
    # Original repo must remain untouched.
    assert "return round(price - percent, 2)" in (src_repo / "billing.py").read_text(encoding="utf-8")


def test_run_coder_session_rejects_empty_issue(tmp_path: Path) -> None:
    src_repo = tmp_path / "src_repo"
    _init_git_repo(src_repo)
    settings = Settings(_env_file=None, trace_log_dir=tmp_path / "traces")
    with pytest.raises(ValueError, match="must not be empty"):
        run_coder_session(
            repo_path=src_repo,
            issue="   ",
            settings=settings,
            llm_client=_ScriptedLLM([]),
            sandbox=_PassingSandboxStub(),
        )


def test_run_coder_session_with_rag_populates_initial_hits(tmp_path: Path) -> None:
    from patchpilot.evals.retrieval_eval import HashingEmbedder

    src_repo = tmp_path / "src_repo"
    _init_git_repo(src_repo)
    settings = Settings(_env_file=None, trace_log_dir=tmp_path / "traces", gemini_api_key="fake")
    llm = _ScriptedLLM(
        [
            LLMResponse(
                interaction_id="i1",
                text="",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="search_code",
                        arguments={"query": "apply percentage discount", "top_k": 2},
                    )
                ],
                usage=TokenUsage(input_tokens=40, output_tokens=10),
            ),
            LLMResponse(
                interaction_id="i2",
                text="Located apply_discount.",
                tool_calls=[],
                usage=TokenUsage(input_tokens=50, output_tokens=5),
            ),
        ]
    )

    out = run_coder_session(
        repo_path=src_repo,
        issue="apply_discount percentage math bug",
        settings=settings,
        llm_client=llm,
        sandbox=_PassingSandboxStub(),
        keep_workspace=False,
        use_rag=True,
        embedder=HashingEmbedder(dimension=64),
    )

    assert out.initial_hits is not None
    assert len(out.initial_hits) >= 1
    assert out.initial_hits[0]["path"] == "billing.py"
    assert any(s.event_type == "tool_call" and "search_code" in s.summary for s in out.steps)


def test_run_demo_session_completes_two_review_rounds(tmp_path: Path) -> None:
    from patchpilot.app.ui import run_demo_session

    settings = Settings(_env_file=None, trace_log_dir=tmp_path / "traces")
    out = run_demo_session(settings)

    assert out.is_demo is True
    assert out.workflow_status == "awaiting_human_approval"
    assert out.plan is not None
    assert out.initial_hits is not None and len(out.initial_hits) >= 1
    assert out.reviews is not None and len(out.reviews) == 2
    assert out.reviews[0]["decision"] == "reject"
    assert out.reviews[1]["decision"] == "approve"
    assert out.result.tests_passed is True
    assert out.result.changed_files == ["billing.py"]



