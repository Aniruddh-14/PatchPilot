"""Phase 1 end-to-end tests for the Coder agent loop on `toy_repo`."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from patchpilot.agents.coder import LoopDetector, run_coder
from patchpilot.llm import LLMResponse, TokenUsage, ToolCall
from patchpilot.observability import RunTracer
from patchpilot.tools.sandbox import DockerSandbox, SandboxConfig, TestResult, is_docker_available

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


def _init_toy_git_repo(dest: Path) -> None:
    shutil.copytree(FIXTURE_TOY_REPO, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=dest, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(["git", "commit", "-m", "initial buggy repo"], cwd=dest, check=True, capture_output=True)


class _ScriptedLLM:
    """Deterministic fake LLM returning a pre-planned sequence of responses."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate_step(
        self,
        *,
        model: str,
        user_input: str | list[dict[str, Any]],
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        previous_interaction_id: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        resp = self._responses[self.calls]
        self.calls += 1
        return resp


class _LocalFallbackSandbox:
    """Local runner used only in unit tests when Docker daemon is unavailable."""

    def run_tests(self, repo_root: Path, test_args: list[str] | None = None) -> TestResult:
        cmd = [sys.executable, "-m", "pytest", *(test_args or ["-q"])]
        start = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"},
            check=False,
        )
        return TestResult(
            ok=True,
            passed=proc.returncode == 0,
            exit_code=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            duration_seconds=time.monotonic() - start,
            backend="local_test_stub",
        )


def test_loop_detector_triggers_on_repeated_identical_call() -> None:
    detector = LoopDetector(threshold=2)
    assert detector.record("read_file", {"path": "billing.py"}) is False
    assert detector.record("read_file", {"path": "other.py"}) is False
    assert detector.record("read_file", {"path": "billing.py"}) is True


def test_coder_fixes_toy_repo_bug_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "toy_repo"
    _init_toy_git_repo(repo)
    tracer = RunTracer(run_name="phase1-e2e", run_id="phase1test", log_dir=tmp_path / "traces")

    # Prefer real Docker sandbox when daemon is running and image exists; otherwise
    # exercise the exact same Coder loop against a local pytest test stub.
    docker_ok, _ = is_docker_available()
    sandbox: Any = DockerSandbox(SandboxConfig(timeout_seconds=30)) if docker_ok else _LocalFallbackSandbox()
    if docker_ok:
        probe = sandbox.run_command(repo, ["pytest", "--version"])
        if "Unable to find image" in probe.stderr:
            sandbox = _LocalFallbackSandbox()

    scripted_llm = _ScriptedLLM(
        [
            LLMResponse(
                interaction_id="i1",
                text="",
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "billing.py"})],
                usage=TokenUsage(input_tokens=100, output_tokens=20),
            ),
            LLMResponse(
                interaction_id="i2",
                text="",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="edit_file",
                        arguments={
                            "path": "billing.py",
                            "old_text": "return round(price - percent, 2)",
                            "new_text": "return round(price * (1 - percent / 100), 2)",
                        },
                    )
                ],
                usage=TokenUsage(input_tokens=150, output_tokens=30),
            ),
            LLMResponse(
                interaction_id="i3",
                text="",
                tool_calls=[ToolCall(id="c3", name="run_tests", arguments={})],
                usage=TokenUsage(input_tokens=180, output_tokens=15),
            ),
            LLMResponse(
                interaction_id="i4",
                text="",
                tool_calls=[ToolCall(id="c4", name="git_diff", arguments={})],
                usage=TokenUsage(input_tokens=220, output_tokens=10),
            ),
            LLMResponse(
                interaction_id="i5",
                text="Fixed apply_discount to subtract a percentage of price instead of a flat value.",
                tool_calls=[],
                usage=TokenUsage(input_tokens=250, output_tokens=25),
            ),
        ]
    )

    result = run_coder(
        issue="apply_discount(200, 20) returns 180 instead of 160.",
        repo_root=repo,
        llm_client=scripted_llm,
        model="gemini-4-neon",
        sandbox=sandbox,
        tracer=tracer,
        max_steps=15,
    )

    assert result.status == "completed"
    assert result.steps_taken == 5
    assert result.changed_files == ["billing.py"]
    assert "-    return round(price - percent, 2)" in result.diff
    assert "+    return round(price * (1 - percent / 100), 2)" in result.diff
    assert result.tests_passed is True
    assert result.loop_detected is False
    assert tracer.log_path.exists()


def test_coder_aborts_on_repeated_tool_call(tmp_path: Path) -> None:
    repo = tmp_path / "toy_repo"
    _init_toy_git_repo(repo)
    tracer = RunTracer(run_name="loop-test", run_id="looptest", log_dir=tmp_path / "traces")

    repeated = LLMResponse(
        interaction_id="i1",
        text="",
        tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "billing.py"})],
    )
    scripted_llm = _ScriptedLLM([repeated, repeated])

    result = run_coder(
        issue="Loop forever",
        repo_root=repo,
        llm_client=scripted_llm,
        model="gemini-4-neon",
        sandbox=_LocalFallbackSandbox(),
        tracer=tracer,
        max_steps=5,
        loop_repeat_threshold=2,
    )

    assert result.status == "loop_detected"
    assert result.loop_detected is True
    assert result.steps_taken == 2


def test_coder_stops_at_max_steps(tmp_path: Path) -> None:
    repo = tmp_path / "toy_repo"
    _init_toy_git_repo(repo)
    tracer = RunTracer(run_name="max-steps-test", run_id="maxsteps", log_dir=tmp_path / "traces")

    responses = [
        LLMResponse(
            interaction_id=f"i{n}",
            text="",
            tool_calls=[
                ToolCall(
                    id=f"c{n}",
                    name="read_file",
                    arguments={"path": "billing.py", "start_line": n, "end_line": n},
                )
            ],
        )
        for n in range(1, 5)
    ]
    result = run_coder(
        issue="Keep reading lines",
        repo_root=repo,
        llm_client=_ScriptedLLM(responses),
        model="gemini-4-neon",
        sandbox=_LocalFallbackSandbox(),
        tracer=tracer,
        max_steps=3,
    )

    assert result.status == "max_steps_reached"
    assert result.steps_taken == 3
