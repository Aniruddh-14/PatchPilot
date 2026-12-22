"""Unit tests for PatchPilotToolServer (backing the MCP stdio server)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from patchpilot.observability import RunTracer
from patchpilot.tools.mcp_server import PatchPilotToolServer
from patchpilot.tools.sandbox import TestResult

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


class _StubSandbox:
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


def _init_repo(dest: Path) -> None:
    shutil.copytree(
        FIXTURE_TOY_REPO, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=dest, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=dest, check=True, capture_output=True)


def test_mcp_tool_server_lists_and_executes_tools(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    tracer = RunTracer(run_name="mcp-test", run_id="mcptest", log_dir=tmp_path / "traces")

    def fake_search(query: str, top_k: int) -> dict:
        return {"ok": True, "results": [{"path": "billing.py", "symbol": "apply_discount"}]}

    server = PatchPilotToolServer(
        repo_root=repo,
        sandbox=_StubSandbox(),
        search_code_fn=fake_search,
        tracer=tracer,
    )

    assert set(server.list_tool_names()) == {
        "read_file",
        "edit_file",
        "grep",
        "search_code",
        "run_tests",
        "git_diff",
    }

    assert server.call_tool("read_file", {"path": "billing.py"})["ok"] is True
    assert server.call_tool("search_code", {"query": "discount", "top_k": 3})["ok"] is True
    assert server.call_tool("run_tests", {})["passed"] is True
    assert server.last_tests_passed is True
    assert server.call_tool("git_diff", {})["ok"] is True

    # Unknown tool and path escape must both fail loudly.
    assert server.call_tool("shell_exec", {"cmd": "ls"})["ok"] is False
    assert server.call_tool("read_file", {"path": "../outside.py"})["ok"] is False
    assert server.call_tool("read_file", {"wrong_arg": 1})["ok"] is False
    assert tracer.metrics.tool_calls >= 6


def test_mcp_tool_server_reports_disabled_search_code(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    server = PatchPilotToolServer(repo_root=repo, sandbox=_StubSandbox(), search_code_fn=None)
    assert "search_code" not in server.list_tool_names()
    res = server.call_tool("search_code", {"query": "discount"})
    assert res["ok"] is False
    assert "not enabled" in res["error"]

