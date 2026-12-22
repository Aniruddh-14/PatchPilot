"""MCP `stdio` server wrapping all PatchPilot agent tools.

Design choice: Isolate tool dispatch inside `PatchPilotToolServer` so the exact
same handlers, allowlist, path confinement, and trace logging work both inside
the MCP `stdio` server subprocess and in fast in-process unit tests.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from patchpilot.observability import RunTracer
from patchpilot.tools.fs_tools import edit_file, grep, read_file
from patchpilot.tools.git_tools import git_diff
from patchpilot.tools.sandbox import DockerSandbox, SandboxConfig, SandboxRunner

logger = logging.getLogger("patchpilot.mcp_server")

ALLOWED_TOOLS = frozenset(
    {"read_file", "edit_file", "grep", "search_code", "run_tests", "git_diff"}
)


class PatchPilotToolServer:
    """In-process tool dispatcher backing the MCP `stdio` server."""

    def __init__(
        self,
        repo_root: Path,
        sandbox: SandboxRunner | None = None,
        search_code_fn: Callable[[str, int], dict[str, Any]] | None = None,
        tracer: RunTracer | None = None,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.sandbox = sandbox or DockerSandbox(SandboxConfig())
        self.search_code_fn = search_code_fn
        self.tracer = tracer
        self.last_tests_passed: bool | None = None

    def list_tool_names(self) -> list[str]:
        """Return currently enabled MCP tool names."""
        names = ["read_file", "edit_file", "grep", "run_tests", "git_diff"]
        if self.search_code_fn is not None:
            names.append("search_code")
        return names

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate, execute, and log one tool call."""
        args = dict(arguments or {})
        if name not in ALLOWED_TOOLS:
            return {"ok": False, "error": f"Unknown or disallowed tool: {name!r}"}

        start = time.monotonic()
        try:
            result = self._dispatch(name, args)
        except TypeError as exc:
            result = {"ok": False, "error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:
            logger.error("MCP tool %s failed: %s", name, exc)
            result = {"ok": False, "error": f"{name} failed: {exc}"}
        latency = time.monotonic() - start

        if self.tracer is not None:
            self.tracer.log_tool_call(
                tool_name=name,
                arguments=args,
                ok=bool(result.get("ok", False)),
                latency_seconds=latency,
                result_preview=json.dumps(result, default=str),
            )
        return result

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "read_file":
            return read_file(self.repo_root, **args)
        if name == "edit_file":
            return edit_file(self.repo_root, **args)
        if name == "grep":
            return grep(self.repo_root, **args)
        if name == "git_diff":
            return git_diff(self.repo_root)
        if name == "run_tests":
            test_args = args.get("test_args")
            test_result = self.sandbox.run_tests(self.repo_root, test_args=test_args)
            self.last_tests_passed = test_result.passed
            return test_result.to_tool_dict()
        if name == "search_code":
            if self.search_code_fn is None:
                return {"ok": False, "error": "search_code is not enabled for this server."}
            query = str(args.get("query", ""))
            top_k = int(args.get("top_k", 5))
            return self.search_code_fn(query, top_k)
        return {"ok": False, "error": f"Unhandled tool: {name!r}"}


def build_mcp_app(server: PatchPilotToolServer) -> Any:
    """Create a `FastMCP` stdio server exposing PatchPilot's tools.

    Requires the optional `mcp` package (`pip install -e ".[graph]"`).
    """
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("patchpilot-tools")

    @mcp.tool()
    def read_file_tool(path: str, start_line: int = 1, end_line: int | None = None) -> dict[str, Any]:
        """Read a UTF-8 file inside the repository with 1-indexed line numbers."""
        return server.call_tool(
            "read_file",
            {"path": path, "start_line": start_line, "end_line": end_line},
        )

    @mcp.tool()
    def edit_file_tool(path: str, old_text: str, new_text: str) -> dict[str, Any]:
        """Replace an exact unique string snippet in a repository file."""
        return server.call_tool(
            "edit_file",
            {"path": path, "old_text": old_text, "new_text": new_text},
        )

    @mcp.tool()
    def grep_tool(pattern: str, subdir: str = ".", literal: bool = False) -> dict[str, Any]:
        """Search repository text files for a regex or literal string."""
        return server.call_tool(
            "grep",
            {"pattern": pattern, "subdir": subdir, "literal": literal},
        )

    @mcp.tool()
    def run_tests_tool(test_args: list[str] | None = None) -> dict[str, Any]:
        """Run pytest inside the isolated Docker sandbox."""
        return server.call_tool("run_tests", {"test_args": test_args})

    @mcp.tool()
    def git_diff_tool() -> dict[str, Any]:
        """Show the current unified git diff and changed files."""
        return server.call_tool("git_diff", {})

    if server.search_code_fn is not None:

        @mcp.tool()
        def search_code_tool(query: str, top_k: int = 5) -> dict[str, Any]:
            """Semantic + BM25 hybrid code search returning ranked code chunks."""
            return server.call_tool("search_code", {"query": query, "top_k": top_k})

    return mcp


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PatchPilot MCP stdio tool server.")
    parser.add_argument("--repo-root", type=Path, required=True, help="Clean repo copy to expose.")
    args = parser.parse_args()

    tool_server = PatchPilotToolServer(repo_root=args.repo_root)
    mcp_app = build_mcp_app(tool_server)
    mcp_app.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

