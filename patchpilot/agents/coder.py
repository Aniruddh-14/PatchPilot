"""Single-agent Coder loop with strict tool allowlist and loop detection.

Design choice: Keep every helper small and explicit so this file can be read
top-to-bottom in two minutes. The Coder can only modify files through tool
calls, never directly. Optional `plan_context`, `review_feedback`, and
`search_code_fn` parameters let Phases 2 and 3 reuse this loop unchanged.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from patchpilot.llm import LLMClient, ToolCall, format_function_results
from patchpilot.observability import RunTracer
from patchpilot.tools.fs_tools import edit_file, grep, read_file
from patchpilot.tools.git_tools import git_diff
from patchpilot.tools.sandbox import SandboxRunner

CoderStatus = Literal["completed", "max_steps_reached", "loop_detected"]

SYSTEM_INSTRUCTION = """You are PatchPilot's Coder agent.
Fix the reported issue with the smallest clean change possible.
Rules:
1. Inspect code with read_file, grep (and search_code when available) before editing.
2. Modify code strictly via edit_file. Do not make unrelated changes.
3. Run run_tests after editing to verify the fix passes.
4. Inspect git_diff before finishing and briefly summarize the fix.
"""


def action_signature(tool_name: str, arguments: dict[str, Any]) -> str:
    """Stable hash representing one exact tool invocation."""
    canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class LoopDetector:
    """Stops the agent if it repeats the exact same tool call too many times."""

    def __init__(self, threshold: int = 2) -> None:
        self.threshold = threshold
        self._counts: Counter[str] = Counter()

    def record(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Record a call and return True when the repeat threshold is reached."""
        sig = action_signature(tool_name, arguments)
        self._counts[sig] += 1
        return self._counts[sig] >= self.threshold


def build_tool_schemas(include_search_code: bool = False) -> list[dict[str, Any]]:
    """Return Gemini function-tool declarations for the Coder's allowed tools."""
    schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "name": "read_file",
            "description": "Read a UTF-8 file inside the repository with 1-indexed line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to repo root."},
                    "start_line": {"type": "integer", "description": "First line (1-indexed)."},
                    "end_line": {"type": "integer", "description": "Last line (inclusive)."},
                },
                "required": ["path"],
            },
        },
        {
            "type": "function",
            "name": "edit_file",
            "description": "Replace an exact unique string snippet in a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to repo root."},
                    "old_text": {"type": "string", "description": "Exact existing snippet."},
                    "new_text": {"type": "string", "description": "Replacement snippet."},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
        {
            "type": "function",
            "name": "grep",
            "description": "Search repository text files for a regex or literal string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal pattern."},
                    "subdir": {"type": "string", "description": "Optional relative subdir."},
                    "literal": {"type": "boolean", "description": "Treat pattern as literal text."},
                },
                "required": ["pattern"],
            },
        },
        {
            "type": "function",
            "name": "run_tests",
            "description": "Run pytest inside the isolated Docker sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "test_args": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional pytest CLI arguments, e.g. ['-q', 'tests/test_x.py'].",
                    },
                },
            },
        },
        {
            "type": "function",
            "name": "git_diff",
            "description": "Show the current unified git diff and list of changed files.",
            "parameters": {"type": "object", "properties": {}},
        },
    ]

    if include_search_code:
        schemas.append(
            {
                "type": "function",
                "name": "search_code",
                "description": "Semantic + BM25 hybrid code search returning ranked code chunks.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural language or code query."},
                        "top_k": {"type": "integer", "description": "Number of chunks to return."},
                    },
                    "required": ["query"],
                },
            }
        )
    return schemas


class CoderToolBox:
    """Dispatches allowed Coder tool calls to local implementations."""

    def __init__(
        self,
        repo_root: Path,
        sandbox: SandboxRunner,
        search_code_fn: Callable[[str, int], dict[str, Any]] | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.sandbox = sandbox
        self.search_code_fn = search_code_fn
        self.last_tests_passed: bool | None = None

    def schemas(self) -> list[dict[str, Any]]:
        return build_tool_schemas(include_search_code=self.search_code_fn is not None)

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one allowed tool call and return a JSON-serializable result dict."""
        if name == "read_file":
            return read_file(self.repo_root, **arguments)
        if name == "edit_file":
            return edit_file(self.repo_root, **arguments)
        if name == "grep":
            return grep(self.repo_root, **arguments)
        if name == "git_diff":
            return git_diff(self.repo_root)
        if name == "run_tests":
            test_args = arguments.get("test_args")
            result = self.sandbox.run_tests(self.repo_root, test_args=test_args)
            self.last_tests_passed = result.passed
            return result.to_tool_dict()
        if name == "search_code" and self.search_code_fn is not None:
            query = str(arguments.get("query", ""))
            top_k = int(arguments.get("top_k", 5))
            return self.search_code_fn(query, top_k)
        return {"ok": False, "error": f"Unknown or disallowed tool: {name!r}"}


@dataclass
class CoderResult:
    """Summary returned after one Coder agent attempt."""

    status: CoderStatus
    steps_taken: int
    final_message: str
    diff: str
    changed_files: list[str]
    tests_passed: bool | None
    action_history: list[dict[str, Any]] = field(default_factory=list)
    loop_detected: bool = False


def _build_initial_prompt(
    issue: str,
    plan_context: str | None = None,
    review_feedback: str | None = None,
) -> str:
    sections = [f"## Issue\n{issue.strip()}"]
    if plan_context:
        sections.append(f"## Plan\n{plan_context.strip()}")
    if review_feedback:
        sections.append(f"## Reviewer Feedback (fix these issues)\n{review_feedback.strip()}")
    return "\n\n".join(sections)


def _execute_tool_calls(
    tool_calls: list[ToolCall],
    toolbox: CoderToolBox,
    loop_detector: LoopDetector,
    tracer: RunTracer,
    action_history: list[dict[str, Any]],
) -> tuple[list[tuple[ToolCall, dict[str, Any]]], bool]:
    """Execute requested tool calls, trace them, and detect repeated loops."""
    executed: list[tuple[ToolCall, dict[str, Any]]] = []
    for call in tool_calls:
        if loop_detector.record(call.name, call.arguments):
            tracer.log_event(
                "loop_detected",
                {"tool_name": call.name, "arguments": call.arguments},
            )
            return executed, True

        start = time.monotonic()
        try:
            output = toolbox.execute(call.name, call.arguments)
        except TypeError as exc:
            output = {"ok": False, "error": f"Invalid arguments for {call.name}: {exc}"}
        latency = time.monotonic() - start

        ok = bool(output.get("ok", False))
        tracer.log_tool_call(
            tool_name=call.name,
            arguments=call.arguments,
            ok=ok,
            latency_seconds=latency,
            result_preview=json.dumps(output, default=str),
        )
        action_history.append({"tool": call.name, "arguments": call.arguments, "ok": ok})
        executed.append((call, output))
    return executed, False


def _build_result(
    status: CoderStatus,
    steps_taken: int,
    final_message: str,
    toolbox: CoderToolBox,
    action_history: list[dict[str, Any]],
    loop_detected: bool,
) -> CoderResult:
    diff_info = git_diff(toolbox.repo_root)
    return CoderResult(
        status=status,
        steps_taken=steps_taken,
        final_message=final_message,
        diff=diff_info.get("diff", ""),
        changed_files=diff_info.get("changed_files", []),
        tests_passed=toolbox.last_tests_passed,
        action_history=action_history,
        loop_detected=loop_detected,
    )


def run_coder(
    *,
    issue: str,
    repo_root: Path,
    llm_client: LLMClient,
    model: str,
    sandbox: SandboxRunner,
    tracer: RunTracer | None = None,
    max_steps: int = 15,
    loop_repeat_threshold: int = 2,
    search_code_fn: Callable[[str, int], dict[str, Any]] | None = None,
    plan_context: str | None = None,
    review_feedback: str | None = None,
) -> CoderResult:
    """Run one bounded Coder agent attempt against `repo_root`."""
    run_tracer = tracer or RunTracer(run_name="coder-single-agent")
    toolbox = CoderToolBox(repo_root=repo_root, sandbox=sandbox, search_code_fn=search_code_fn)
    tools = toolbox.schemas()
    loop_detector = LoopDetector(threshold=loop_repeat_threshold)
    action_history: list[dict[str, Any]] = []

    current_input: str | list[dict[str, Any]] = _build_initial_prompt(
        issue=issue,
        plan_context=plan_context,
        review_feedback=review_feedback,
    )
    previous_id: str | None = None
    last_text = ""

    for step_num in range(1, max_steps + 1):
        response = llm_client.generate_step(
            model=model,
            user_input=current_input,
            system_instruction=SYSTEM_INSTRUCTION,
            tools=tools,
            previous_interaction_id=previous_id,
        )
        run_tracer.log_llm_call(
            agent="coder",
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_seconds=response.latency_seconds,
            tool_call_names=[c.name for c in response.tool_calls],
            metadata={"step": step_num},
        )
        last_text = response.text or last_text
        previous_id = response.interaction_id

        if not response.tool_calls:
            return _build_result(
                status="completed",
                steps_taken=step_num,
                final_message=response.text,
                toolbox=toolbox,
                action_history=action_history,
                loop_detected=False,
            )

        executed, looped = _execute_tool_calls(
            tool_calls=response.tool_calls,
            toolbox=toolbox,
            loop_detector=loop_detector,
            tracer=run_tracer,
            action_history=action_history,
        )
        if looped:
            return _build_result(
                status="loop_detected",
                steps_taken=step_num,
                final_message="Aborted due to repeated identical tool call.",
                toolbox=toolbox,
                action_history=action_history,
                loop_detected=True,
            )

        current_input = format_function_results(executed)

    return _build_result(
        status="max_steps_reached",
        steps_taken=max_steps,
        final_message=last_text or f"Reached max steps ({max_steps}).",
        toolbox=toolbox,
        action_history=action_history,
        loop_detected=False,
    )
