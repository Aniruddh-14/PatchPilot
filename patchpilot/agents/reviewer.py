"""Reviewer agent: grades a candidate diff against a strict 4-point rubric.

Design choice: Always run as an independent LLM call (no shared conversation
history with the Coder) and enforce a deterministic safety override: if tests
did not pass, `decision` is forced to `"reject"` even if the model outputs
`"approve"`.
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from patchpilot.llm import LLMClient
from patchpilot.observability import RunTracer

logger = logging.getLogger("patchpilot.agents.reviewer")

SYSTEM_INSTRUCTION = """You are PatchPilot's independent Reviewer agent.
Grade the candidate patch strictly against this rubric:
1. tests_pass: Tests passed in the isolated sandbox.
2. diff_minimal: Fix is small and targeted, not over-engineered.
3. no_unrelated_changes: No stray formatting, debug code, or unrelated edits.
4. matches_issue: The change directly addresses the reported issue.

Output ONLY valid JSON with this exact schema:
{
  "decision": "approve" or "reject",
  "tests_pass": true or false,
  "diff_minimal": true or false,
  "no_unrelated_changes": true or false,
  "matches_issue": true or false,
  "reasons": ["Specific actionable reason 1"]
}
If any criterion is false, decision must be "reject"."""


class ReviewResult(BaseModel):
    """Structured rubric verdict returned by the Reviewer agent."""

    decision: Literal["approve", "reject"]
    tests_pass: bool
    diff_minimal: bool
    no_unrelated_changes: bool
    matches_issue: bool
    reasons: list[str] = Field(default_factory=list)

    def to_feedback_text(self) -> str:
        """Format rejection reasons for the Coder's next retry attempt."""
        failed = [
            name
            for name, ok in (
                ("tests_pass", self.tests_pass),
                ("diff_minimal", self.diff_minimal),
                ("no_unrelated_changes", self.no_unrelated_changes),
                ("matches_issue", self.matches_issue),
            )
            if not ok
        ]
        lines = [f"Review decision: {self.decision}"]
        if failed:
            lines.append("Failed rubric items: " + ", ".join(failed))
        for reason in self.reasons:
            lines.append(f"- {reason}")
        return "\n".join(lines)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return cleaned


def run_reviewer(
    *,
    issue: str,
    diff: str,
    tests_passed: bool | None,
    llm_client: LLMClient,
    model: str,
    test_summary: str = "",
    tracer: RunTracer | None = None,
) -> ReviewResult:
    """Critique a candidate diff and enforce deterministic rubric checks."""
    prompt = (
        f"## Issue\n{issue.strip()}\n\n"
        f"## Sandbox Tests Passed\n{tests_passed}\n"
        f"{f'Details: {test_summary}' if test_summary else ''}\n\n"
        f"## Candidate Diff\n```diff\n{diff.strip() or '(empty diff)'}\n```"
    )
    response = llm_client.generate_step(
        model=model,
        user_input=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        response_format=ReviewResult.model_json_schema(),
    )
    if tracer is not None:
        tracer.log_llm_call(
            agent="reviewer",
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_seconds=response.latency_seconds,
        )

    parsed = json.loads(_strip_json_fences(response.text))
    review = ReviewResult.model_validate(parsed)

    # Deterministic safety guardrails override overly generous model verdicts.
    reasons = list(review.reasons)
    forced_reject = False
    tests_ok = review.tests_pass
    if tests_passed is not True:
        tests_ok = False
        if review.decision == "approve":
            logger.warning("Reviewer approved despite failing/missing tests; forcing reject.")
            reasons.append("Tests did not pass in the sandbox (required for approval).")
            forced_reject = True

    if not diff.strip() and review.decision == "approve":
        reasons.append("Diff is empty; no fix was applied.")
        forced_reject = True

    all_rubric_ok = (
        tests_ok
        and review.diff_minimal
        and review.no_unrelated_changes
        and review.matches_issue
    )
    decision: Literal["approve", "reject"] = (
        "approve" if (review.decision == "approve" and all_rubric_ok and not forced_reject) else "reject"
    )

    final_review = ReviewResult(
        decision=decision,
        tests_pass=tests_ok,
        diff_minimal=review.diff_minimal,
        no_unrelated_changes=review.no_unrelated_changes,
        matches_issue=review.matches_issue,
        reasons=reasons,
    )
    if tracer is not None:
        tracer.log_event("review_completed", final_review.model_dump())
    return final_review

