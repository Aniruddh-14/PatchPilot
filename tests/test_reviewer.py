"""Unit tests for the independent rubric Reviewer agent."""

from __future__ import annotations

import json
from typing import Any

from patchpilot.agents.reviewer import run_reviewer
from patchpilot.llm import LLMResponse, TokenUsage


class _FakeReviewerLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._text = json.dumps(payload)

    def generate_step(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            interaction_id="r1",
            text=self._text,
            usage=TokenUsage(input_tokens=100, output_tokens=30),
        )


def test_reviewer_approves_clean_passing_diff() -> None:
    llm = _FakeReviewerLLM(
        {
            "decision": "approve",
            "tests_pass": True,
            "diff_minimal": True,
            "no_unrelated_changes": True,
            "matches_issue": True,
            "reasons": ["Minimal one-line fix matching issue; all tests pass."],
        }
    )
    res = run_reviewer(
        issue="Fix discount formula",
        diff="- return round(price - percent, 2)\n+ return round(price * (1 - percent / 100), 2)",
        tests_passed=True,
        llm_client=llm,
        model="gemini-helium",
    )
    assert res.decision == "approve"
    assert res.tests_pass is True


def test_reviewer_forces_reject_when_tests_failed_even_if_llm_approves() -> None:
    llm = _FakeReviewerLLM(
        {
            "decision": "approve",
            "tests_pass": True,
            "diff_minimal": True,
            "no_unrelated_changes": True,
            "matches_issue": True,
            "reasons": ["Looks fine."],
        }
    )
    res = run_reviewer(
        issue="Fix discount formula",
        diff="- a\n+ b",
        tests_passed=False,
        llm_client=llm,
        model="gemini-helium",
    )
    assert res.decision == "reject"
    assert res.tests_pass is False
    assert any("Tests did not pass" in r for r in res.reasons)


def test_reviewer_forces_reject_on_empty_diff() -> None:
    llm = _FakeReviewerLLM(
        {
            "decision": "approve",
            "tests_pass": True,
            "diff_minimal": True,
            "no_unrelated_changes": True,
            "matches_issue": True,
            "reasons": ["No issues found."],
        }
    )
    res = run_reviewer(
        issue="Fix discount formula",
        diff="   ",
        tests_passed=True,
        llm_client=llm,
        model="gemini-helium",
    )
    assert res.decision == "reject"
    assert any("empty" in r.lower() for r in res.reasons)


def test_reviewer_reject_feedback_lists_failed_criteria() -> None:
    llm = _FakeReviewerLLM(
        {
            "decision": "reject",
            "tests_pass": True,
            "diff_minimal": False,
            "no_unrelated_changes": False,
            "matches_issue": True,
            "reasons": ["Reformatted unrelated function."],
        }
    )
    res = run_reviewer(
        issue="Fix discount formula",
        diff="big diff",
        tests_passed=True,
        llm_client=llm,
        model="gemini-helium",
    )
    fb = res.to_feedback_text()
    assert res.decision == "reject"
    assert "diff_minimal" in fb
    assert "no_unrelated_changes" in fb
    assert "Reformatted unrelated function." in fb

