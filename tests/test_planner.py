"""Unit tests for the Planner agent."""

from __future__ import annotations

import json
from typing import Any

import pytest

from patchpilot.agents.planner import PlanOutput, run_planner
from patchpilot.llm import LLMResponse, TokenUsage
from patchpilot.observability import RunTracer


class _FakePlannerLLM:
    def __init__(self, text: str) -> None:
        self._text = text

    def generate_step(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            interaction_id="p1",
            text=self._text,
            usage=TokenUsage(input_tokens=80, output_tokens=40),
        )


def test_run_planner_parses_structured_json(tmp_path) -> None:
    payload = {
        "hypothesis": "apply_discount subtracts flat percent instead of percentage of price.",
        "steps": ["Inspect billing.py", "Fix discount formula", "Run pytest"],
        "search_queries": ["apply_discount percentage calculation"],
        "target_files_hint": ["billing.py"],
    }
    tracer = RunTracer(run_name="plan-test", run_id="plantest", log_dir=tmp_path)
    plan = run_planner(
        issue="apply_discount(200, 20) returns 180 instead of 160.",
        llm_client=_FakePlannerLLM(f"```json\n{json.dumps(payload)}\n```"),
        model="gemini-helium",
        repo_files=["billing.py", "test_billing.py"],
        tracer=tracer,
    )

    assert isinstance(plan, PlanOutput)
    assert plan.target_files_hint == ["billing.py"]
    assert "Hypothesis:" in plan.to_prompt_text()
    assert tracer.metrics.llm_calls == 1


def test_run_planner_rejects_empty_issue() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        run_planner(issue="   ", llm_client=_FakePlannerLLM("{}"), model="gemini-helium")


def test_run_planner_raises_on_invalid_schema() -> None:
    with pytest.raises(Exception):
        run_planner(
            issue="Fix bug",
            llm_client=_FakePlannerLLM('{"hypothesis": "only one field"}'),
            model="gemini-helium",
        )

