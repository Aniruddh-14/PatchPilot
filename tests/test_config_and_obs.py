"""Tests for patchpilot.config and patchpilot.observability."""

from __future__ import annotations

import json
from pathlib import Path

from patchpilot.config import Settings
from patchpilot.observability import RunTracer, estimate_cost_usd


def test_settings_per_agent_models() -> None:
    settings = Settings(
        _env_file=None,
        planner_model="model-plan",
        coder_model="model-code",
        reviewer_model="model-review",
        reranker_model="model-rerank",
    )
    assert settings.model_for_agent("planner") == "model-plan"
    assert settings.model_for_agent("coder") == "model-code"
    assert settings.model_for_agent("reviewer") == "model-review"
    assert settings.model_for_agent("reranker") == "model-rerank"
    assert settings.langfuse_enabled is False


def test_settings_langfuse_enabled_only_with_both_keys() -> None:
    only_pub = Settings(_env_file=None, langfuse_public_key="pk")
    assert only_pub.langfuse_enabled is False

    both = Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk")
    assert both.langfuse_enabled is True


def test_estimate_cost_usd() -> None:
    cost = estimate_cost_usd("gemini-helium", input_tokens=1_000_000, output_tokens=500_000)
    assert cost == 1.5
    assert estimate_cost_usd("unknown-model", 1000, 1000) == 0.0


def test_run_tracer_writes_local_jsonl_events(tmp_path: Path) -> None:
    tracer = RunTracer(run_name="unit-test", run_id="abc123", log_dir=tmp_path)
    cost = tracer.log_llm_call(
        agent="coder",
        model="gemini-4-neon",
        input_tokens=1000,
        output_tokens=200,
        latency_seconds=0.5,
        tool_call_names=["read_file"],
    )
    tracer.log_tool_call(
        tool_name="read_file",
        arguments={"path": "billing.py"},
        ok=True,
        latency_seconds=0.01,
        result_preview='{"ok": true}',
    )
    summary = tracer.finish(status="completed")

    assert cost > 0
    assert summary["status"] == "completed"
    assert summary["metrics"]["llm_calls"] == 1
    assert summary["metrics"]["tool_calls"] == 1
    assert summary["metrics"]["input_tokens"] == 1000
    assert summary["metrics"]["output_tokens"] == 200

    records = [json.loads(line) for line in tracer.log_path.read_text(encoding="utf-8").splitlines()]
    event_types = [r["event_type"] for r in records]
    assert event_types == ["run_started", "llm_call", "tool_call", "run_finished"]
