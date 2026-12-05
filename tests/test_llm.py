"""Tests for patchpilot.llm wrapper using a fake Interactions API client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from patchpilot.llm import GeminiLLMClient, ToolCall, format_function_results


class _FakeInteractions:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.last_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self._response


def test_format_function_results_matches_interactions_schema() -> None:
    call = ToolCall(id="fc_1", name="read_file", arguments={"path": "a.py"})
    payload = format_function_results([(call, {"ok": True, "content": "hi"})])
    assert payload == [
        {
            "type": "function_result",
            "name": "read_file",
            "call_id": "fc_1",
            "result": [{"type": "text", "text": '{"ok": true, "content": "hi"}'}],
        }
    ]


def test_gemini_client_requires_api_key() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLLMClient(api_key="")


def test_gemini_client_normalizes_steps_and_usage() -> None:
    fake_interaction = SimpleNamespace(
        id="int_42",
        output_text="Checking file now.",
        steps=[
            SimpleNamespace(type="thought", summary="Need to inspect billing.py"),
            SimpleNamespace(
                type="function_call",
                id="call_1",
                name="read_file",
                arguments={"path": "billing.py"},
            ),
        ],
        usage=SimpleNamespace(total_input_tokens=120, total_output_tokens=30),
    )
    fake_interactions = _FakeInteractions(fake_interaction)

    client = GeminiLLMClient.__new__(GeminiLLMClient)
    client._client = SimpleNamespace(interactions=fake_interactions)

    resp = client.generate_step(
        model="gemini-4-neon",
        user_input="Fix bug",
        system_instruction="Be concise",
        tools=[{"type": "function", "name": "read_file"}],
        previous_interaction_id="int_41",
    )

    assert resp.interaction_id == "int_42"
    assert resp.text == "Checking file now."
    assert resp.tool_calls == [
        ToolCall(id="call_1", name="read_file", arguments={"path": "billing.py"})
    ]
    assert resp.usage.input_tokens == 120
    assert resp.usage.output_tokens == 30
    assert fake_interactions.last_kwargs["tools"] == [{"type": "function", "name": "read_file"}]
    assert fake_interactions.last_kwargs["system_instruction"] == "Be concise"
    assert fake_interactions.last_kwargs["previous_interaction_id"] == "int_41"
