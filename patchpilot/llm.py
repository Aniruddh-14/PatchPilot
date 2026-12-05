"""Thin LLM client abstraction (default: Gemini API via `google-genai`).

Design choice: Isolate provider SDK calls behind a small `generate_step` method
returning normalized `ToolCall` and `TokenUsage` dataclasses. Agents stay
provider-agnostic and unit tests can pass a scripted fake client easily.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from patchpilot.config import Settings


@dataclass(frozen=True)
class ToolCall:
    """Normalized function call requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class TokenUsage:
    """Token counts returned by a single LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from one LLM step."""

    interaction_id: str | None
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_seconds: float = 0.0


class LLMClient(Protocol):
    """Protocol implemented by real and fake LLM clients."""

    def generate_step(
        self,
        *,
        model: str,
        user_input: str | list[dict[str, Any]],
        system_instruction: str,
        tools: list[dict[str, Any]] | None = None,
        previous_interaction_id: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def format_function_results(results: list[tuple[ToolCall, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Convert executed tool outputs into Gemini Interactions `function_result` items."""
    return [
        {
            "type": "function_result",
            "name": call.name,
            "call_id": call.id,
            "result": [{"type": "text", "text": json.dumps(output, default=str)}],
        }
        for call, output in results
    ]


def _extract_usage(interaction: Any) -> TokenUsage:
    """Pull input/output token counts from an Interaction object if present."""
    usage = getattr(interaction, "usage", None)
    if usage is None:
        return TokenUsage()
    input_tokens = int(getattr(usage, "total_input_tokens", None) or getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "total_output_tokens", None) or getattr(usage, "output_tokens", 0) or 0)
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)


class GeminiLLMClient:
    """Gemini API client using the current `google-genai` Interactions API.

    Note: `tools`, `system_instruction`, and `response_format` are
    interaction-scoped in the Interactions API, so this wrapper passes them on
    every turn explicitly.
    """

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your .env file (see .env.example)."
            )
        from google import genai

        self._client = genai.Client(api_key=api_key)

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
        kwargs: dict[str, Any] = {
            "model": model,
            "input": user_input,
            "system_instruction": system_instruction,
        }
        if tools:
            kwargs["tools"] = tools
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if response_format:
            kwargs["response_format"] = response_format

        start = time.monotonic()
        interaction = self._client.interactions.create(**kwargs)
        latency = time.monotonic() - start

        tool_calls: list[ToolCall] = []
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) == "function_call":
                raw_args = getattr(step, "arguments", None) or {}
                tool_calls.append(
                    ToolCall(
                        id=str(getattr(step, "id", "")),
                        name=str(getattr(step, "name", "")),
                        arguments=dict(raw_args),
                    )
                )

        return LLMResponse(
            interaction_id=getattr(interaction, "id", None),
            text=getattr(interaction, "output_text", None) or "",
            tool_calls=tool_calls,
            usage=_extract_usage(interaction),
            latency_seconds=latency,
        )


def build_llm_client(settings: Settings) -> LLMClient:
    """Create the configured LLM client from `Settings`."""
    if settings.llm_provider == "gemini":
        return GeminiLLMClient(api_key=settings.gemini_api_key)
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.llm_provider!r}")
