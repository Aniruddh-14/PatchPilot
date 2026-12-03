"""Observability: Langfuse tracing + structured local JSONL mirror.

Design choice: Always write every LLM and tool event to a local JSONL file and
standard logger, even when Langfuse keys are missing. That guarantees we never
fail silently or lose run telemetry during local development and offline tests.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from patchpilot.config import Settings

logger = logging.getLogger("patchpilot.trace")

# Rough per-1M-token USD estimates (input, output) for cost reporting.
# Users can override or update as pricing changes.
MODEL_PRICES_PER_M_TOKENS: dict[str, tuple[float, float]] = {
    "gemini-4-carbon": (5.00, 20.00),
    "gemini-4-neon": (2.50, 10.00),
    "gemini-helium": (0.50, 2.00),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost for a single LLM call from token counts."""
    in_price, out_price = MODEL_PRICES_PER_M_TOKENS.get(model, (0.0, 0.0))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 6)


@dataclass
class RunMetrics:
    """Aggregated telemetry for one agent run."""

    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    started_at: float = field(default_factory=time.monotonic)

    @property
    def elapsed_seconds(self) -> float:
        return round(time.monotonic() - self.started_at, 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "elapsed_seconds": self.elapsed_seconds,
        }


class RunTracer:
    """Records structured trace events for a single PatchPilot run."""

    def __init__(
        self,
        run_name: str,
        settings: Settings | None = None,
        run_id: str | None = None,
        log_dir: Path | None = None,
    ) -> None:
        self.run_name = run_name
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.log_dir = Path(log_dir or (settings.trace_log_dir if settings else ".patchpilot_traces"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{self.run_id}.jsonl"
        self.metrics = RunMetrics()
        self._langfuse = None
        self._lf_trace = None

        if settings and settings.langfuse_enabled:
            self._init_langfuse(settings)
        else:
            logger.warning(
                "Langfuse keys not configured; writing traces locally to %s", self.log_path
            )

        self._write_event("run_started", {"run_name": run_name})

    def _init_langfuse(self, settings: Settings) -> None:
        """Initialize Langfuse client; log loudly if unavailable."""
        try:
            from langfuse import Langfuse

            self._langfuse = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            self._lf_trace = self._langfuse.trace(id=self.run_id, name=self.run_name)
        except Exception as exc:
            logger.error("Failed to initialize Langfuse (%s); continuing with local JSONL.", exc)
            self._langfuse = None
            self._lf_trace = None

    def _write_event(self, event_type: str, payload: dict[str, Any]) -> None:
        """Append one JSONL record and emit a structured log line."""
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "event_type": event_type,
            **payload,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        logger.info("[%s] %s %s", self.run_id, event_type, payload)

    def log_llm_call(
        self,
        agent: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_seconds: float,
        tool_call_names: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> float:
        """Record an LLM call with token counts, estimated cost, and latency."""
        cost = estimate_cost_usd(model, input_tokens, output_tokens)
        self.metrics.llm_calls += 1
        self.metrics.input_tokens += input_tokens
        self.metrics.output_tokens += output_tokens
        self.metrics.estimated_cost_usd += cost

        payload = {
            "agent": agent,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "estimated_cost_usd": cost,
            "latency_seconds": round(latency_seconds, 3),
            "tool_calls": tool_call_names or [],
            "metadata": metadata or {},
        }
        self._write_event("llm_call", payload)

        if self._lf_trace is not None:
            try:
                self._lf_trace.generation(
                    name=f"{agent}:{model}",
                    model=model,
                    usage={"input": input_tokens, "output": output_tokens},
                    metadata=payload,
                )
            except Exception as exc:
                logger.error("Langfuse generation log failed: %s", exc)
        return cost

    def log_tool_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        ok: bool,
        latency_seconds: float,
        result_preview: str = "",
    ) -> None:
        """Record a tool execution with status, latency, and result preview."""
        self.metrics.tool_calls += 1
        preview = result_preview[:2000]
        payload = {
            "tool_name": tool_name,
            "arguments": arguments,
            "ok": ok,
            "latency_seconds": round(latency_seconds, 3),
            "result_preview": preview,
        }
        self._write_event("tool_call", payload)

        if self._lf_trace is not None:
            try:
                self._lf_trace.span(
                    name=f"tool:{tool_name}",
                    input=arguments,
                    output={"ok": ok, "preview": preview},
                    metadata={"latency_seconds": round(latency_seconds, 3)},
                )
            except Exception as exc:
                logger.error("Langfuse span log failed: %s", exc)

    def log_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Record a general workflow event (e.g., loop detected, run finished)."""
        self._write_event(event_type, data)

    def finish(self, status: str, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        """Finalize run metrics and flush Langfuse buffers if active."""
        final = {"status": status, "metrics": self.metrics.to_dict(), **(summary or {})}
        self._write_event("run_finished", final)
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception as exc:
                logger.error("Langfuse flush failed: %s", exc)
        return final
