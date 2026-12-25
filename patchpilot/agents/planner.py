"""Planner agent: converts a GitHub issue into a structured repair plan.

Design choice: Keep output strictly typed with Pydantic (`PlanOutput`) so the
Retriever gets clean `search_queries` and the Coder gets concrete `steps` and
a testable `hypothesis` without brittle regex scraping.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from patchpilot.llm import LLMClient
from patchpilot.observability import RunTracer

SYSTEM_INSTRUCTION = """You are PatchPilot's Planner agent.
Read the issue and optional repository file listing, then output ONLY valid JSON
with this exact schema:
{
  "hypothesis": "Brief root-cause hypothesis",
  "steps": ["Concrete step 1", "Concrete step 2"],
  "search_queries": ["query for hybrid code search"],
  "target_files_hint": ["path/to/likely_file.py"]
}
Be concise and specific. Do not write code patches."""


class PlanOutput(BaseModel):
    """Structured JSON plan emitted before retrieval and coding."""

    hypothesis: str = Field(min_length=1)
    steps: list[str] = Field(min_length=1)
    search_queries: list[str] = Field(min_length=1)
    target_files_hint: list[str] = Field(default_factory=list)

    def to_prompt_text(self) -> str:
        """Render the plan as concise Markdown context for the Coder agent."""
        lines = [f"Hypothesis: {self.hypothesis}", "Steps:"]
        for idx, step in enumerate(self.steps, start=1):
            lines.append(f"{idx}. {step}")
        if self.target_files_hint:
            lines.append("Likely files: " + ", ".join(self.target_files_hint))
        return "\n".join(lines)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return cleaned


def run_planner(
    *,
    issue: str,
    llm_client: LLMClient,
    model: str,
    repo_files: list[str] | None = None,
    tracer: RunTracer | None = None,
) -> PlanOutput:
    """Call the Planner LLM and validate its structured JSON plan."""
    if not issue.strip():
        raise ValueError("Issue description must not be empty.")

    prompt_parts = [f"## Issue\n{issue.strip()}"]
    if repo_files:
        preview = "\n".join(repo_files[:200])
        prompt_parts.append(f"## Repository Files (partial)\n{preview}")
    prompt = "\n\n".join(prompt_parts)

    schema = PlanOutput.model_json_schema()
    response = llm_client.generate_step(
        model=model,
        user_input=prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        response_format=schema,
    )
    if tracer is not None:
        tracer.log_llm_call(
            agent="planner",
            model=model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_seconds=response.latency_seconds,
        )

    raw_json = _strip_json_fences(response.text)
    parsed = json.loads(raw_json)
    plan = PlanOutput.model_validate(parsed)
    if tracer is not None:
        tracer.log_event("plan_created", plan.model_dump())
    return plan

