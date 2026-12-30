"""Aggregation and reporting helpers for SWE-bench Lite ablation runs."""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaskResult:
    """Normalized record for one evaluated task under one ablation config."""

    task_id: str
    ablation: str
    resolved: bool
    status: str
    steps: int
    review_rounds: int
    elapsed_seconds: float
    estimated_cost_usd: float
    input_tokens: int = 0
    output_tokens: int = 0
    hit_at_5: float | None = None
    failure_mode: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "ablation": self.ablation,
            "resolved": self.resolved,
            "status": self.status,
            "steps": self.steps,
            "review_rounds": self.review_rounds,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "hit_at_5": self.hit_at_5,
            "failure_mode": self.failure_mode,
        }


def summarize_ablation(results: list[TaskResult]) -> list[dict[str, Any]]:
    """Group task results by ablation config and compute summary statistics."""
    grouped: dict[str, list[TaskResult]] = defaultdict(list)
    for rec in results:
        grouped[rec.ablation].append(rec)

    rows: list[dict[str, Any]] = []
    for ablation in sorted(grouped):
        items = grouped[ablation]
        n = len(items)
        resolved_count = sum(1 for r in items if r.resolved)
        costs = [r.estimated_cost_usd for r in items]
        times = [r.elapsed_seconds for r in items]
        steps = [r.steps for r in items]
        retries = [r.review_rounds for r in items]
        hits = [r.hit_at_5 for r in items if r.hit_at_5 is not None]
        failures = Counter(r.failure_mode for r in items if not r.resolved and r.failure_mode)

        rows.append(
            {
                "ablation": ablation,
                "tasks": n,
                "resolved": resolved_count,
                "resolved_pct": round((resolved_count / n) * 100.0, 1) if n else 0.0,
                "hit_at_5": round(statistics.mean(hits) * 100.0, 1) if hits else None,
                "avg_cost_usd": round(statistics.mean(costs), 4) if costs else 0.0,
                "median_cost_usd": round(statistics.median(costs), 4) if costs else 0.0,
                "avg_time_s": round(statistics.mean(times), 2) if times else 0.0,
                "median_time_s": round(statistics.median(times), 2) if times else 0.0,
                "avg_steps": round(statistics.mean(steps), 2) if steps else 0.0,
                "avg_retries": round(statistics.mean(retries), 2) if retries else 0.0,
                "failure_modes": dict(failures),
            }
        )
    return rows


def render_markdown_table(summary_rows: list[dict[str, Any]]) -> str:
    """Format ablation summary rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Ablation | Tasks | Resolved | Avg `hit@5` | Avg Cost | Med Cost | Avg Time | Avg Steps | Avg Retries |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary_rows:
        hit_str = f"{row['hit_at_5']:.1f}%" if row["hit_at_5"] is not None else "n/a"
        lines.append(
            f"| `{row['ablation']}` | {row['tasks']} | "
            f"{row['resolved']}/{row['tasks']} ({row['resolved_pct']:.1f}%) | "
            f"{hit_str} | ${row['avg_cost_usd']:.4f} | ${row['median_cost_usd']:.4f} | "
            f"{row['avg_time_s']:.2f}s | {row['avg_steps']:.2f} | {row['avg_retries']:.2f} |"
        )
    return "\n".join(lines)


def write_results(
    results: list[TaskResult],
    output_dir: Path,
    *,
    prefix: str = "swebench_eval",
) -> dict[str, Path]:
    """Write raw JSON, summary CSV, and Markdown table to `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_ablation(results)

    json_path = output_dir / f"{prefix}.json"
    csv_path = output_dir / f"{prefix}.csv"
    md_path = output_dir / f"{prefix}.md"

    json_path.write_text(
        json.dumps(
            {"summary": summary, "tasks": [r.to_dict() for r in results]},
            indent=2,
        ),
        encoding="utf-8",
    )

    fieldnames = [
        "ablation",
        "tasks",
        "resolved",
        "resolved_pct",
        "hit_at_5",
        "avg_cost_usd",
        "median_cost_usd",
        "avg_time_s",
        "median_time_s",
        "avg_steps",
        "avg_retries",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary:
            writer.writerow({k: row.get(k) for k in fieldnames})

    md_path.write_text(render_markdown_table(summary) + "\n", encoding="utf-8")
    return {"json": json_path, "csv": csv_path, "md": md_path}

