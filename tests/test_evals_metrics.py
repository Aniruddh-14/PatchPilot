"""Unit tests for SWE-bench ablation metrics aggregation and dry-run pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from patchpilot.config import Settings
from patchpilot.evals.metrics import (
    TaskResult,
    render_markdown_table,
    summarize_ablation,
    write_results,
)
from patchpilot.evals.run_swebench import run_ablation_suite


def test_summarize_ablation_and_write_results(tmp_path: Path) -> None:
    records = [
        TaskResult("t1", "single_no_rag", False, "max_steps_reached", 15, 0, 12.0, 0.08, failure_mode="max_steps_reached"),
        TaskResult("t2", "single_no_rag", True, "awaiting_human_approval", 6, 0, 8.0, 0.04),
        TaskResult("t1", "multi_rag", True, "awaiting_human_approval", 5, 1, 10.0, 0.06, hit_at_5=1.0),
        TaskResult("t2", "multi_rag", True, "awaiting_human_approval", 4, 0, 7.0, 0.05, hit_at_5=0.8),
    ]
    rows = summarize_ablation(records)
    by_name = {r["ablation"]: r for r in rows}

    assert by_name["single_no_rag"]["resolved_pct"] == 50.0
    assert by_name["single_no_rag"]["hit_at_5"] is None
    assert by_name["multi_rag"]["resolved_pct"] == 100.0
    assert by_name["multi_rag"]["hit_at_5"] == 90.0
    assert by_name["multi_rag"]["avg_retries"] == 0.5

    md = render_markdown_table(rows)
    assert "`multi_rag`" in md
    assert "90.0%" in md

    paths = write_results(records, tmp_path, prefix="unit_eval")
    assert paths["json"].exists() and paths["csv"].exists() and paths["md"].exists()
    data = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(data["tasks"]) == 4


def test_run_ablation_suite_dry_run_produces_all_outputs(tmp_path: Path) -> None:
    tasks = [{"instance_id": "swe-1"}, {"instance_id": "swe-2"}]
    results = run_ablation_suite(
        tasks,
        ["single_no_rag", "multi_rag"],
        Settings(_env_file=None),
        output_dir=tmp_path,
        dry_run=True,
    )
    assert len(results) == 4
    assert (tmp_path / "swebench_dry_run.json").exists()
    assert (tmp_path / "swebench_dry_run.csv").exists()
    assert (tmp_path / "swebench_dry_run.md").exists()

