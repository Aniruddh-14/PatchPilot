"""SWE-bench Lite subset runner with 4 ablation configs.

Design choice: Isolate task loading, ablation flags, and error capture so a
single task failure logs loudly and never discards earlier completed results.
Supports `--dry-run` to validate the full runner/metrics pipeline without
Docker or LLM API spend, and defaults to 30 tasks for live runs.

Usage:
    # Live run (requires `GEMINI_API_KEY`, Docker, and `datasets` package):
    python3 -m patchpilot.evals.run_swebench --ablation all --limit 30

    # Pipeline smoke check (offline, uses toy JSONL fixture records):
    python3 -m patchpilot.evals.run_swebench --dataset tasks.jsonl --ablation all --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from patchpilot.config import Settings, load_settings
from patchpilot.evals.metrics import TaskResult, render_markdown_table, summarize_ablation, write_results
from patchpilot.graph.workflow import WorkflowDeps, run_workflow
from patchpilot.llm import build_llm_client
from patchpilot.observability import RunTracer
from patchpilot.tools.git_tools import clone_clean_repo
from patchpilot.tools.sandbox import DockerSandbox, SandboxConfig, is_docker_available

logger = logging.getLogger("patchpilot.evals.swebench")


@dataclass(frozen=True)
class AblationConfig:
    """Feature flags toggling RAG and Planner/Reviewer agents."""

    name: str
    use_rag: bool
    enable_planner: bool
    enable_reviewer: bool


ABLATIONS: dict[str, AblationConfig] = {
    "single_no_rag": AblationConfig("single_no_rag", use_rag=False, enable_planner=False, enable_reviewer=False),
    "single_rag": AblationConfig("single_rag", use_rag=True, enable_planner=False, enable_reviewer=False),
    "multi_no_rag": AblationConfig("multi_no_rag", use_rag=False, enable_planner=True, enable_reviewer=True),
    "multi_rag": AblationConfig("multi_rag", use_rag=True, enable_planner=True, enable_reviewer=True),
}


def load_tasks_from_jsonl(path: Path, limit: int = 30) -> list[dict[str, Any]]:
    """Load SWE-bench-formatted tasks from a local JSONL file."""
    tasks: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        tasks.append(json.loads(line))
        if len(tasks) >= limit:
            break
    return tasks


def load_swebench_lite_tasks(limit: int = 30) -> list[dict[str, Any]]:
    """Load a subset of `princeton-nlp/SWE-bench_Lite` from HuggingFace datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install HuggingFace `datasets` (`pip install datasets`) or pass --dataset path.jsonl."
        ) from exc
    ds = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
    return [dict(ds[i]) for i in range(min(limit, len(ds)))]


def run_single_task(
    task: dict[str, Any],
    ablation: AblationConfig,
    settings: Settings,
    *,
    dry_run: bool = False,
) -> TaskResult:
    """Execute one task under one ablation configuration."""
    task_id = str(task.get("instance_id", "unknown"))
    if dry_run:
        return TaskResult(
            task_id=task_id,
            ablation=ablation.name,
            resolved=False,
            status="dry_run",
            steps=0,
            review_rounds=0,
            elapsed_seconds=0.0,
            estimated_cost_usd=0.0,
            failure_mode="dry_run_skipped_execution",
        )

    repo_url = task.get("repo_url") or f"https://github.com/{task['repo']}.git"
    base_commit = task.get("base_commit")
    issue = str(task.get("problem_statement", ""))

    docker_ok, reason = is_docker_available()
    if not docker_ok:
        raise RuntimeError(f"Docker daemon required for live SWE-bench evals: {reason}")

    with tempfile.TemporaryDirectory(prefix=f"pp_swe_{task_id}_") as td:
        repo_dir = Path(td) / "repo"
        clone_res = clone_clean_repo(repo_url, repo_dir, ref=base_commit)
        if not clone_res["ok"]:
            return TaskResult(
                task_id=task_id,
                ablation=ablation.name,
                resolved=False,
                status="clone_error",
                steps=0,
                review_rounds=0,
                elapsed_seconds=0.0,
                estimated_cost_usd=0.0,
                failure_mode=f"clone_error:{clone_res['error'][:80]}",
            )

        tracer = RunTracer(run_name=f"swe-{ablation.name}-{task_id}", settings=settings)
        sandbox = DockerSandbox(
            SandboxConfig(
                image=settings.sandbox_image,
                timeout_seconds=settings.sandbox_timeout_seconds,
                memory_limit=settings.sandbox_memory_limit,
                cpus=settings.sandbox_cpus,
                pids_limit=settings.sandbox_pids_limit,
                tmpfs_mb=settings.sandbox_tmpfs_mb,
            )
        )
        deps = WorkflowDeps(
            settings=settings,
            llm_client=build_llm_client(settings),
            sandbox=sandbox,
            tracer=tracer,
            enable_planner=ablation.enable_planner,
            enable_reviewer=ablation.enable_reviewer,
        )
        state = run_workflow(issue=issue, repo_root=repo_dir, deps=deps, use_rag=ablation.use_rag)
        metrics = state.get("metrics") or tracer.metrics.to_dict()
        status = str(state.get("status", "unknown"))
        resolved = bool(state.get("tests_passed") is True and status == "awaiting_human_approval")
        failure_mode = "" if resolved else status
        return TaskResult(
            task_id=task_id,
            ablation=ablation.name,
            resolved=resolved,
            status=status,
            steps=int(state.get("coder_steps_taken", 0)),
            review_rounds=int(state.get("review_rounds_used", 0)),
            elapsed_seconds=float(metrics.get("elapsed_seconds", 0.0)),
            estimated_cost_usd=float(metrics.get("estimated_cost_usd", 0.0)),
            input_tokens=int(metrics.get("input_tokens", 0)),
            output_tokens=int(metrics.get("output_tokens", 0)),
            failure_mode=failure_mode,
        )


def run_ablation_suite(
    tasks: list[dict[str, Any]],
    ablation_names: list[str],
    settings: Settings,
    *,
    output_dir: Path = Path("patchpilot/evals/results"),
    dry_run: bool = False,
) -> list[TaskResult]:
    """Run all selected ablations across `tasks` and write summary artifacts."""
    results: list[TaskResult] = []
    for name in ablation_names:
        cfg = ABLATIONS[name]
        for task in tasks:
            task_id = str(task.get("instance_id", "unknown"))
            try:
                rec = run_single_task(task, cfg, settings, dry_run=dry_run)
            except Exception as exc:
                logger.error("Task %s (%s) failed: %s", task_id, name, exc)
                rec = TaskResult(
                    task_id=task_id,
                    ablation=name,
                    resolved=False,
                    status="error",
                    steps=0,
                    review_rounds=0,
                    elapsed_seconds=0.0,
                    estimated_cost_usd=0.0,
                    failure_mode=type(exc).__name__,
                )
            results.append(rec)

    write_results(results, output_dir, prefix="swebench_dry_run" if dry_run else "swebench_lite")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PatchPilot SWE-bench Lite ablation suite.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional local JSONL task file.")
    parser.add_argument(
        "--ablation",
        choices=[*ABLATIONS.keys(), "all"],
        default="all",
    )
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--output-dir", type=Path, default=Path("patchpilot/evals/results"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    settings = load_settings()
    tasks = (
        load_tasks_from_jsonl(args.dataset, limit=args.limit)
        if args.dataset
        else ([{"instance_id": f"dry-{i:02d}"} for i in range(1, args.limit + 1)] if args.dry_run else load_swebench_lite_tasks(limit=args.limit))
    )
    ablation_names = list(ABLATIONS.keys()) if args.ablation == "all" else [args.ablation]
    results = run_ablation_suite(
        tasks,
        ablation_names,
        settings,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )
    print(render_markdown_table(summarize_ablation(results)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

