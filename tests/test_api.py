"""Unit tests for the FastAPI backend and human-gated approval endpoints."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from patchpilot.agents.coder import CoderResult
from patchpilot.app.api import create_app
from patchpilot.app.ui import SessionOutput, TraceStep
from patchpilot.tools.github_pr import PRResult

FIXTURE_TOY_REPO = Path(__file__).parent / "fixtures" / "toy_repo"


def _init_repo(dest: Path) -> None:
    shutil.copytree(
        FIXTURE_TOY_REPO, dest, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    subprocess.run(["git", "init"], cwd=dest, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=dest, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=dest, check=True, capture_output=True)


def _fake_executor(**kwargs: Any) -> SessionOutput:
    return SessionOutput(
        run_id="run123",
        workspace_path=str(kwargs["repo_path"]),
        result=CoderResult(
            status="completed",
            steps_taken=3,
            final_message="Fixed discount formula.",
            diff="- a\n+ b\n",
            changed_files=["billing.py"],
            tests_passed=True,
        ),
        steps=[TraceStep("tool_call", "Tool `edit_file` (ok)", {"arguments": {}, "result": "{}"}, ok=True)],
        metrics={"input_tokens": 100, "output_tokens": 50, "estimated_cost_usd": 0.01, "elapsed_seconds": 0.5},
        trace_path="/tmp/trace.jsonl",
        plan={"hypothesis": "Flat subtraction bug."},
        reviews=[{"decision": "approve", "tests_pass": True, "diff_minimal": True, "no_unrelated_changes": True, "matches_issue": True, "reasons": ["ok"]}],
        workflow_status="awaiting_human_approval",
    )


def _fake_pr_opener(req: Any, github_token: str) -> PRResult:
    return PRResult(
        ok=True,
        branch=req.branch_name,
        pr_number=7,
        pr_url="https://github.com/Aniruddh-14/PatchPilot/pull/7",
    )


def test_api_run_and_approval_gate(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    client = TestClient(create_app(run_executor=_fake_executor, pr_opener=_fake_pr_opener))

    assert client.get("/health").json()["status"] == "ok"

    # Missing repo fails cleanly.
    bad = client.post("/runs", json={"repo_path": str(tmp_path / "nope"), "issue": "bug"})
    assert bad.status_code == 400

    # Create run and inspect it.
    created = client.post("/runs", json={"repo_path": str(repo), "issue": "Fix discount"})
    assert created.status_code == 200
    assert created.json()["run_id"] == "run123"
    assert created.json()["workflow_status"] == "awaiting_human_approval"

    fetched = client.get("/runs/run123")
    assert fetched.status_code == 200
    assert fetched.json()["changed_files"] == ["billing.py"]

    # Unapproved or missing actor must return 403.
    denied_flag = client.post(
        "/runs/run123/approve",
        json={"approved": False, "actor": "aniruddh", "repo_slug": "Aniruddh-14/PatchPilot"},
    )
    assert denied_flag.status_code == 403

    denied_actor = client.post(
        "/runs/run123/approve",
        json={"approved": True, "actor": "   ", "repo_slug": "Aniruddh-14/PatchPilot"},
    )
    assert denied_actor.status_code == 403

    # Explicit approval succeeds.
    ok = client.post(
        "/runs/run123/approve",
        json={"approved": True, "actor": "aniruddh", "repo_slug": "Aniruddh-14/PatchPilot"},
    )
    assert ok.status_code == 200
    assert ok.json()["pr_number"] == 7


def test_api_reject_run(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    client = TestClient(create_app(run_executor=_fake_executor, pr_opener=_fake_pr_opener))
    client.post("/runs", json={"repo_path": str(repo), "issue": "Fix discount"})

    rej = client.post("/runs/run123/reject", json={"actor": "aniruddh", "reason": "Want different fix"})
    assert rej.status_code == 200
    assert rej.json()["state"] == "rejected"
    assert client.get("/runs/missing").status_code == 404

