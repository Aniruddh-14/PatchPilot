"""FastAPI backend exposing PatchPilot runs and the human-gated PR approval API.

Design choice: Keep PR creation strictly behind `POST /runs/{run_id}/approve`
requiring `approved=True` and a non-empty `actor`. Any missing or false
approval returns HTTP 403 and never invokes `open_github_pr`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from patchpilot.app.ui import SessionOutput, run_coder_session, validate_repo_path
from patchpilot.config import load_settings
from patchpilot.tools.github_pr import ApprovalRequiredError, PRRequest, open_github_pr


class CreateRunRequest(BaseModel):
    repo_path: str = Field(min_length=1)
    issue: str = Field(min_length=1)
    use_rag: bool = True
    multi_agent: bool = True
    max_steps: int | None = Field(default=None, ge=1, le=50)
    model_override: str | None = None


class ApproveRunRequest(BaseModel):
    approved: bool
    actor: str = ""
    repo_slug: str = Field(min_length=3)
    branch_name: str = ""
    base_branch: str = "main"
    title: str = ""


class RejectRunRequest(BaseModel):
    actor: str = ""
    reason: str = ""


def _serialize_session(out: SessionOutput, approval_state: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "run_id": out.run_id,
        "workflow_status": out.workflow_status or out.result.status,
        "coder_status": out.result.status,
        "steps_taken": out.result.steps_taken,
        "tests_passed": out.result.tests_passed,
        "changed_files": out.result.changed_files,
        "diff": out.result.diff,
        "final_message": out.result.final_message,
        "plan": out.plan,
        "initial_hits": out.initial_hits,
        "reviews": out.reviews,
        "metrics": out.metrics,
        "trace_path": out.trace_path,
        "steps": [
            {"event_type": s.event_type, "summary": s.summary, "ok": s.ok, "details": s.details}
            for s in out.steps
        ],
        "approval": approval_state or {"state": "pending"},
    }


def create_app(
    *,
    run_executor: Any | None = None,
    pr_opener: Any | None = None,
) -> FastAPI:
    """Create the PatchPilot FastAPI application with injectable handlers for testing."""
    app = FastAPI(title="PatchPilot API", version="0.4.0")
    runs: dict[str, SessionOutput] = {}
    approvals: dict[str, dict[str, Any]] = {}

    executor = run_executor or run_coder_session
    opener = pr_opener or open_github_pr

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "patchpilot"}

    @app.post("/runs")
    def create_run(payload: CreateRunRequest) -> dict[str, Any]:
        repo_path, err = validate_repo_path(payload.repo_path)
        if err:
            raise HTTPException(status_code=400, detail=err)
        settings = load_settings()
        try:
            output = executor(
                repo_path=repo_path,
                issue=payload.issue,
                settings=settings,
                model_override=payload.model_override,
                max_steps=payload.max_steps,
                use_rag=payload.use_rag,
                multi_agent=payload.multi_agent,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        runs[output.run_id] = output
        approvals[output.run_id] = {"state": "pending"}
        return _serialize_session(output, approvals[output.run_id])

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        output = runs.get(run_id)
        if output is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        return _serialize_session(output, approvals.get(run_id))

    @app.post("/runs/{run_id}/approve")
    def approve_run(run_id: str, payload: ApproveRunRequest) -> dict[str, Any]:
        output = runs.get(run_id)
        if output is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        if not payload.approved or not payload.actor.strip():
            raise HTTPException(
                status_code=403,
                detail="Explicit human approval (approved=true and non-empty actor) is required.",
            )
        if not output.result.diff.strip():
            raise HTTPException(status_code=400, detail="Cannot open a PR for an empty diff.")

        settings = load_settings()
        branch = payload.branch_name.strip() or f"patchpilot/{run_id}"
        title = payload.title.strip() or f"fix: PatchPilot automated fix ({run_id})"
        req = PRRequest(
            repo_slug=payload.repo_slug.strip(),
            repo_root=Path(output.workspace_path),
            branch_name=branch,
            base_branch=payload.base_branch.strip() or "main",
            title=title,
            body=output.result.final_message or "Automated fix generated by PatchPilot.",
            commit_message=title,
            approved=payload.approved,
            approval_actor=payload.actor.strip(),
        )
        try:
            pr_res = opener(req, github_token=settings.github_token)
        except ApprovalRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        if not pr_res.ok:
            raise HTTPException(status_code=502, detail=pr_res.error or "GitHub PR creation failed.")

        approvals[run_id] = {
            "state": "approved",
            "actor": payload.actor.strip(),
            "branch": pr_res.branch,
            "pr_number": pr_res.pr_number,
            "pr_url": pr_res.pr_url,
        }
        return approvals[run_id]

    @app.post("/runs/{run_id}/reject")
    def reject_run(run_id: str, payload: RejectRunRequest) -> dict[str, Any]:
        if run_id not in runs:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")
        approvals[run_id] = {
            "state": "rejected",
            "actor": payload.actor.strip(),
            "reason": payload.reason.strip(),
        }
        return approvals[run_id]

    return app


app = create_app()

