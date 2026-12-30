"""Human-gated GitHub PR creation helper.

Design choice: Pushing and opening a PR are ALWAYS gated by an explicit
`approved=True` flag plus a non-empty `approval_actor`. Missing approval raises
`PermissionError` immediately so no automated agent path can ever push code
without human confirmation.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("patchpilot.github_pr")

REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


class ApprovalRequiredError(PermissionError):
    """Raised when PR creation is attempted without explicit human approval."""


@dataclass(frozen=True)
class PRRequest:
    """Inputs required to push an approved patch and open a GitHub PR."""

    repo_slug: str  # "owner/repo"
    repo_root: Path
    branch_name: str
    base_branch: str
    title: str
    body: str
    commit_message: str
    approved: bool
    approval_actor: str


@dataclass(frozen=True)
class PRResult:
    """Normalized outcome of creating a GitHub pull request."""

    ok: bool
    branch: str
    pr_number: int | None
    pr_url: str | None
    error: str | None = None


def validate_pr_approval(req: PRRequest) -> None:
    """Enforce explicit human approval and basic identifier safety."""
    if req.approved is not True:
        raise ApprovalRequiredError(
            "Refusing to push or open a PR without explicit human approval (approved=True)."
        )
    if not req.approval_actor.strip():
        raise ApprovalRequiredError(
            "Refusing to push or open a PR without a non-empty approval_actor."
        )
    if not REPO_SLUG_RE.match(req.repo_slug.strip()):
        raise ValueError(f"Invalid GitHub repo_slug: {req.repo_slug!r} (expected 'owner/repo').")
    if not req.branch_name.strip() or req.branch_name.strip() == req.base_branch.strip():
        raise ValueError("branch_name must be non-empty and different from base_branch.")


def _run_git(args: list[str], cwd: Path, extra_env: dict[str, str] | None = None) -> None:
    env = {
        "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin",
        "GIT_TERMINAL_PROMPT": "0",
        "HOME": "/tmp",
        **(extra_env or {}),
    }
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")


def open_github_pr(
    req: PRRequest,
    *,
    github_token: str,
    http_client: httpx.Client | None = None,
    skip_git_push: bool = False,
) -> PRResult:
    """Create a branch, commit staged changes, push, and open a GitHub PR.

    `skip_git_push=True` is intended only for unit tests verifying the REST API
    contract without contacting a remote git host.
    """
    validate_pr_approval(req)
    if not github_token.strip():
        raise ValueError("GITHUB_TOKEN is required to open a pull request.")

    logger.info(
        "Human approval granted by %r for %s (%s -> %s)",
        req.approval_actor,
        req.repo_slug,
        req.branch_name,
        req.base_branch,
    )

    if not skip_git_push:
        _run_git(["checkout", "-B", req.branch_name], cwd=req.repo_root)
        _run_git(["add", "-A"], cwd=req.repo_root)
        _run_git(
            [
                "-c",
                f"user.name={req.approval_actor}",
                "-c",
                "user.email=patchpilot-bot@users.noreply.github.com",
                "commit",
                "-m",
                req.commit_message,
            ],
            cwd=req.repo_root,
        )
        # Push using a temporary authenticated URL via header rather than persisting tokens in .git/config.
        push_url = f"https://github.com/{req.repo_slug}.git"
        _run_git(
            [
                "-c",
                f"http.extraheader=AUTHORIZATION: bearer {github_token}",
                "push",
                push_url,
                f"HEAD:refs/heads/{req.branch_name}",
            ],
            cwd=req.repo_root,
        )

    api_url = f"https://api.github.com/repos/{req.repo_slug}/pulls"
    headers = {
        "Authorization": f"Bearer {github_token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    payload: dict[str, Any] = {
        "title": req.title,
        "body": f"{req.body}\n\n---\n*Approved by `{req.approval_actor}` via PatchPilot.*",
        "head": req.branch_name,
        "base": req.base_branch,
    }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0)
    try:
        resp = client.post(api_url, headers=headers, json=payload)
        if resp.status_code not in {200, 201}:
            return PRResult(
                ok=False,
                branch=req.branch_name,
                pr_number=None,
                pr_url=None,
                error=f"GitHub API returned {resp.status_code}: {resp.text[:300]}",
            )
        data = resp.json()
        return PRResult(
            ok=True,
            branch=req.branch_name,
            pr_number=data.get("number"),
            pr_url=data.get("html_url"),
        )
    finally:
        if owns_client:
            client.close()

