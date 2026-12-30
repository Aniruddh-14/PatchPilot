"""Unit tests for human-gated GitHub PR creation."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from patchpilot.tools.github_pr import (
    ApprovalRequiredError,
    PRRequest,
    open_github_pr,
    validate_pr_approval,
)


def _base_req(tmp_path: Path, *, approved: bool = True, actor: str = "aniruddh") -> PRRequest:
    return PRRequest(
        repo_slug="Aniruddh-14/PatchPilot",
        repo_root=tmp_path,
        branch_name="patchpilot/fix-123",
        base_branch="main",
        title="fix: discount math",
        body="Fixes percentage calculation.",
        commit_message="fix: discount math",
        approved=approved,
        approval_actor=actor,
    )


def test_pr_blocked_without_explicit_approval(tmp_path: Path) -> None:
    with pytest.raises(ApprovalRequiredError):
        validate_pr_approval(_base_req(tmp_path, approved=False, actor="aniruddh"))
    with pytest.raises(ApprovalRequiredError):
        validate_pr_approval(_base_req(tmp_path, approved=True, actor="   "))


def test_pr_validates_repo_slug_and_branch(tmp_path: Path) -> None:
    bad_slug = PRRequest(**{**_base_req(tmp_path).__dict__, "repo_slug": "not-a-slug"})
    with pytest.raises(ValueError, match="repo_slug"):
        validate_pr_approval(bad_slug)

    same_branch = PRRequest(**{**_base_req(tmp_path).__dict__, "branch_name": "main"})
    with pytest.raises(ValueError, match="different from base_branch"):
        validate_pr_approval(same_branch)


def test_open_github_pr_posts_expected_payload(tmp_path: Path) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        return httpx.Response(
            201,
            json={"number": 42, "html_url": "https://github.com/Aniruddh-14/PatchPilot/pull/42"},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        res = open_github_pr(
            _base_req(tmp_path),
            github_token="ghp_test_token",
            http_client=client,
            skip_git_push=True,
        )

    assert res.ok is True
    assert res.pr_number == 42
    assert res.pr_url == "https://github.com/Aniruddh-14/PatchPilot/pull/42"
    assert captured["url"] == "https://api.github.com/repos/Aniruddh-14/PatchPilot/pulls"
    assert captured["auth"] == "Bearer ghp_test_token"


def test_open_github_pr_handles_api_error(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(422, text="Validation Failed"))
    with httpx.Client(transport=transport) as client:
        res = open_github_pr(
            _base_req(tmp_path),
            github_token="ghp_test_token",
            http_client=client,
            skip_git_push=True,
        )
    assert res.ok is False
    assert "422" in (res.error or "")

