"""Unit tests for credential-stripped cloning and git diff helpers."""

from __future__ import annotations

import subprocess
from pathlib import Path

from patchpilot.tools.git_tools import (
    _strip_url_credentials,
    clone_clean_repo,
    git_diff,
    git_status,
    reset_repo,
)


def _init_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True
    )
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=repo_dir, check=True)
    (repo_dir / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_strip_url_credentials() -> None:
    assert (
        _strip_url_credentials("https://x-access-token:ghp_secret@github.com/org/repo.git")
        == "https://github.com/org/repo.git"
    )
    assert _strip_url_credentials("https://github.com/org/repo.git") == "https://github.com/org/repo.git"


def test_clone_clean_repo_diff_and_reset(tmp_path: Path) -> None:
    src = tmp_path / "src_repo"
    dst = tmp_path / "cloned_repo"
    _init_repo(src)

    clone_res = clone_clean_repo(src, dst)
    assert clone_res["ok"] is True
    assert (dst / "hello.py").exists()

    # Credential helper must be disabled in the clean clone.
    cfg = subprocess.run(
        ["git", "config", "--local", "--get", "credential.helper"],
        cwd=dst,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cfg.stdout.strip() == ""

    assert git_diff(dst)["has_changes"] is False

    (dst / "hello.py").write_text("print('fixed')\n", encoding="utf-8")
    diff_res = git_diff(dst)
    assert diff_res["ok"] is True
    assert diff_res["has_changes"] is True
    assert diff_res["changed_files"] == ["hello.py"]
    assert "-print('hi')" in diff_res["diff"]
    assert "+print('fixed')" in diff_res["diff"]
    assert "M hello.py" in git_status(dst)["status"]

    assert reset_repo(dst)["ok"] is True
    assert git_diff(dst)["has_changes"] is False
