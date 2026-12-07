"""Git workspace helpers (read-only inspection and credential-free cloning).

Design choice: Clone into a clean temporary directory and strip remote URLs /
credential helpers before mounting into the sandbox container. Pushing and PR
creation are intentionally omitted until Phase 4's explicit human approval gate.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger("patchpilot.git")


def _run_git(args: list[str], cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    """Run a git command with no interactive prompts."""
    env = {
        "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin",
        "GIT_TERMINAL_PROMPT": "0",
        "HOME": "/tmp",
    }
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )


def _strip_url_credentials(url: str) -> str:
    """Remove embedded username/token from HTTP(S) git remote URLs."""
    parsed = urlparse(url)
    if parsed.scheme in {"http", "https"} and (parsed.username or parsed.password):
        host = parsed.hostname or ""
        if parsed.port:
            host = f"{host}:{parsed.port}"
        return urlunparse(parsed._replace(netloc=host))
    return url


def _sanitize_git_config(repo_dir: Path) -> None:
    """Remove remote credentials and disable credential helpers in a cloned repo."""
    remotes = _run_git(["remote"], cwd=repo_dir)
    if remotes.returncode == 0:
        for remote in remotes.stdout.splitlines():
            remote = remote.strip()
            if not remote:
                continue
            url_proc = _run_git(["remote", "get-url", remote], cwd=repo_dir)
            if url_proc.returncode == 0:
                clean_url = _strip_url_credentials(url_proc.stdout.strip())
                if clean_url != url_proc.stdout.strip():
                    _run_git(["remote", "set-url", remote, clean_url], cwd=repo_dir)
                    logger.info("Stripped embedded credentials from remote %r", remote)
    _run_git(["config", "--local", "credential.helper", ""], cwd=repo_dir)


def clone_clean_repo(source: str | Path, dest_dir: Path, ref: str | None = None) -> dict[str, Any]:
    """Clone a local or remote repository into `dest_dir` without credentials."""
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    source_str = str(source)
    cmd = ["clone", "--no-hardlinks", source_str, str(dest_dir)]
    proc = _run_git(cmd, cwd=dest_dir.parent, timeout=120)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip() or f"git clone failed ({proc.returncode})"}

    if ref:
        checkout = _run_git(["checkout", ref], cwd=dest_dir)
        if checkout.returncode != 0:
            return {"ok": False, "error": checkout.stderr.strip() or f"git checkout {ref} failed"}

    _sanitize_git_config(dest_dir)
    return {"ok": True, "path": str(dest_dir)}


def git_diff(repo_root: Path, staged: bool = False) -> dict[str, Any]:
    """Return the current unified git diff and changed file list."""
    args = ["diff", "--cached"] if staged else ["diff"]
    diff_proc = _run_git(args, cwd=repo_root)
    if diff_proc.returncode != 0:
        return {"ok": False, "error": diff_proc.stderr.strip() or "git diff failed"}

    stat_args = [*args, "--name-only"]
    names_proc = _run_git(stat_args, cwd=repo_root)
    changed_files = [
        line.strip() for line in names_proc.stdout.splitlines() if line.strip()
    ]
    return {
        "ok": True,
        "diff": diff_proc.stdout,
        "changed_files": changed_files,
        "has_changes": bool(diff_proc.stdout.strip()),
    }


def git_status(repo_root: Path) -> dict[str, Any]:
    """Return short porcelain git status for the repository."""
    proc = _run_git(["status", "--short"], cwd=repo_root)
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip() or "git status failed"}
    return {"ok": True, "status": proc.stdout.strip()}


def reset_repo(repo_root: Path) -> dict[str, Any]:
    """Discard tracked modifications and remove untracked files inside `repo_root`."""
    res = _run_git(["checkout", "--", "."], cwd=repo_root)
    if res.returncode != 0:
        return {"ok": False, "error": res.stderr.strip() or "git checkout -- . failed"}
    clean = _run_git(["clean", "-fd"], cwd=repo_root)
    if clean.returncode != 0:
        return {"ok": False, "error": clean.stderr.strip() or "git clean -fd failed"}
    return {"ok": True}
