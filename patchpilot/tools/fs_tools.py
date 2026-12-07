"""Safe filesystem tools confined strictly to a repository root.

Design choice: Every tool resolves symlinks and enforces
`target.is_relative_to(repo_root)` before touching disk. `edit_file` uses exact
unique string replacement rather than fuzzy patching so failed edits fail
loudly with actionable feedback.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".venv", "venv", "node_modules"})
MAX_READ_LINES = 400
MAX_GREP_MATCHES = 100


class PathSecurityError(ValueError):
    """Raised when a tool attempts to access a path outside `repo_root`."""


def resolve_safe_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve `rel_path` inside `repo_root`, blocking traversal and symlink escapes."""
    root = repo_root.resolve()
    candidate = Path(rel_path)
    if candidate.is_absolute():
        raise PathSecurityError(f"Absolute paths are not allowed: {rel_path!r}")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise PathSecurityError(f"Path escapes repository root: {rel_path!r}")
    return resolved


def read_file(
    repo_root: Path,
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> dict[str, Any]:
    """Read a slice of a UTF-8 text file with 1-indexed line numbers."""
    if start_line < 1:
        return {"ok": False, "error": f"start_line must be >= 1, got {start_line}"}
    try:
        target = resolve_safe_path(repo_root, path)
    except PathSecurityError as exc:
        return {"ok": False, "error": str(exc)}

    if not target.exists():
        return {"ok": False, "error": f"File not found: {path}"}
    if not target.is_file():
        return {"ok": False, "error": f"Path is not a file: {path}"}

    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return {"ok": False, "error": f"File is not valid UTF-8 text: {path}"}

    total = len(lines)
    stop = min(end_line if end_line is not None else start_line + MAX_READ_LINES - 1, total)
    if stop < start_line and total > 0:
        return {"ok": False, "error": f"end_line ({stop}) < start_line ({start_line})"}

    numbered = [
        f"{idx}: {lines[idx - 1]}"
        for idx in range(start_line, stop + 1)
        if 1 <= idx <= total
    ]
    truncated = end_line is None and total > stop
    return {
        "ok": True,
        "path": path,
        "start_line": start_line,
        "end_line": stop,
        "total_lines": total,
        "truncated": truncated,
        "content": "\n".join(numbered),
    }


def edit_file(
    repo_root: Path,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> dict[str, Any]:
    """Replace an exact text snippet in a repository file.

    By default `old_text` must occur exactly once so the agent cannot
    accidentally rewrite multiple unrelated blocks.
    """
    if not old_text:
        return {"ok": False, "error": "old_text must not be empty"}
    try:
        target = resolve_safe_path(repo_root, path)
    except PathSecurityError as exc:
        return {"ok": False, "error": str(exc)}

    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"File not found: {path}"}

    try:
        original = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return {"ok": False, "error": f"File is not valid UTF-8 text: {path}"}

    count = original.count(old_text)
    if count == 0:
        return {"ok": False, "error": f"old_text not found in {path}"}
    if count > 1 and not replace_all:
        return {
            "ok": False,
            "error": (
                f"old_text matched {count} times in {path}. "
                "Provide more surrounding context or set replace_all=True."
            ),
        }

    updated = original.replace(old_text, new_text) if replace_all else original.replace(old_text, new_text, 1)
    target.write_text(updated, encoding="utf-8")
    replacements = count if replace_all else 1
    return {"ok": True, "path": path, "replacements": replacements}


def grep(
    repo_root: Path,
    pattern: str,
    subdir: str = ".",
    max_matches: int = MAX_GREP_MATCHES,
    literal: bool = False,
) -> dict[str, Any]:
    """Search repository text files for a regex (or literal) pattern."""
    if not pattern:
        return {"ok": False, "error": "pattern must not be empty"}
    try:
        search_root = resolve_safe_path(repo_root, subdir)
    except PathSecurityError as exc:
        return {"ok": False, "error": str(exc)}

    if not search_root.exists():
        return {"ok": False, "error": f"Directory not found: {subdir}"}

    try:
        regex = re.compile(re.escape(pattern) if literal else pattern)
    except re.error as exc:
        return {"ok": False, "error": f"Invalid regex pattern: {exc}"}

    root_resolved = repo_root.resolve()
    cap = min(max(1, max_matches), MAX_GREP_MATCHES)
    matches: list[dict[str, Any]] = []
    truncated = False

    paths_to_scan = [search_root] if search_root.is_file() else None
    if paths_to_scan is None:
        paths_to_scan = []
        for dirpath, dirnames, filenames in os.walk(search_root):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                paths_to_scan.append(Path(dirpath) / fname)

    for file_path in paths_to_scan:
        if not file_path.resolve().is_relative_to(root_resolved):
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = file_path.resolve().relative_to(root_resolved).as_posix()
        for line_no, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append({"path": rel, "line": line_no, "text": line[:200]})
                if len(matches) >= cap:
                    truncated = True
                    return {"ok": True, "matches": matches, "truncated": truncated}

    return {"ok": True, "matches": matches, "truncated": truncated}
