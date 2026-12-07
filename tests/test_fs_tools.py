"""Unit tests for path-confined filesystem tools."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchpilot.tools.fs_tools import (
    PathSecurityError,
    edit_file,
    grep,
    read_file,
    resolve_safe_path,
)


def test_resolve_safe_path_blocks_traversal_and_absolute(tmp_path: Path) -> None:
    with pytest.raises(PathSecurityError):
        resolve_safe_path(tmp_path, "../secret.txt")
    with pytest.raises(PathSecurityError):
        resolve_safe_path(tmp_path, "/etc/passwd")


def test_resolve_safe_path_blocks_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret", encoding="utf-8")
    link = tmp_path / "escape.txt"
    link.symlink_to(outside)
    try:
        with pytest.raises(PathSecurityError):
            resolve_safe_path(tmp_path, "escape.txt")
    finally:
        outside.unlink(missing_ok=True)


def test_read_file_returns_numbered_slice(tmp_path: Path) -> None:
    sample = tmp_path / "mod.py"
    sample.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    res = read_file(tmp_path, "mod.py", start_line=2, end_line=3)
    assert res["ok"] is True
    assert res["content"] == "2: line2\n3: line3"
    assert res["total_lines"] == 4


def test_read_file_missing_and_traversal(tmp_path: Path) -> None:
    assert read_file(tmp_path, "missing.py")["ok"] is False
    assert read_file(tmp_path, "../../etc/passwd")["ok"] is False


def test_edit_file_unique_replacement_and_ambiguity_error(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")

    ambiguous = edit_file(tmp_path, "app.py", "x = 1", "x = 9")
    assert ambiguous["ok"] is False
    assert "matched 2 times" in ambiguous["error"]

    missing = edit_file(tmp_path, "app.py", "z = 3", "z = 4")
    assert missing["ok"] is False

    unique = edit_file(tmp_path, "app.py", "y = 2", "y = 42")
    assert unique == {"ok": True, "path": "app.py", "replacements": 1}
    assert "y = 42" in target.read_text(encoding="utf-8")

    replace_all = edit_file(tmp_path, "app.py", "x = 1", "x = 9", replace_all=True)
    assert replace_all == {"ok": True, "path": "app.py", "replacements": 2}


def test_grep_finds_matches_and_ignores_git_dir(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("needle = true\n", encoding="utf-8")
    (tmp_path / "a.py").write_text("def foo():\n    return 'needle'\n", encoding="utf-8")

    res = grep(tmp_path, "needle")
    assert res["ok"] is True
    assert res["matches"] == [{"path": "a.py", "line": 2, "text": "    return 'needle'"}]
    assert res["truncated"] is False


def test_grep_invalid_regex_returns_error(tmp_path: Path) -> None:
    res = grep(tmp_path, "[unclosed")
    assert res["ok"] is False
    assert "Invalid regex" in res["error"]
