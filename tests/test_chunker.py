"""Unit tests for AST/tree-sitter code chunker."""

from __future__ import annotations

from pathlib import Path

from patchpilot.retrieval.chunker import chunk_file, chunk_repository, make_chunk_id


def test_chunk_file_extracts_classes_methods_and_functions(tmp_path: Path) -> None:
    sample = tmp_path / "service.py"
    sample.write_text(
        '''"""Sample service module."""

def helper(x: int) -> int:
    return x + 1

class Calculator:
    """Simple math helper."""

    def add(self, a: int, b: int) -> int:
        return a + b

    def sub(self, a: int, b: int) -> int:
        return a - b
''',
        encoding="utf-8",
    )

    chunks = chunk_file(tmp_path, sample)
    symbols = {c.symbol: c for c in chunks}
    assert "helper" in symbols
    assert "Calculator" in symbols
    assert "Calculator.add" in symbols
    assert "Calculator.sub" in symbols
    assert symbols["helper"].kind == "function"
    assert symbols["Calculator"].kind == "class"
    assert symbols["Calculator.add"].kind == "method"
    assert symbols["helper"].start_line == 3
    assert symbols["Calculator.sub"].end_line == 13
    assert symbols["helper"].parser in {"tree-sitter", "python-ast"}


def test_chunk_file_falls_back_to_line_window_on_syntax_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n    pass\n", encoding="utf-8")

    chunks = chunk_file(tmp_path, broken)
    assert len(chunks) == 1
    assert chunks[0].parser == "line-window"
    assert chunks[0].kind == "module_window"


def test_chunk_repository_skips_secrets_and_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "ignored.py").write_text("def bad(): pass\n", encoding="utf-8")
    (tmp_path / ".env").write_text("GEMINI_API_KEY=secret\n", encoding="utf-8")
    (tmp_path / "app.py").write_text("def real_fn():\n    return 42\n", encoding="utf-8")

    chunks = chunk_repository(tmp_path)
    assert [c.path for c in chunks] == ["app.py"]
    assert [c.symbol for c in chunks] == ["real_fn"]


def test_make_chunk_id_is_deterministic() -> None:
    a = make_chunk_id("a.py", "foo", 1, 10)
    b = make_chunk_id("a.py", "foo", 1, 10)
    c = make_chunk_id("a.py", "foo", 1, 11)
    assert a == b
    assert a != c

