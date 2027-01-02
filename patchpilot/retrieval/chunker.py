"""Code chunker extracting functions, methods, and classes with line ranges.

Design choice: Prefer `tree-sitter` (`tree-sitter-python`) for syntax-accurate
AST chunking across Python repositories. When `tree-sitter` is not installed
(or for syntax errors / non-Python files), fall back explicitly to Python's
stdlib `ast` or fixed line windows and log which backend was used so behavior
is never hidden.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("patchpilot.retrieval.chunker")

IGNORED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "node_modules",
        ".qdrant",
        ".patchpilot_traces",
        "dist",
        "build",
    }
)
SUPPORTED_EXTENSIONS = frozenset({".py"})
FALLBACK_WINDOW_LINES = 80
FALLBACK_OVERLAP_LINES = 15
MAX_FILE_BYTES = 512_000


@dataclass(frozen=True)
class CodeChunk:
    """One retrievable code unit with source provenance and 1-indexed lines."""

    chunk_id: str
    path: str
    symbol: str
    kind: str  # "function", "method", "class", "module_window"
    start_line: int
    end_line: int
    content: str
    parser: str  # "tree-sitter", "python-ast", "line-window"

    def to_embedding_text(self) -> str:
        """Render chunk with lightweight provenance header for BM25 and embeddings."""
        return (
            f"file: {self.path} | symbol: {self.symbol} | kind: {self.kind} "
            f"| lines: {self.start_line}-{self.end_line}\n{self.content}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "path": self.path,
            "symbol": self.symbol,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "content": self.content,
            "parser": self.parser,
        }


def make_chunk_id(path: str, symbol: str, start_line: int, end_line: int) -> str:
    """Deterministic chunk ID so re-indexing the same repo is idempotent."""
    raw = f"{path}:{symbol}:{start_line}-{end_line}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _is_secret_file(file_path: Path) -> bool:
    name = file_path.name
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def _try_load_tree_sitter_parser() -> Any | None:
    """Return a configured Python `tree_sitter.Parser`, or None if unavailable."""
    try:
        import tree_sitter_python as tspython
        from tree_sitter import Language, Parser

        language = Language(tspython.language())
        return Parser(language)
    except Exception:
        return None


def _extract_ts_name(node: Any, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return "<anonymous>"
    return source_bytes[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")


def _chunk_with_tree_sitter(rel_path: str, source: str, parser: Any) -> list[CodeChunk]:
    """Walk a tree-sitter Python AST and emit classes, functions, and methods."""
    source_bytes = source.encode("utf-8")
    tree = parser.parse(source_bytes)
    if getattr(tree.root_node, "has_error", False):
        logger.warning("tree-sitter reported syntax errors in %s; falling back.", rel_path)
        return []
    lines = source.splitlines()
    chunks: list[CodeChunk] = []

    def emit(node: Any, symbol: str, kind: str) -> None:
        start_line = node.start_point[0] + 1
        end_line = min(node.end_point[0] + 1, len(lines))
        snippet = "\n".join(lines[start_line - 1 : end_line])
        if not snippet.strip():
            return
        chunks.append(
            CodeChunk(
                chunk_id=make_chunk_id(rel_path, symbol, start_line, end_line),
                path=rel_path,
                symbol=symbol,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                content=snippet,
                parser="tree-sitter",
            )
        )

    def walk(node: Any, class_prefix: str | None = None) -> None:
        for child in node.children:
            target = child
            if child.type == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is not None:
                    target = inner
            if target.type == "class_definition":
                cls_name = _extract_ts_name(target, source_bytes)
                full_name = f"{class_prefix}.{cls_name}" if class_prefix else cls_name
                emit(child, full_name, "class")
                body = target.child_by_field_name("body")
                if body is not None:
                    walk(body, class_prefix=full_name)
            elif target.type == "function_definition":
                fn_name = _extract_ts_name(target, source_bytes)
                full_name = f"{class_prefix}.{fn_name}" if class_prefix else fn_name
                kind = "method" if class_prefix else "function"
                emit(child, full_name, kind)

    walk(tree.root_node)
    return chunks


def _chunk_with_python_ast(rel_path: str, source: str) -> list[CodeChunk]:
    """Stdlib AST fallback extracting Python classes, functions, and methods."""
    tree = ast.parse(source)
    lines = source.splitlines()
    chunks: list[CodeChunk] = []

    def emit(node: ast.AST, symbol: str, kind: str) -> None:
        start_line = int(getattr(node, "lineno", 1))
        decorators = getattr(node, "decorator_list", [])
        if decorators:
            start_line = min(start_line, *(int(d.lineno) for d in decorators))
        end_line = int(getattr(node, "end_lineno", start_line))
        snippet = "\n".join(lines[start_line - 1 : end_line])
        if not snippet.strip():
            return
        chunks.append(
            CodeChunk(
                chunk_id=make_chunk_id(rel_path, symbol, start_line, end_line),
                path=rel_path,
                symbol=symbol,
                kind=kind,
                start_line=start_line,
                end_line=end_line,
                content=snippet,
                parser="python-ast",
            )
        )

    def walk_body(body: list[ast.stmt], class_prefix: str | None = None) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                full_name = f"{class_prefix}.{node.name}" if class_prefix else node.name
                emit(node, full_name, "class")
                walk_body(node.body, class_prefix=full_name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full_name = f"{class_prefix}.{node.name}" if class_prefix else node.name
                kind = "method" if class_prefix else "function"
                emit(node, full_name, kind)

    walk_body(tree.body)
    return chunks


def _chunk_with_line_windows(
    rel_path: str,
    source: str,
    window_lines: int = FALLBACK_WINDOW_LINES,
    overlap_lines: int = FALLBACK_OVERLAP_LINES,
) -> list[CodeChunk]:
    """Overlapping line-window fallback for unparseable or non-Python files."""
    lines = source.splitlines()
    if not lines:
        return []
    step = max(1, window_lines - overlap_lines)
    chunks: list[CodeChunk] = []
    start = 0
    while start < len(lines):
        end = min(start + window_lines, len(lines))
        snippet = "\n".join(lines[start:end])
        if snippet.strip():
            start_line = start + 1
            symbol = f"{Path(rel_path).stem}:{start_line}-{end}"
            chunks.append(
                CodeChunk(
                    chunk_id=make_chunk_id(rel_path, symbol, start_line, end),
                    path=rel_path,
                    symbol=symbol,
                    kind="module_window",
                    start_line=start_line,
                    end_line=end,
                    content=snippet,
                    parser="line-window",
                )
            )
        if end >= len(lines):
            break
        start += step
    return chunks


def chunk_file(
    repo_root: Path,
    file_path: Path,
    *,
    _ts_parser: Any | None = None,
    _ts_checked: bool = False,
) -> list[CodeChunk]:
    """Chunk one source file into `CodeChunk` records."""
    root = repo_root.resolve()
    resolved = file_path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Refusing to chunk file outside repo root: {file_path}")
    if _is_secret_file(resolved):
        return []
    if resolved.stat().st_size > MAX_FILE_BYTES:
        logger.warning("Skipping large file (>%d bytes): %s", MAX_FILE_BYTES, resolved)
        return []

    try:
        source = resolved.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        logger.warning("Skipping unreadable file %s: %s", resolved, exc)
        return []

    if not source.strip():
        return []

    rel_path = resolved.relative_to(root).as_posix()
    if resolved.suffix == ".py":
        parser = _ts_parser if _ts_checked else _try_load_tree_sitter_parser()
        if parser is not None:
            try:
                chunks = _chunk_with_tree_sitter(rel_path, source, parser)
                if chunks:
                    return chunks
            except Exception as exc:
                logger.warning("tree-sitter failed for %s (%s); trying fallbacks.", rel_path, exc)
        try:
            chunks = _chunk_with_python_ast(rel_path, source)
            if chunks:
                return chunks
        except SyntaxError as exc:
            logger.warning("SyntaxError parsing %s (%s); using line-window fallback.", rel_path, exc)

    return _chunk_with_line_windows(rel_path, source)


def chunk_repository(
    repo_root: Path,
    extensions: frozenset[str] = SUPPORTED_EXTENSIONS,
) -> list[CodeChunk]:
    """Walk a repository and return all extracted code chunks."""
    root = repo_root.resolve()
    ts_parser = _try_load_tree_sitter_parser()
    if ts_parser is None:
        logger.warning(
            "tree-sitter-python not installed; using stdlib python-ast / line-window chunking."
        )

    chunks: list[CodeChunk] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix not in extensions or _is_secret_file(fpath):
                continue
            chunks.extend(
                chunk_file(root, fpath, _ts_parser=ts_parser, _ts_checked=True)
            )

    logger.info("Chunked %d code units from %s", len(chunks), root)
    return chunks

