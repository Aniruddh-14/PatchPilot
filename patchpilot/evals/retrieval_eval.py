"""Retrieval evaluation harness measuring hit@1, hit@5, MRR, and latency.

Dataset format (JSONL, one labeled issue per line):
    {
        "issue_id": "pp-01",
        "repo_path": ".",
        "query": "Path traversal or symlink escape is not blocked when reading files",
        "gold_files": ["patchpilot/tools/fs_tools.py"],
        "gold_symbols": ["resolve_safe_path"]
    }

Run from repo root:
    python3 -m patchpilot.evals.retrieval_eval \
        --dataset patchpilot/evals/retrieval_dataset.example.jsonl \
        --embedder hashing --mode hybrid
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from patchpilot.config import load_settings
from patchpilot.retrieval.index import (
    Embedder,
    GeminiEmbedder,
    HybridCodeIndex,
    build_index,
    l2_normalize,
    tokenize_code,
)
from patchpilot.retrieval.search import SearchHit, search_hybrid

RetrievalMode = Literal["bm25", "dense", "hybrid"]


@dataclass(frozen=True)
class RetrievalExample:
    """One labeled query -> gold files / symbols evaluation record."""

    issue_id: str
    repo_path: str
    query: str
    gold_files: list[str]
    gold_symbols: list[str]


class HashingEmbedder:
    """Deterministic local token-hashing embedder for offline smoke tests.

    NOT a replacement for `gemini-embedding-001`; clearly labeled as
    `hashing-baseline` in reports so scores are never confused with real
    semantic embeddings.
    """

    def __init__(self, dimension: int = 256) -> None:
        self.model_name = "hashing-baseline"
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        for token in tokenize_code(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        return l2_normalize(vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def load_dataset(path: Path) -> list[RetrievalExample]:
    """Load labeled retrieval examples from a JSONL file."""
    examples: list[RetrievalExample] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        try:
            examples.append(
                RetrievalExample(
                    issue_id=str(raw["issue_id"]),
                    repo_path=str(raw.get("repo_path", ".")),
                    query=str(raw["query"]),
                    gold_files=[str(f) for f in raw.get("gold_files", [])],
                    gold_symbols=[str(s) for s in raw.get("gold_symbols", [])],
                )
            )
        except KeyError as exc:
            raise ValueError(f"Missing required field {exc} on line {line_no} of {path}") from exc
    return examples


def _is_hit(hit: SearchHit, example: RetrievalExample, match_symbol: bool = True) -> bool:
    file_match = hit.chunk.path in example.gold_files
    if not file_match:
        return False
    if not match_symbol or not example.gold_symbols:
        return True
    return any(
        sym == hit.chunk.symbol or hit.chunk.symbol.endswith(f".{sym}")
        for sym in example.gold_symbols
    )


def compute_metrics(
    ranked_lists: list[tuple[RetrievalExample, list[SearchHit], float]],
    *,
    match_symbol: bool = False,
) -> dict[str, Any]:
    """Compute hit@1, hit@5, MRR, and mean latency across labeled examples."""
    if not ranked_lists:
        return {"count": 0, "hit@1": 0.0, "hit@5": 0.0, "mrr": 0.0, "avg_latency_ms": 0.0}

    hit1 = 0
    hit5 = 0
    rr_sum = 0.0
    latencies: list[float] = []
    per_query: list[dict[str, Any]] = []

    for example, hits, elapsed in ranked_lists:
        latencies.append(elapsed)
        first_rank: int | None = None
        for rank, hit in enumerate(hits, start=1):
            if _is_hit(hit, example, match_symbol=match_symbol):
                first_rank = rank
                break
        if first_rank is not None:
            if first_rank <= 1:
                hit1 += 1
            if first_rank <= 5:
                hit5 += 1
            rr_sum += 1.0 / first_rank
        per_query.append(
            {
                "issue_id": example.issue_id,
                "first_rank": first_rank,
                "top_files": [h.chunk.path for h in hits[:5]],
                "top_symbols": [f"{h.chunk.path}:{h.chunk.symbol}" for h in hits[:5]],
                "latency_ms": round(elapsed * 1000, 2),
            }
        )

    n = len(ranked_lists)
    return {
        "count": n,
        "match_symbol": match_symbol,
        "hit@1": round(hit1 / n, 4),
        "hit@5": round(hit5 / n, 4),
        "mrr": round(rr_sum / n, 4),
        "avg_latency_ms": round((sum(latencies) / n) * 1000, 2),
        "per_query": per_query,
    }


def _retrieve_for_mode(
    index: HybridCodeIndex,
    embedder: Embedder,
    query: str,
    mode: RetrievalMode,
    top_k: int = 5,
) -> tuple[list[SearchHit], float]:
    import time

    if mode == "hybrid":
        return search_hybrid(index=index, embedder=embedder, query=query, top_k=top_k)

    start = time.monotonic()
    if mode == "bm25":
        pairs = index.search_bm25(query, top_k=top_k)
        hits = [
            SearchHit(chunk=index.chunk_by_id[cid], score=s, bm25_rank=r, dense_rank=None)
            for r, (cid, s) in enumerate(pairs, start=1)
        ]
    elif mode == "dense":
        q_vec = embedder.embed_query(query)
        pairs = index.search_dense(q_vec, top_k=top_k)
        hits = [
            SearchHit(chunk=index.chunk_by_id[cid], score=s, bm25_rank=None, dense_rank=r)
            for r, (cid, s) in enumerate(pairs, start=1)
        ]
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")
    return hits, round(time.monotonic() - start, 4)


def evaluate_dataset(
    examples: list[RetrievalExample],
    embedder: Embedder,
    *,
    mode: RetrievalMode = "hybrid",
    top_k: int = 5,
    base_dir: Path | None = None,
    index_dir: Path | None = None,
) -> dict[str, Any]:
    """Index each unique repo once (or load cached index), run all queries, return metrics."""
    indexes: dict[Path, HybridCodeIndex] = {}
    results: list[tuple[RetrievalExample, list[SearchHit], float]] = []

    for ex in examples:
        raw_repo = Path(ex.repo_path)
        repo_dir = (
            raw_repo.resolve()
            if raw_repo.is_absolute() or base_dir is None
            else (base_dir / raw_repo).resolve()
        )
        if repo_dir not in indexes:
            if index_dir is not None and (index_dir / "index_meta.json").exists():
                indexes[repo_dir] = HybridCodeIndex.load(
                    index_dir,
                    expected_model=embedder.model_name,
                    expected_dim=embedder.dimension,
                )
            else:
                indexes[repo_dir] = build_index(repo_dir, embedder=embedder, persist_dir=index_dir)
        hits, elapsed = _retrieve_for_mode(indexes[repo_dir], embedder, ex.query, mode, top_k=top_k)
        results.append((ex, hits, elapsed))

    file_metrics = compute_metrics(results, match_symbol=False)
    symbol_metrics = compute_metrics(results, match_symbol=True)
    return {
        "mode": mode,
        "embedder": embedder.model_name,
        "file_metrics": file_metrics,
        "symbol_metrics": symbol_metrics,
    }


def _build_embedder(name: str) -> Embedder:
    if name == "hashing":
        return HashingEmbedder()
    if name == "gemini":
        settings = load_settings()
        return GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model_name=settings.embedding_model,
            dimension=settings.embedding_dim,
        )
    raise ValueError(f"Unknown embedder {name!r}; expected 'hashing' or 'gemini'.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PatchPilot retrieval hit@5.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("patchpilot/evals/retrieval_dataset.example.jsonl"),
    )
    parser.add_argument("--embedder", choices=["hashing", "gemini"], default="hashing")
    parser.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args()

    examples = load_dataset(args.dataset)
    embedder = _build_embedder(args.embedder)
    report = evaluate_dataset(
        examples,
        embedder=embedder,
        mode=args.mode,
        top_k=args.top_k,
        base_dir=args.base_dir,
        index_dir=args.index_dir,
    )
    fm = report["file_metrics"]
    sm = report["symbol_metrics"]
    print(f"Embedder: {report['embedder']} | Mode: {report['mode']} | Queries: {fm['count']}")
    print(
        f"File-level  -> hit@1: {fm['hit@1']:.2%}, hit@5: {fm['hit@5']:.2%}, "
        f"MRR: {fm['mrr']:.4f}, avg_latency: {fm['avg_latency_ms']} ms"
    )
    print(
        f"Symbol-level-> hit@1: {sm['hit@1']:.2%}, hit@5: {sm['hit@5']:.2%}, "
        f"MRR: {sm['mrr']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

