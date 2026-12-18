"""Hybrid code search with Reciprocal Rank Fusion (RRF) and LLM listwise reranking.

Design choice: Fuse sparse (BM25) and dense (cosine) rankings with RRF so we
never have to calibrate incompatible raw score scales. Optionally apply an LLM
listwise reranker on the top fused candidates; any reranker failure is logged
loudly and falls back cleanly to RRF ordering rather than failing silently.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from patchpilot.llm import LLMClient
from patchpilot.retrieval.chunker import CodeChunk
from patchpilot.retrieval.index import Embedder, HybridCodeIndex

logger = logging.getLogger("patchpilot.retrieval.search")

DEFAULT_RRF_K = 60

RERANK_SYSTEM_INSTRUCTION = """You are a code search reranker.
Given an issue or query and candidate code chunks, return a JSON object ranking
the candidate IDs from MOST relevant to LEAST relevant to solving the issue.
Output ONLY valid JSON: {"ranked_ids": ["id1", "id2", ...]}.
Include only IDs present in the candidate list."""


@dataclass(frozen=True)
class SearchHit:
    """One ranked code chunk returned by hybrid search."""

    chunk: CodeChunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None
    reranked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "path": self.chunk.path,
            "symbol": self.chunk.symbol,
            "kind": self.chunk.kind,
            "start_line": self.chunk.start_line,
            "end_line": self.chunk.end_line,
            "score": round(self.score, 6),
            "bm25_rank": self.bm25_rank,
            "dense_rank": self.dense_rank,
            "reranked": self.reranked,
            "content": self.chunk.content,
        }


def rrf_fuse(
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    *,
    k: int = DEFAULT_RRF_K,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[tuple[str, float, int | None, int | None]]:
    """Fuse BM25 and dense ranked lists using Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    bm25_ranks: dict[str, int] = {}
    dense_ranks: dict[str, int] = {}

    for rank, (chunk_id, _raw_score) in enumerate(bm25_results, start=1):
        bm25_ranks[chunk_id] = rank
        scores[chunk_id] = scores.get(chunk_id, 0.0) + bm25_weight / (k + rank)

    for rank, (chunk_id, _raw_score) in enumerate(dense_results, start=1):
        dense_ranks[chunk_id] = rank
        scores[chunk_id] = scores.get(chunk_id, 0.0) + dense_weight / (k + rank)

    fused = [
        (chunk_id, score, bm25_ranks.get(chunk_id), dense_ranks.get(chunk_id))
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda item: item[1], reverse=True)
    return fused


def _parse_ranked_ids(raw_text: str, valid_ids: set[str]) -> list[str]:
    """Parse JSON `ranked_ids` from reranker output (tolerates markdown fences)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    parsed = json.loads(cleaned)
    raw_ids = parsed.get("ranked_ids", [])
    if not isinstance(raw_ids, list):
        raise ValueError("Reranker JSON missing 'ranked_ids' list.")
    seen: set[str] = set()
    ordered: list[str] = []
    for cid in raw_ids:
        cid_str = str(cid)
        if cid_str in valid_ids and cid_str not in seen:
            seen.add(cid_str)
            ordered.append(cid_str)
    return ordered


def rerank_with_llm(
    query: str,
    candidates: list[SearchHit],
    *,
    llm_client: LLMClient,
    model: str,
) -> list[SearchHit]:
    """Reorder candidate hits using an LLM listwise reranker."""
    if len(candidates) <= 1:
        return candidates

    blocks = []
    for hit in candidates:
        c = hit.chunk
        snippet = c.content[:600]
        blocks.append(f"[{c.chunk_id}] {c.path}:{c.start_line}-{c.end_line} ({c.symbol})\n{snippet}")
    prompt = f"Query:\n{query}\n\nCandidates:\n" + "\n\n---\n\n".join(blocks)

    try:
        resp = llm_client.generate_step(
            model=model,
            user_input=prompt,
            system_instruction=RERANK_SYSTEM_INSTRUCTION,
            response_format={"type": "object", "properties": {"ranked_ids": {"type": "array", "items": {"type": "string"}}}, "required": ["ranked_ids"]},
        )
        valid_ids = {h.chunk.chunk_id for h in candidates}
        ranked_ids = _parse_ranked_ids(resp.text, valid_ids)
    except Exception as exc:
        logger.error("LLM reranker failed (%s); falling back to RRF ordering.", exc)
        return candidates

    by_id = {h.chunk.chunk_id: h for h in candidates}
    reordered: list[SearchHit] = []
    for cid in ranked_ids:
        orig = by_id.pop(cid)
        reordered.append(
            SearchHit(
                chunk=orig.chunk,
                score=orig.score,
                bm25_rank=orig.bm25_rank,
                dense_rank=orig.dense_rank,
                reranked=True,
            )
        )
    # Keep any candidates the model omitted at the end in original RRF order.
    for orig in candidates:
        if orig.chunk.chunk_id in by_id:
            reordered.append(orig)
    return reordered


def search_hybrid(
    index: HybridCodeIndex,
    embedder: Embedder,
    query: str,
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    llm_client: LLMClient | None = None,
    reranker_model: str | None = None,
    rrf_k: int = DEFAULT_RRF_K,
) -> tuple[list[SearchHit], float]:
    """Run BM25 + dense search, fuse with RRF, optionally rerank, return `(hits, latency_s)`."""
    start = time.monotonic()
    if not query.strip() or not index.chunks:
        return [], round(time.monotonic() - start, 4)

    bm25_hits = index.search_bm25(query, top_k=candidate_k)
    q_vec = embedder.embed_query(query)
    dense_hits = index.search_dense(q_vec, top_k=candidate_k)
    fused = rrf_fuse(bm25_hits, dense_hits, k=rrf_k)

    candidates = [
        SearchHit(
            chunk=index.chunk_by_id[cid],
            score=score,
            bm25_rank=b_rank,
            dense_rank=d_rank,
            reranked=False,
        )
        for cid, score, b_rank, d_rank in fused[:candidate_k]
        if cid in index.chunk_by_id
    ]

    if llm_client is not None and reranker_model:
        candidates = rerank_with_llm(
            query=query,
            candidates=candidates[: max(top_k * 2, 10)],
            llm_client=llm_client,
            model=reranker_model,
        )

    elapsed = round(time.monotonic() - start, 4)
    return candidates[:top_k], elapsed


def make_search_code_tool(
    index: HybridCodeIndex,
    embedder: Embedder,
    *,
    llm_client: LLMClient | None = None,
    reranker_model: str | None = None,
    candidate_k: int = 20,
) -> Callable[[str, int], dict[str, Any]]:
    """Return a `search_code(query, top_k=5)` callable matching `CoderToolBox`."""

    def search_code(query: str, top_k: int = 5) -> dict[str, Any]:
        if not query.strip():
            return {"ok": False, "error": "query must not be empty"}
        bounded_k = min(max(1, int(top_k)), 20)
        try:
            hits, elapsed = search_hybrid(
                index=index,
                embedder=embedder,
                query=query,
                top_k=bounded_k,
                candidate_k=max(candidate_k, bounded_k),
                llm_client=llm_client,
                reranker_model=reranker_model,
            )
        except Exception as exc:
            logger.error("search_code failed: %s", exc)
            return {"ok": False, "error": str(exc)}
        return {
            "ok": True,
            "query": query,
            "latency_seconds": elapsed,
            "results": [h.to_dict() for h in hits],
        }

    return search_code

