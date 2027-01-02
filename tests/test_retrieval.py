"""Unit and integration tests for hybrid retrieval, RRF, reranking, and hit@5 eval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from patchpilot.evals.retrieval_eval import (
    HashingEmbedder,
    evaluate_dataset,
    load_dataset,
)
from patchpilot.llm import LLMResponse
from patchpilot.retrieval.index import HybridCodeIndex, build_index
from patchpilot.retrieval.search import (
    make_search_code_tool,
    rerank_with_llm,
    rrf_fuse,
    search_hybrid,
)

REPO_ROOT = Path(__file__).parent.parent


class _FakeRerankLLM:
    def __init__(self, response_text: str, should_fail: bool = False) -> None:
        self._text = response_text
        self._should_fail = should_fail

    def generate_step(self, **kwargs: Any) -> LLMResponse:
        if self._should_fail:
            raise RuntimeError("reranker unavailable")
        return LLMResponse(interaction_id="r1", text=self._text)


def _create_mini_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "auth.py").write_text(
        '''def verify_jwt_token(token: str) -> bool:
    """Validate signature and expiration on an incoming JWT token."""
    return token.startswith("jwt_")
''',
        encoding="utf-8",
    )
    (root / "billing.py").write_text(
        '''def apply_discount(price: float, percent: float) -> float:
    """Apply a percentage discount (0-100) to the purchase price."""
    return round(price * (1 - percent / 100), 2)
''',
        encoding="utf-8",
    )
    (root / "db.py").write_text(
        '''def connect_postgres(dsn: str) -> str:
    """Open a pooled PostgreSQL connection."""
    return f"connected:{dsn}"
''',
        encoding="utf-8",
    )
    return root


def test_rrf_fuse_rewards_items_ranked_high_in_both_lists() -> None:
    fused = rrf_fuse(
        bm25_results=[("a", 5.0), ("b", 3.0)],
        dense_results=[("b", 0.9), ("c", 0.8)],
        k=60,
    )
    assert fused[0][0] == "b"
    assert fused[0][2] == 2  # bm25 rank
    assert fused[0][3] == 1  # dense rank


def test_index_save_load_and_mismatch_guard(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path / "repo")
    index_dir = tmp_path / "idx"
    embedder = HashingEmbedder(dimension=64)

    built = build_index(repo, embedder=embedder, persist_dir=index_dir)
    assert len(built.chunks) == 3
    built.close()

    loaded = HybridCodeIndex.load(
        index_dir, expected_model="hashing-baseline", expected_dim=64
    )
    assert len(loaded.chunks) == 3
    loaded.close()

    with pytest.raises(ValueError, match="model mismatch"):
        HybridCodeIndex.load(index_dir, expected_model="other-model")

    with pytest.raises(ValueError, match="dim mismatch"):
        HybridCodeIndex.load(index_dir, expected_dim=768)


def test_search_code_tool_returns_ranked_hits(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path / "repo")
    embedder = HashingEmbedder(dimension=128)
    index = build_index(repo, embedder=embedder)

    search_code = make_search_code_tool(index=index, embedder=embedder)
    res = search_code("percentage discount calculation price", top_k=2)
    assert res["ok"] is True
    assert len(res["results"]) == 2
    assert res["results"][0]["path"] == "billing.py"
    assert res["results"][0]["symbol"] == "apply_discount"

    bad = search_code("   ", top_k=5)
    assert bad["ok"] is False


def test_rerank_with_llm_reorders_and_falls_back_on_error(tmp_path: Path) -> None:
    repo = _create_mini_repo(tmp_path / "repo")
    embedder = HashingEmbedder(dimension=128)
    index = build_index(repo, embedder=embedder)
    hits, _ = search_hybrid(index, embedder, "discount jwt postgres", top_k=3)
    assert len(hits) == 3

    reversed_ids = [h.chunk.chunk_id for h in reversed(hits)]
    reranked = rerank_with_llm(
        query="discount jwt postgres",
        candidates=hits,
        llm_client=_FakeRerankLLM(f'{{"ranked_ids": {reversed_ids!r}}}'.replace("'", '"')),
        model="gemini-3.5-flash-lite",
    )
    assert [h.chunk.chunk_id for h in reranked] == reversed_ids
    assert all(h.reranked for h in reranked)

    fallback = rerank_with_llm(
        query="discount jwt postgres",
        candidates=hits,
        llm_client=_FakeRerankLLM("", should_fail=True),
        model="gemini-3.5-flash-lite",
    )
    assert [h.chunk.chunk_id for h in fallback] == [h.chunk.chunk_id for h in hits]
    assert all(not h.reranked for h in fallback)


def test_retrieval_eval_runs_on_20_labeled_issues() -> None:
    dataset_path = REPO_ROOT / "patchpilot" / "evals" / "retrieval_dataset.example.jsonl"
    examples = load_dataset(dataset_path)
    assert len(examples) == 20

    report = evaluate_dataset(
        examples,
        embedder=HashingEmbedder(dimension=256),
        mode="hybrid",
        top_k=5,
        base_dir=REPO_ROOT,
    )
    fm = report["file_metrics"]
    sm = report["symbol_metrics"]
    assert fm["count"] == 20
    assert fm["hit@5"] >= 0.8
    assert sm["hit@5"] >= 0.6
