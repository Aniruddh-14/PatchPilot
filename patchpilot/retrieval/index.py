"""Hybrid code index combining BM25 lexical search and dense vector search.

Design choice: Persist embedding `model` and `dim` alongside every index and
raise immediately on mismatch so incompatible vector spaces can never mix.
Uses local Qdrant (`QdrantClient(path=...)`) and `rank_bm25` when installed;
provides small logged stdlib/numpy fallbacks so tests and local evals work
before optional RAG packages are installed.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from patchpilot.retrieval.chunker import CodeChunk, chunk_repository

logger = logging.getLogger("patchpilot.retrieval.index")

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
META_FILENAME = "index_meta.json"
CHUNKS_FILENAME = "chunks.jsonl"
VECTORS_FILENAME = "vectors.npy"
QDRANT_COLLECTION = "patchpilot_code"


def tokenize_code(text: str) -> list[str]:
    """Split code and identifiers into lowercase BM25 tokens (incl. snake/camel parts)."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        # Split snake_case and simple camelCase parts so natural queries match symbols.
        parts = re.sub(r"([a-z])([A-Z])", r"\1_\2", raw).lower().split("_")
        if len(parts) > 1:
            tokens.extend(p for p in parts if p)
    return tokens


def l2_normalize(vector: list[float] | np.ndarray) -> np.ndarray:
    """L2-normalize a vector (required for `gemini-embedding-001` dims < 3072)."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


class Embedder(Protocol):
    """Protocol implemented by API and deterministic test embedders."""

    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class GeminiEmbedder:
    """Text embedding client using `gemini-embedding-001` via `google-genai`."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-embedding-001",
        dimension: int = 768,
        batch_size: int = 32,
        max_retries: int = 5,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder.")
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_retries = max_retries

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        import time

        from google.genai import types

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = self._client.models.embed_content(
                        model=self.model_name,
                        contents=batch,
                        config=types.EmbedContentConfig(
                            task_type=task_type,
                            output_dimensionality=self.dimension,
                        ),
                    )
                    break
                except Exception as exc:
                    msg = str(exc)
                    is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
                    if not is_rate_limit or attempt >= self.max_retries:
                        raise
                    match = re.search(r"retry in\s+([0-9.]+)s", msg, flags=re.IGNORECASE)
                    wait_s = min(90.0, (float(match.group(1)) + 2.0) if match else 62.0)
                    logger.warning(
                        "Gemini embedding rate limit hit (attempt %d/%d); sleeping %.1fs.",
                        attempt,
                        self.max_retries,
                        wait_s,
                    )
                    time.sleep(wait_s)
            for emb in response.embeddings:
                vec = l2_normalize(emb.values)
                vectors.append(vec.tolist())
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> list[float]:
        return self._embed_batch([query], task_type="CODE_RETRIEVAL_QUERY")[0]


class _SimpleBM25:
    """Minimal Okapi BM25 fallback used only when `rank_bm25` is not installed."""

    def __init__(self, tokenized_corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self._corpus = tokenized_corpus
        self._k1 = k1
        self._b = b
        self._n = len(tokenized_corpus)
        self._doc_lens = [len(doc) for doc in tokenized_corpus]
        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 1.0
        self._tfs = [Counter(doc) for doc in tokenized_corpus]
        df: Counter[str] = Counter()
        for tf in self._tfs:
            for term in tf:
                df[term] += 1
        self._idf = {
            term: math.log((self._n - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self._n
        for idx, tf in enumerate(self._tfs):
            dl = self._doc_lens[idx]
            denom_base = self._k1 * (1.0 - self._b + self._b * (dl / self._avgdl))
            total = 0.0
            for term in query_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * ((freq * (self._k1 + 1.0)) / (freq + denom_base))
            scores[idx] = total
        return scores


def _build_bm25(tokenized_corpus: list[list[str]]) -> tuple[Any, str]:
    try:
        from rank_bm25 import BM25Okapi

        return BM25Okapi(tokenized_corpus), "rank_bm25"
    except ImportError:
        logger.warning("rank_bm25 not installed; using stdlib Okapi BM25 fallback.")
        return _SimpleBM25(tokenized_corpus), "simple_bm25"


@dataclass
class IndexMetadata:
    """Stored alongside persisted indexes to prevent embedding-space mismatches."""

    repo_root: str
    embedding_model: str
    embedding_dim: int
    chunk_count: int
    vector_backend: str
    bm25_backend: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_root": self.repo_root,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "chunk_count": self.chunk_count,
            "vector_backend": self.vector_backend,
            "bm25_backend": self.bm25_backend,
        }


def _try_open_qdrant(qdrant_dir: Path) -> Any | None:
    try:
        from qdrant_client import QdrantClient

        return QdrantClient(path=str(qdrant_dir))
    except ImportError:
        logger.warning("qdrant-client not installed; using local numpy cosine vector store.")
        return None


class HybridCodeIndex:
    """In-memory + on-disk hybrid index (BM25 + Qdrant/numpy cosine vectors)."""

    def __init__(
        self,
        chunks: list[CodeChunk],
        vectors: np.ndarray,
        metadata: IndexMetadata,
        index_dir: Path | None = None,
        qdrant_client: Any | None = None,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk count ({len(chunks)}) != vector count ({len(vectors)}).")
        self.chunks = chunks
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.metadata = metadata
        self.index_dir = index_dir
        self._qdrant = qdrant_client
        tokenized = [tokenize_code(c.to_embedding_text()) for c in chunks]
        self._bm25, bm25_backend = _build_bm25(tokenized)
        self.metadata.bm25_backend = bm25_backend

    def search_bm25(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return top `(chunk_id, score)` pairs ranked by BM25."""
        if not self.chunks:
            return []
        q_tokens = tokenize_code(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            (self.chunks[idx].chunk_id, float(score))
            for idx, score in ranked[:top_k]
            if score > 0.0
        ]

    def search_dense(self, query_vector: list[float], top_k: int = 20) -> list[tuple[str, float]]:
        """Return top `(chunk_id, cosine_similarity)` pairs from Qdrant or numpy."""
        if not self.chunks:
            return []
        if len(query_vector) != self.metadata.embedding_dim:
            raise ValueError(
                f"Query vector dim ({len(query_vector)}) does not match index dim "
                f"({self.metadata.embedding_dim}) for model {self.metadata.embedding_model!r}."
            )
        q = l2_normalize(query_vector)

        if self._qdrant is not None:
            hits = self._qdrant.query_points(
                collection_name=QDRANT_COLLECTION,
                query=q.tolist(),
                limit=top_k,
            ).points
            return [(str(h.payload["chunk_id"]), float(h.score)) for h in hits]

        sims = self.vectors @ q
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.chunks[int(i)].chunk_id, float(sims[int(i)])) for i in top_idx]

    def close(self) -> None:
        """Close the underlying local Qdrant client to release its file lock."""
        if self._qdrant is not None:
            try:
                self._qdrant.close()
            except Exception as exc:
                logger.warning("Error closing Qdrant client: %s", exc)
            self._qdrant = None

    def save(self, index_dir: Path) -> None:
        """Persist chunks, metadata, and vectors to `index_dir`."""
        index_dir.mkdir(parents=True, exist_ok=True)
        (index_dir / META_FILENAME).write_text(
            json.dumps(self.metadata.to_dict(), indent=2), encoding="utf-8"
        )
        lines = [json.dumps(c.to_dict()) for c in self.chunks]
        (index_dir / CHUNKS_FILENAME).write_text("\n".join(lines), encoding="utf-8")
        np.save(index_dir / VECTORS_FILENAME, self.vectors)

        if self._qdrant is not None:
            from qdrant_client.models import Distance, PointStruct, VectorParams

            if self._qdrant.collection_exists(QDRANT_COLLECTION):
                self._qdrant.delete_collection(QDRANT_COLLECTION)
            self._qdrant.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=self.metadata.embedding_dim,
                    distance=Distance.COSINE,
                ),
            )
            points = [
                PointStruct(
                    id=i,
                    vector=self.vectors[i].tolist(),
                    payload={"chunk_id": self.chunks[i].chunk_id, "path": self.chunks[i].path},
                )
                for i in range(len(self.chunks))
            ]
            if points:
                self._qdrant.upsert(collection_name=QDRANT_COLLECTION, points=points)
        self.index_dir = index_dir

    @classmethod
    def load(
        cls,
        index_dir: Path,
        *,
        expected_model: str | None = None,
        expected_dim: int | None = None,
    ) -> HybridCodeIndex:
        """Load a persisted index and enforce embedding model/dimension compatibility."""
        meta_path = index_dir / META_FILENAME
        if not meta_path.exists():
            raise FileNotFoundError(f"Index metadata not found at {meta_path}")
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata = IndexMetadata(**raw_meta)

        if expected_model and metadata.embedding_model != expected_model:
            raise ValueError(
                f"Embedding model mismatch: index has {metadata.embedding_model!r}, "
                f"expected {expected_model!r}. Rebuild the index."
            )
        if expected_dim and metadata.embedding_dim != expected_dim:
            raise ValueError(
                f"Embedding dim mismatch: index has {metadata.embedding_dim}, "
                f"expected {expected_dim}. Rebuild the index."
            )

        chunk_lines = (index_dir / CHUNKS_FILENAME).read_text(encoding="utf-8").splitlines()
        chunks = [CodeChunk(**json.loads(line)) for line in chunk_lines if line.strip()]
        vectors = np.load(index_dir / VECTORS_FILENAME)

        qdrant_client = None
        if metadata.vector_backend == "qdrant":
            qdrant_client = _try_open_qdrant(index_dir / "qdrant")
        return cls(
            chunks=chunks,
            vectors=vectors,
            metadata=metadata,
            index_dir=index_dir,
            qdrant_client=qdrant_client,
        )


def build_index(
    repo_root: Path,
    embedder: Embedder,
    persist_dir: Path | None = None,
    chunks: list[CodeChunk] | None = None,
) -> HybridCodeIndex:
    """Chunk a repository, embed chunks, and optionally persist the hybrid index."""
    extracted = chunks if chunks is not None else chunk_repository(repo_root)
    texts = [c.to_embedding_text() for c in extracted]
    raw_vectors = embedder.embed_documents(texts) if texts else []
    if raw_vectors:
        normed = np.vstack([l2_normalize(v) for v in raw_vectors]).astype(np.float32)
    else:
        normed = np.zeros((0, embedder.dimension), dtype=np.float32)

    qdrant_client = None
    vector_backend = "numpy"
    if persist_dir is not None:
        qdrant_client = _try_open_qdrant(persist_dir / "qdrant")
        if qdrant_client is not None:
            vector_backend = "qdrant"

    metadata = IndexMetadata(
        repo_root=str(repo_root.resolve()),
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dimension,
        chunk_count=len(extracted),
        vector_backend=vector_backend,
        bm25_backend="pending",
    )
    index = HybridCodeIndex(
        chunks=extracted,
        vectors=normed,
        metadata=metadata,
        index_dir=persist_dir,
        qdrant_client=qdrant_client,
    )
    if persist_dir is not None:
        index.save(persist_dir)
    return index

