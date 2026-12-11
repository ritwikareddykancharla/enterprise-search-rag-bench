"""Hybrid Vector + Okapi BM25 Index with Reciprocal Rank Fusion (k=60) and source filtering.

Modeled cleanly after Qdrant's named dense + sparse hybrid architecture, supporting
in-process fast search (numpy or pure-Python fallback for slim AWS Lambda bundles)
plus optional Qdrant collection schema export.
"""

from __future__ import annotations

import json
import math
import operator
import re
from collections import Counter
from pathlib import Path
from typing import Any

from enterprise_search.models import ChunkingStrategy, DocumentChunk, RetrievedChunk, SourceType

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - slim Lambda fallback
    np = None  # type: ignore


TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "their", "there", "they", "we", "our",
    "you", "your", "not", "but", "can", "into", "about", "what", "which", "who",
}


def tokenize(text: str) -> list[str]:
    """Enterprise-aware tokenizer preserving ticket keys (RED-104), metrics, and flags."""
    raw_tokens = TOKEN_RE.findall((text or "").lower())
    out: list[str] = []
    for tok in raw_tokens:
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        out.append(tok)
        # Also emit sub-parts for dotted/hyphenated identifiers like stream.timebox_finalized
        if any(sep in tok for sep in (".", "_", "-")):
            for sub in re.split(r"[._-]+", tok):
                if len(sub) >= 2 and sub not in STOPWORDS:
                    out.append(sub)
    return out


class BM25Index:
    """Okapi BM25 lexical index (k1=1.5, b=0.75) with source filtering."""

    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self.doc_freqs: Counter[str] = Counter()
        self.term_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.inverted: dict[str, list[tuple[int, int]]] = {}

        for idx, ch in enumerate(chunks):
            toks = tokenize(ch.text)
            tf = Counter(toks)
            self.term_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term, count in tf.items():
                self.doc_freqs[term] += 1
                self.inverted.setdefault(term, []).append((idx, count))

        self.avg_dl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freqs.items()
        }

    def search(
        self,
        query: str,
        top_k: int = 20,
        sources: set[SourceType] | None = None,
    ) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or self.n_docs == 0:
            return []

        scores: dict[int, float] = {}
        for term in set(q_tokens):
            postings = self.inverted.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for idx, tf in postings:
                if sources and self.chunks[idx].source not in sources:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[idx] = scores.get(idx, 0.0) + idf * ((tf * (self.k1 + 1.0)) / denom)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return ranked[:top_k]


class DenseVectorIndex:
    """L2-normalized cosine similarity index with numpy acceleration or pure-Python fallback."""

    def __init__(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"Chunk/vector length mismatch: {len(chunks)} != {len(vectors)}")
        self.chunks = chunks
        self.dimensions = len(vectors[0]) if vectors else 0
        self._vectors_list: list[list[float]] = []
        for vec in vectors:
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            self._vectors_list.append([v / norm for v in vec])
        self._matrix = (
            np.asarray(self._vectors_list, dtype=np.float32) if (np is not None and self._vectors_list) else None
        )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        sources: set[SourceType] | None = None,
    ) -> list[tuple[int, float]]:
        if not self.chunks or not query_vector:
            return []
        q_norm = math.sqrt(sum(v * v for v in query_vector)) or 1.0
        q_unit = [v / q_norm for v in query_vector]

        if self._matrix is not None and np is not None:
            q_arr = np.asarray(q_unit, dtype=np.float32)
            sims = self._matrix @ q_arr
            if sources:
                mask = np.asarray([ch.source in sources for ch in self.chunks], dtype=bool)
                sims = np.where(mask, sims, -1e9)
            k = min(top_k, len(self.chunks))
            if k <= 0:
                return []
            top_idx = np.argpartition(-sims, k - 1)[:k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
            return [(int(i), float(sims[i])) for i in top_idx if sims[i] > -1e8]

        # Pure-Python fallback (used in lightweight Lambda zip without numpy)
        scored: list[tuple[int, float]] = []
        for idx, vec in enumerate(self._vectors_list):
            if sources and self.chunks[idx].source not in sources:
                continue
            sim = float(sum(map(operator.mul, vec, q_unit)))
            scored.append((idx, sim))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored[:top_k]


def reciprocal_rank_fusion(
    dense_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    k: int = 60,
    dense_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[tuple[int, float, float | None, float | None]]:
    """Fuse dense and sparse rankings via Reciprocal Rank Fusion: sum(w / (k + rank))."""
    rrf: dict[int, float] = {}
    dense_map: dict[int, float] = {}
    bm25_map: dict[int, float] = {}

    for rank, (idx, score) in enumerate(dense_hits, start=1):
        dense_map[idx] = score
        rrf[idx] = rrf.get(idx, 0.0) + dense_weight / (k + rank)

    for rank, (idx, score) in enumerate(bm25_hits, start=1):
        bm25_map[idx] = score
        rrf[idx] = rrf.get(idx, 0.0) + bm25_weight / (k + rank)

    fused = [
        (idx, score, dense_map.get(idx), bm25_map.get(idx))
        for idx, score in rrf.items()
    ]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


class HybridIndex:
    """Unified Dense (Titan V2) + Sparse (Okapi BM25) + RRF (k=60) enterprise index."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
        strategy: ChunkingStrategy = "source-aware-metadata",
        embedding_model_id: str = "amazon.titan-embed-text-v2:0",
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.strategy = strategy
        self.embedding_model_id = embedding_model_id
        self.rrf_k = rrf_k
        self.dense = DenseVectorIndex(chunks, vectors)
        self.bm25 = BM25Index(chunks)

    def _to_retrieved(
        self,
        idx: int,
        rank: int,
        score: float,
        dense_score: float | None = None,
        bm25_score: float | None = None,
        rrf_score: float | None = None,
    ) -> RetrievedChunk:
        ch = self.chunks[idx]
        snippet = ch.display_text[:340].strip()
        if len(ch.display_text) > 340:
            snippet += "..."
        return RetrievedChunk(
            chunk_id=ch.chunk_id,
            doc_id=ch.doc_id,
            source=ch.source,
            title=ch.title,
            text=ch.text,
            snippet=snippet,
            metadata=dict(ch.metadata),
            rank=rank,
            score=round(score, 6),
            dense_score=round(dense_score, 5) if dense_score is not None else None,
            bm25_score=round(bm25_score, 5) if bm25_score is not None else None,
            rrf_score=round(rrf_score, 6) if rrf_score is not None else None,
        )

    def _dedup_by_doc(
        self,
        candidates: list[tuple[int, float, float | None, float | None, float | None]],
        top_k: int,
        dedup_docs: bool = True,
        max_per_doc: int | None = None,
    ) -> list[RetrievedChunk]:
        out: list[RetrievedChunk] = []
        per_doc_counts: dict[str, int] = {}
        limit = max_per_doc if max_per_doc is not None else (1 if dedup_docs else 999)
        for idx, score, d_s, b_s, r_s in candidates:
            did = self.chunks[idx].doc_id
            if per_doc_counts.get(did, 0) >= limit:
                continue
            per_doc_counts[did] = per_doc_counts.get(did, 0) + 1
            out.append(
                self._to_retrieved(
                    idx=idx,
                    rank=len(out) + 1,
                    score=score,
                    dense_score=d_s,
                    bm25_score=b_s,
                    rrf_score=r_s,
                )
            )
            if len(out) >= top_k:
                break
        return out

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        sources: list[SourceType] | None = None,
        dedup_docs: bool = True,
        max_per_doc: int | None = None,
    ) -> list[RetrievedChunk]:
        src_set = set(sources) if sources else None
        raw = self.bm25.search(query, top_k=top_k * 5, sources=src_set)
        cands = [(idx, score, None, score, None) for idx, score in raw]
        return self._dedup_by_doc(cands, top_k=top_k, dedup_docs=dedup_docs, max_per_doc=max_per_doc)

    def search_vector(
        self,
        query_vector: list[float],
        top_k: int = 5,
        sources: list[SourceType] | None = None,
        dedup_docs: bool = True,
        max_per_doc: int | None = None,
    ) -> list[RetrievedChunk]:
        src_set = set(sources) if sources else None
        raw = self.dense.search(query_vector, top_k=top_k * 5, sources=src_set)
        cands = [(idx, score, score, None, None) for idx, score in raw]
        return self._dedup_by_doc(cands, top_k=top_k, dedup_docs=dedup_docs, max_per_doc=max_per_doc)

    def search_hybrid(
        self,
        query: str,
        query_vector: list[float],
        top_k: int = 20,
        sources: list[SourceType] | None = None,
        dedup_docs: bool = True,
        candidate_depth: int = 60,
        max_per_doc: int | None = None,
    ) -> list[RetrievedChunk]:
        src_set = set(sources) if sources else None
        dense_hits = self.dense.search(query_vector, top_k=candidate_depth, sources=src_set)
        bm25_hits = self.bm25.search(query, top_k=candidate_depth, sources=src_set)
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, k=self.rrf_k)
        cands = [(idx, rrf_s, d_s, b_s, rrf_s) for idx, rrf_s, d_s, b_s in fused]
        return self._dedup_by_doc(cands, top_k=top_k, dedup_docs=dedup_docs, max_per_doc=max_per_doc)

    def save_bundle(self, path: str | Path) -> None:
        """Persist chunks + quantized vectors as a self-contained JSON bundle for Lambda."""
        out = {
            "strategy": self.strategy,
            "embedding_model_id": self.embedding_model_id,
            "dimensions": self.dense.dimensions,
            "rrf_k": self.rrf_k,
            "chunk_count": len(self.chunks),
            "chunks": [ch.model_dump() for ch in self.chunks],
            "vectors": [[round(v, 4) for v in vec] for vec in self.dense._vectors_list],
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load_bundle(cls, path: str | Path) -> HybridIndex:
        """Load a pre-embedded JSON index bundle."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        chunks = [DocumentChunk.model_validate(c) for c in data["chunks"]]
        vectors = data["vectors"]
        return cls(
            chunks=chunks,
            vectors=vectors,
            strategy=data.get("strategy", "source-aware-metadata"),
            embedding_model_id=data.get("embedding_model_id", "amazon.titan-embed-text-v2:0"),
            rrf_k=int(data.get("rrf_k", 60)),
        )

    def qdrant_collection_schema(self, collection_name: str = "enterprise_rag_bench") -> dict[str, Any]:
        """Return Qdrant dense + sparse named-vector collection configuration."""
        return {
            "collection_name": collection_name,
            "vectors": {
                "dense_titan_v2": {
                    "size": self.dense.dimensions,
                    "distance": "Cosine",
                }
            },
            "sparse_vectors": {
                "sparse_bm25": {
                    "modifier": "idf",
                }
            },
            "payload_indexes": [
                {"field_name": "source", "field_schema": "keyword"},
                {"field_name": "doc_id", "field_schema": "keyword"},
            ],
        }
