"""Production multi-source Enterprise Search RAG pipeline with configurable ablation modes."""

from __future__ import annotations

import time

from enterprise_search.embeddings import Embedder
from enterprise_search.generator import AnswerGenerator, verify_citations
from enterprise_search.index import HybridIndex
from enterprise_search.models import (
    ALL_SOURCES,
    RetrievalMode,
    RetrievedChunk,
    SearchResponse,
    SearchTimings,
    SourceType,
)
from enterprise_search.reranker import Reranker


class EnterpriseSearchPipeline:
    """Multi-source Hybrid Enterprise Search:
    1. Source-aware metadata chunking (Slack, Email, Jira, Confluence, Drive)
    2. Hybrid Dense (Titan Embed V2) + Sparse (Okapi BM25) fused via RRF (k=60)
    3. Cross-encoder reranking (top-20 -> top-5)
    4. Citation-enforced Bedrock Claude Haiku 4.5 + deterministic citation verifier
    """

    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        reranker: Reranker,
        generator: AnswerGenerator,
        rerank_depth: int = 20,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.generator = generator
        self.rerank_depth = rerank_depth

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        sources: list[SourceType] | None = None,
        query_vector: list[float] | None = None,
    ) -> tuple[list[RetrievedChunk], float, float, float]:
        """Run retrieval (+ optional reranking) and return (results, embed_ms, retrieve_ms, rerank_ms)."""
        embed_ms = 0.0
        rerank_ms = 0.0

        needs_dense = mode in {"baseline_vector", "vector_only", "hybrid_rrf", "hybrid_rerank"}
        qvec: list[float] | None = query_vector
        if needs_dense and qvec is None:
            t_e0 = time.perf_counter()
            qvec = self.embedder.embed_text(query)
            embed_ms = (time.perf_counter() - t_e0) * 1000.0

        t_r0 = time.perf_counter()
        if mode == "bm25_only":
            hits = self.index.search_bm25(query, top_k=top_k, sources=sources, dedup_docs=True)
            retrieve_ms = (time.perf_counter() - t_r0) * 1000.0
            return hits, embed_ms, retrieve_ms, 0.0

        if mode in {"vector_only", "baseline_vector"}:
            assert qvec is not None
            hits = self.index.search_vector(qvec, top_k=top_k, sources=sources, dedup_docs=True)
            retrieve_ms = (time.perf_counter() - t_r0) * 1000.0
            return hits, embed_ms, retrieve_ms, 0.0

        if mode == "hybrid_rrf":
            assert qvec is not None
            hits = self.index.search_hybrid(query, qvec, top_k=top_k, sources=sources, dedup_docs=True)
            retrieve_ms = (time.perf_counter() - t_r0) * 1000.0
            return hits, embed_ms, retrieve_ms, 0.0

        # Production mode: hybrid_rerank (top-20 RRF chunks, up to 4 per doc -> cross-encoder -> top-k with max 3 per doc)
        assert qvec is not None
        candidates = self.index.search_hybrid(
            query,
            qvec,
            top_k=max(self.rerank_depth, top_k),
            sources=sources,
            dedup_docs=False,
            max_per_doc=4,
        )
        retrieve_ms = (time.perf_counter() - t_r0) * 1000.0

        t_rr0 = time.perf_counter()
        reranked_all = self.reranker.rerank(query, candidates, top_k=len(candidates))
        # Allow up to 3 chunks per document so long threads/tickets keep all answer parts
        # while multi-document queries still retain cross-source slots in top-k
        reranked: list[RetrievedChunk] = []
        per_doc: dict[str, int] = {}
        for item in reranked_all:
            if per_doc.get(item.doc_id, 0) >= 3:
                continue
            per_doc[item.doc_id] = per_doc.get(item.doc_id, 0) + 1
            reranked.append(item.model_copy(update={"rank": len(reranked) + 1}))
            if len(reranked) >= top_k:
                break
        rerank_ms = (time.perf_counter() - t_rr0) * 1000.0
        return reranked, embed_ms, retrieve_ms, rerank_ms

    def search(
        self,
        query: str,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        sources: list[SourceType] | None = None,
        generate_answer: bool = True,
        query_vector: list[float] | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        hits, embed_ms, retrieve_ms, rerank_ms = self.retrieve(
            query=query,
            mode=mode,
            top_k=top_k,
            sources=sources,
            query_vector=query_vector,
        )

        enforce_citations = mode != "baseline_vector"
        gen_ms = 0.0
        answer = ""
        if generate_answer:
            t_g0 = time.perf_counter()
            answer = self.generator.generate(query, hits, enforce_citations=enforce_citations)
            gen_ms = (time.perf_counter() - t_g0) * 1000.0

        t_v0 = time.perf_counter()
        citation_check = verify_citations(answer, hits)
        verify_ms = (time.perf_counter() - t_v0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return SearchResponse(
            query=query,
            mode=mode,
            chunking_strategy=self.index.strategy,
            sources_filter=list(sources) if sources else list(ALL_SOURCES),
            answer=answer,
            citations=citation_check,
            results=hits,
            timings=SearchTimings(
                embed_ms=round(embed_ms, 2),
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                generate_ms=round(gen_ms, 2),
                verify_ms=round(verify_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            model_id=self.generator.model_id,
            embedding_model_id=self.embedder.model_id,
            reranker_model=self.reranker.model_name if mode == "hybrid_rerank" else "none",
        )
