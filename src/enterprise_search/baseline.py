"""Naive RAG baseline: fixed-512 chunking + dense vector search only + unverified generation."""

from __future__ import annotations

import time

from enterprise_search.embeddings import Embedder
from enterprise_search.generator import AnswerGenerator, verify_citations
from enterprise_search.index import HybridIndex
from enterprise_search.models import ALL_SOURCES, SearchResponse, SearchTimings, SourceType


class NaiveBaselineSearch:
    """Baseline enterprise search: fixed-512 body slices, Titan V2 dense only, no reranker, unverified generation."""

    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        generator: AnswerGenerator,
    ) -> None:
        self.index = index
        self.embedder = embedder
        self.generator = generator

    def search(
        self,
        query: str,
        top_k: int = 5,
        sources: list[SourceType] | None = None,
        generate_answer: bool = True,
        query_vector: list[float] | None = None,
    ) -> SearchResponse:
        t0 = time.perf_counter()

        t_e0 = time.perf_counter()
        qvec = query_vector if query_vector is not None else self.embedder.embed_text(query)
        embed_ms = (time.perf_counter() - t_e0) * 1000.0

        t_r0 = time.perf_counter()
        # Naive baseline retrieves raw top-k fixed-512 chunks without document deduplication
        hits = self.index.search_vector(qvec, top_k=top_k, sources=sources, dedup_docs=False)
        retrieve_ms = (time.perf_counter() - t_r0) * 1000.0

        gen_ms = 0.0
        verify_ms = 0.0
        answer = ""
        if generate_answer:
            t_g0 = time.perf_counter()
            answer = self.generator.generate(query, hits, enforce_citations=False)
            gen_ms = (time.perf_counter() - t_g0) * 1000.0

        t_v0 = time.perf_counter()
        citation_check = verify_citations(answer, hits)
        verify_ms = (time.perf_counter() - t_v0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResponse(
            query=query,
            mode="baseline_vector",
            chunking_strategy=self.index.strategy,
            sources_filter=list(sources) if sources else list(ALL_SOURCES),
            answer=answer,
            citations=citation_check,
            results=hits,
            timings=SearchTimings(
                embed_ms=round(embed_ms, 2),
                retrieve_ms=round(retrieve_ms, 2),
                rerank_ms=0.0,
                generate_ms=round(gen_ms, 2),
                verify_ms=round(verify_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            model_id=self.generator.model_id,
            embedding_model_id=self.embedder.model_id,
            reranker_model="none",
        )
