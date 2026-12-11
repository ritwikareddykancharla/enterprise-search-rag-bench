"""Pydantic v2 domain models for Enterprise Search with RAG."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["slack", "email", "jira", "confluence", "drive"]
ALL_SOURCES: tuple[SourceType, ...] = ("slack", "email", "jira", "confluence", "drive")

ChunkingStrategy = Literal["fixed-512", "recursive-1024", "source-aware-metadata"]
RetrievalMode = Literal[
    "baseline_vector",
    "bm25_only",
    "vector_only",
    "hybrid_rrf",
    "hybrid_rerank",
]


class EnterpriseDocument(BaseModel):
    """A normalized enterprise document from EnterpriseRAG-Bench."""

    doc_id: str
    source: SourceType
    raw_source: str = ""
    title: str
    content: str
    metadata: dict[str, str] = Field(default_factory=dict)
    is_ground_truth: bool = False


class DocumentChunk(BaseModel):
    """A single indexed chunk produced by a chunking strategy."""

    chunk_id: str
    doc_id: str
    source: SourceType
    title: str
    chunk_index: int
    total_chunks: int
    strategy: ChunkingStrategy
    text: str
    display_text: str
    metadata: dict[str, str] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A ranked chunk returned by retrieval or reranking."""

    chunk_id: str
    doc_id: str
    source: SourceType
    title: str
    text: str
    snippet: str
    metadata: dict[str, str] = Field(default_factory=dict)
    rank: int
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class CitationCheck(BaseModel):
    """Deterministic citation verification metrics for a generated answer."""

    cited_doc_ids: list[str] = Field(default_factory=list)
    valid_cited_doc_ids: list[str] = Field(default_factory=list)
    invalid_cited_doc_ids: list[str] = Field(default_factory=list)
    total_sentences: int = 0
    cited_sentences: int = 0
    supported_citations: int = 0
    citation_precision: float = 0.0
    sentence_citation_coverage: float = 0.0
    grounding_score: float = 0.0
    all_citations_valid: bool = False


class SearchTimings(BaseModel):
    """Per-stage latency measurements in milliseconds."""

    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    generate_ms: float = 0.0
    verify_ms: float = 0.0
    total_ms: float = 0.0


class SearchRequest(BaseModel):
    """API request payload for `/api/search`."""

    query: str = Field(..., min_length=2, max_length=600)
    sources: list[SourceType] | None = None
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    generate_answer: bool = True


class SearchResponse(BaseModel):
    """Full response returned by `/api/search` and the search pipeline."""

    query: str
    mode: RetrievalMode
    chunking_strategy: ChunkingStrategy
    sources_filter: list[SourceType]
    answer: str
    citations: CitationCheck
    results: list[RetrievedChunk]
    timings: SearchTimings
    model_id: str = ""
    embedding_model_id: str = ""
    reranker_model: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)
