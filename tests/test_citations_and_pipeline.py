"""Unit tests for citation verification, NaiveBaselineSearch, and EnterpriseSearchPipeline."""

from __future__ import annotations

from enterprise_search.baseline import NaiveBaselineSearch
from enterprise_search.embeddings import DeterministicHashEmbedder
from enterprise_search.generator import ExtractiveTestGenerator, verify_citations
from enterprise_search.index import HybridIndex
from enterprise_search.ingestion import chunk_corpus
from enterprise_search.models import EnterpriseDocument, RetrievedChunk
from enterprise_search.pipeline import EnterpriseSearchPipeline
from enterprise_search.reranker import LexicalCrossRescorer


def _make_chunk(doc_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{doc_id}::c00",
        doc_id=doc_id,
        source="email",
        title="MedThink EU Failover",
        text=text,
        snippet=text[:140],
        rank=1,
        score=0.9,
    )


def test_verify_citations_valid_grounded_answer() -> None:
    chunks = [
        _make_chunk(
            "dsid_abc123",
            "MedThink set a target RPO of 15 minutes and an RTO of 30 minutes for EU failover.",
        )
    ]
    ans = "MedThink specifies an RPO of 15 minutes and an RTO of 30 minutes for EU failover [dsid_abc123]."
    chk = verify_citations(ans, chunks)
    assert chk.all_citations_valid is True
    assert chk.valid_cited_doc_ids == ["dsid_abc123"]
    assert chk.invalid_cited_doc_ids == []
    assert chk.citation_precision == 1.0
    assert chk.grounding_score == 1.0


def test_verify_citations_flags_fabricated_doc_id() -> None:
    chunks = [_make_chunk("dsid_real001", "Dedicated MI300 pool has 8 reserved instances.")]
    ans = "The MI300 pool has 8 reserved instances [dsid_fake999]."
    chk = verify_citations(ans, chunks)
    assert chk.all_citations_valid is False
    assert chk.invalid_cited_doc_ids == ["dsid_fake999"]
    assert chk.citation_precision == 0.0
    assert chk.grounding_score == 0.0


def test_verify_citations_unverified_baseline_without_tags_scores_zero() -> None:
    chunks = [_make_chunk("dsid_real001", "Dedicated MI300 pool has 8 reserved instances.")]
    ans = "The MI300 pool has 8 reserved instances in Canada East."
    chk = verify_citations(ans, chunks)
    assert chk.all_citations_valid is False
    assert chk.cited_doc_ids == []
    assert chk.grounding_score == 0.0


def test_verify_citations_grounded_refusal_passes() -> None:
    chunks = [_make_chunk("dsid_real001", "Lunch menu on Friday is tacos.")]
    ans = "Insufficient evidence in retrieved enterprise sources. No failover SLA is present."
    chk = verify_citations(ans, chunks)
    assert chk.all_citations_valid is True
    assert chk.grounding_score == 1.0


def test_end_to_end_baseline_vs_pipeline_offline() -> None:
    docs = [
        EnterpriseDocument(
            doc_id="dsid_e99",
            source="email",
            title="Failover SLA",
            content="From: ops@redwood.com\nSubject: Failover SLA\n\nTarget RPO is 15 minutes and emergency US traffic is capped at 4 hours.",
            metadata={"from": "ops@redwood.com", "subject": "Failover SLA"},
        ),
        EnterpriseDocument(
            doc_id="dsid_s99",
            source="slack",
            title="random",
            content="alice: Bringing donuts to the SF office on Tuesday morning!",
            metadata={"channel": "#random", "participants": "alice"},
        ),
    ]
    embedder = DeterministicHashEmbedder(dimensions=64)
    gen = ExtractiveTestGenerator()

    base_chunks = chunk_corpus(docs, strategy="fixed-512")
    base_idx = HybridIndex(base_chunks, embedder.embed_batch([c.text for c in base_chunks]), strategy="fixed-512")
    baseline = NaiveBaselineSearch(base_idx, embedder, gen)

    prod_chunks = chunk_corpus(docs, strategy="source-aware-metadata")
    prod_idx = HybridIndex(prod_chunks, embedder.embed_batch([c.text for c in prod_chunks]), strategy="source-aware-metadata")
    pipeline = EnterpriseSearchPipeline(prod_idx, embedder, LexicalCrossRescorer(), gen)

    base_res = baseline.search("What is the failover RPO and US cap?", top_k=2)
    prod_res = pipeline.search("What is the failover RPO and US cap?", mode="hybrid_rerank", top_k=2)

    assert base_res.mode == "baseline_vector"
    assert base_res.citations.grounding_score == 0.0
    assert prod_res.mode == "hybrid_rerank"
    assert prod_res.results[0].doc_id == "dsid_e99"
    assert prod_res.citations.all_citations_valid is True
    assert prod_res.citations.grounding_score > 0.5


def test_pipeline_supports_all_five_ablation_modes() -> None:
    docs = [
        EnterpriseDocument(
            doc_id="dsid_m1",
            source="jira",
            title="MTU mismatch causing upload 502s",
            content="Orpheus cutover caused hairpin SNAT MTU mismatch 1420 vs 1500 and multipart upload 502 errors.",
            metadata={"ticket_key": "RED-310", "status": "Resolved"},
        ),
        EnterpriseDocument(
            doc_id="dsid_m2",
            source="confluence",
            title="Onboarding Playbook",
            content="Enterprise onboarding takes 90 days with pre-sales handoff and security gating.",
            metadata={"sections": "Overview"},
        ),
    ]
    embedder = DeterministicHashEmbedder(dimensions=64)
    chunks = chunk_corpus(docs, strategy="source-aware-metadata")
    idx = HybridIndex(chunks, embedder.embed_batch([c.text for c in chunks]), strategy="source-aware-metadata")
    pipe = EnterpriseSearchPipeline(idx, embedder, LexicalCrossRescorer(), ExtractiveTestGenerator())

    for mode in ("baseline_vector", "bm25_only", "vector_only", "hybrid_rrf", "hybrid_rerank"):
        res = pipe.search("MTU mismatch hairpin SNAT 502", mode=mode, top_k=2)
        assert res.mode == mode
        assert res.results
        assert res.results[0].doc_id == "dsid_m1"
        assert res.timings.total_ms >= 0.0


def test_verify_citations_handles_period_before_citation_tag() -> None:
    chunks = [_make_chunk("dsid_pbc01", "RPO is 15 minutes and emergency US failover is capped at 4 hours.")]
    ans = "Target RPO is 15 minutes and emergency US failover is capped at 4 hours. [dsid_pbc01]"
    chk = verify_citations(ans, chunks)
    assert chk.all_citations_valid is True
    assert chk.cited_sentences == 1
    assert chk.grounding_score == 1.0
