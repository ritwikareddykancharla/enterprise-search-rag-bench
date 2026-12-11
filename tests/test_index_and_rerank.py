"""Unit tests for Okapi BM25, DenseVectorIndex, RRF (k=60), source filtering, and reranking."""

from __future__ import annotations

from pathlib import Path

from enterprise_search.embeddings import DeterministicHashEmbedder
from enterprise_search.index import (
    BM25Index,
    HybridIndex,
    reciprocal_rank_fusion,
    tokenize,
)
from enterprise_search.ingestion import chunk_corpus
from enterprise_search.models import EnterpriseDocument
from enterprise_search.reranker import LexicalCrossRescorer


def _sample_docs() -> list[EnterpriseDocument]:
    return [
        EnterpriseDocument(
            doc_id="dsid_jira_01",
            source="jira",
            title="Multipart upload 502 error after hairpin SNAT cutover",
            content="Ticket RED-204: Multipart uploads over 10 MiB fail with 502 due to MTU mismatch 1420 vs 1500 on Orpheus private-connect.",
            metadata={"ticket_key": "RED-204", "status": "Resolved"},
        ),
        EnterpriseDocument(
            doc_id="dsid_email_01",
            source="email",
            title="MedThink EU failover targets",
            content="From: rafael@redwood.com\nSubject: MedThink EU failover targets\n\nFailover order is EU primary -> EU warm standby -> US emergency failover (max 4 hours). RPO 15 minutes, RTO 30 minutes.",
            metadata={"from": "rafael@redwood.com", "subject": "MedThink EU failover targets"},
        ),
        EnterpriseDocument(
            doc_id="dsid_slack_01",
            source="slack",
            title="announcements",
            content="eva: Dedicated MI300 pool launched in ca-central with 8 reserved instances and +4 burst slots.",
            metadata={"channel": "#announcements", "participants": "eva"},
        ),
        EnterpriseDocument(
            doc_id="dsid_conf_01",
            source="confluence",
            title="Streaming Telemetry Metric Spec",
            content="SRE tracks forced streaming session finalization via stream.timebox_finalized labeled by route and model.",
            metadata={"sections": "Metrics"},
        ),
        EnterpriseDocument(
            doc_id="dsid_drive_01",
            source="drive",
            title="Policy Engine Hold-Down Design Doc",
            content="Owner: Marcus Lin\nHold-down dampening timer is set to 180 seconds before automatic failover rollback.",
            metadata={"owner": "Marcus Lin"},
        ),
    ]


def test_tokenizer_preserves_technical_identifiers() -> None:
    toks = tokenize("Check RED-204 and stream.timebox_finalized in #eng-infra")
    assert "red-204" in toks
    assert "stream.timebox_finalized" in toks
    assert "timebox" in toks
    assert "finalized" in toks


def test_bm25_exact_identifier_match() -> None:
    chunks = chunk_corpus(_sample_docs(), strategy="source-aware-metadata")
    bm25 = BM25Index(chunks)
    hits = bm25.search("stream.timebox_finalized SRE metric", top_k=3)
    assert hits
    assert chunks[hits[0][0]].doc_id == "dsid_conf_01"


def test_rrf_boosts_documents_found_by_both_retrievers() -> None:
    dense = [(1, 0.91), (2, 0.88), (3, 0.72)]
    sparse = [(2, 14.2), (4, 12.1), (1, 8.0)]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    # idx=2 is rank 2 in dense + rank 1 in sparse -> 1/62 + 1/61 beats idx=1 (1/61 + 1/63)
    assert fused[0][0] == 2
    assert fused[1][0] == 1


def test_hybrid_index_source_filtering_and_bundle_roundtrip(tmp_path: Path) -> None:
    docs = _sample_docs()
    chunks = chunk_corpus(docs, strategy="source-aware-metadata")
    embedder = DeterministicHashEmbedder(dimensions=64)
    vecs = embedder.embed_batch([c.text for c in chunks])
    idx = HybridIndex(chunks, vecs, strategy="source-aware-metadata", embedding_model_id=embedder.model_id)

    qv = embedder.embed_text("MedThink EU failover RPO 15 minutes")
    hits = idx.search_hybrid("MedThink EU failover RPO 15 minutes", qv, top_k=3)
    assert hits[0].doc_id == "dsid_email_01"

    slack_only = idx.search_hybrid("failover MI300 pool", qv, top_k=5, sources=["slack"])
    assert slack_only
    assert all(h.source == "slack" for h in slack_only)

    bundle_path = tmp_path / "bundle.json"
    idx.save_bundle(bundle_path)
    reloaded = HybridIndex.load_bundle(bundle_path)
    assert len(reloaded.chunks) == len(idx.chunks)
    reloaded_hits = reloaded.search_hybrid("MedThink EU failover RPO 15 minutes", qv, top_k=2)
    assert reloaded_hits[0].doc_id == "dsid_email_01"

    schema = idx.qdrant_collection_schema()
    assert schema["vectors"]["dense_titan_v2"]["size"] == 64
    assert "sparse_bm25" in schema["sparse_vectors"]


def test_lexical_cross_rescorer_promotes_exact_phrase_match() -> None:
    docs = _sample_docs()
    chunks = chunk_corpus(docs, strategy="source-aware-metadata")
    embedder = DeterministicHashEmbedder(dimensions=64)
    vecs = embedder.embed_batch([c.text for c in chunks])
    idx = HybridIndex(chunks, vecs)
    qv = embedder.embed_text("What is the hold-down dampening timer in Policy Engine?")
    cands = idx.search_hybrid("What is the hold-down dampening timer in Policy Engine?", qv, top_k=5)
    rescorer = LexicalCrossRescorer()
    reranked = rescorer.rerank("What is the hold-down dampening timer in Policy Engine?", cands, top_k=3)
    assert reranked[0].doc_id == "dsid_drive_01"
    assert reranked[0].rerank_score is not None
