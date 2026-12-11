"""Unit tests for multi-source EnterpriseRAG-Bench ingestion and 3 chunking strategies."""

from __future__ import annotations

from pathlib import Path

from enterprise_search.ingestion import chunk_corpus, chunk_document, load_corpus, load_questions
from enterprise_search.models import EnterpriseDocument

DATA_DIR = Path(__file__).resolve().parents[1] / "bench" / "data"


def test_real_erag_corpus_and_questions_loaded() -> None:
    docs = load_corpus(DATA_DIR / "corpus.jsonl")
    questions = load_questions(DATA_DIR / "questions_60.jsonl")
    assert len(docs) == 260
    assert len(questions) == 60
    sources = {d.source for d in docs}
    assert sources == {"slack", "email", "jira", "confluence", "drive"}

    doc_ids = {d.doc_id for d in docs}
    for q in questions:
        assert q["expected_doc_ids"], f"{q['question_id']} missing expected_doc_ids"
        for did in q["expected_doc_ids"]:
            assert did in doc_ids, f"Missing expected doc {did} for {q['question_id']}"


def test_fixed_512_drops_source_headers_and_caps_window() -> None:
    doc = EnterpriseDocument(
        doc_id="dsid_test_fixed",
        source="jira",
        title="Streaming SSE stall for Arcadia Health",
        content=("Token generation stalls mid-stream during SSE delivery. " * 25).strip(),
        metadata={"ticket_key": "RED-412", "status": "Open"},
    )
    chunks = chunk_document(doc, strategy="fixed-512")
    assert len(chunks) >= 2
    assert all(len(c.text) <= 512 for c in chunks)
    assert "[SOURCE:" not in chunks[0].text
    assert "RED-412" not in chunks[0].text


def test_recursive_1024_preserves_title() -> None:
    doc = EnterpriseDocument(
        doc_id="dsid_test_rec",
        source="confluence",
        title="Regional Failover Runbook",
        content="Overview\nEU primary fails over to EU warm standby.\n\nRecovery\nRPO is 15 minutes and RTO is 30 minutes.",
        metadata={},
    )
    chunks = chunk_document(doc, strategy="recursive-1024")
    assert len(chunks) >= 1
    assert chunks[0].text.startswith("Regional Failover Runbook")


def test_source_aware_metadata_preserves_all_five_source_headers() -> None:
    samples = [
        EnterpriseDocument(
            doc_id="dsid_s1",
            source="slack",
            title="eng-infra",
            content="eva: Dedicated MI300 pool opens in ca-central.\n\nryan: Initial pool is 8 reserved instances.",
            metadata={"channel": "#eng-infra", "participants": "eva, ryan"},
        ),
        EnterpriseDocument(
            doc_id="dsid_e1",
            source="email",
            title="EU failover SLA",
            content="From: rafael@redwood.com\nTo: elena@medthink.health\nDate: 2028-05-03\nSubject: EU failover SLA\n\nRPO is 15 minutes.",
            metadata={"from": "rafael@redwood.com", "to": "elena@medthink.health", "subject": "EU failover SLA"},
        ),
        EnterpriseDocument(
            doc_id="dsid_j1",
            source="jira",
            title="SSE stream freeze",
            content="Issue summary:\nClient never receives [DONE] frame.\n\nResolution:\nUpgrade ingress idle timeout to 300s.",
            metadata={"ticket_key": "RED-881", "status": "Resolved", "priority": "P1"},
        ),
        EnterpriseDocument(
            doc_id="dsid_c1",
            source="confluence",
            title="ADR-017 Retention Policy",
            content="## Retention Controls\nAudit logs are retained for 365 days in control plane storage.",
            metadata={"sections": "Retention Controls"},
        ),
        EnterpriseDocument(
            doc_id="dsid_d1",
            source="drive",
            title="Q2 Failover Spec",
            content="Context:\nHold-down timers prevent route flapping across regions.",
            metadata={"owner": "Priya Natarajan"},
        ),
    ]

    expected_markers = [
        ("SOURCE: SLACK", "CHANNEL: #eng-infra"),
        ("SOURCE: EMAIL", "SUBJECT: EU failover SLA"),
        ("SOURCE: JIRA", "TICKET: RED-881"),
        ("SOURCE: CONFLUENCE", "PAGE: ADR-017 Retention Policy"),
        ("SOURCE: GOOGLE DRIVE", "OWNER: Priya Natarajan"),
    ]
    for doc, (m1, m2) in zip(samples, expected_markers, strict=True):
        chunks = chunk_document(doc, strategy="source-aware-metadata")
        assert chunks
        assert m1 in chunks[0].text
        assert m2 in chunks[0].text


def test_chunk_corpus_produces_unique_chunk_ids() -> None:
    docs = load_corpus(DATA_DIR / "corpus.jsonl")[:20]
    for strat in ("fixed-512", "recursive-1024", "source-aware-metadata"):
        chunks = chunk_corpus(docs, strategy=strat)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))
        assert len(chunks) >= len(docs)
