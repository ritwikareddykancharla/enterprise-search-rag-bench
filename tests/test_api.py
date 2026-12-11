"""API integration tests running 100% offline against real EnterpriseRAG-Bench corpus."""

from __future__ import annotations

from fastapi.testclient import TestClient

from enterprise_search.api import create_app


def test_fastapi_health_questions_and_search_offline() -> None:
    app = create_app(offline_test_mode=True)
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["documents_loaded"] == 260
    assert body["questions_loaded"] == 60
    assert body["sources"] == ["slack", "email", "jira", "confluence", "drive"]

    qs = client.get("/api/questions")
    assert qs.status_code == 200
    q_data = qs.json()
    assert q_data["count"] == 60
    sample_q = q_data["questions"][0]

    # Test Hybrid + Rerank search
    s1 = client.post(
        "/api/search",
        json={
            "query": sample_q["question"],
            "mode": "hybrid_rerank",
            "top_k": 5,
            "sources": ["slack", "email", "jira", "confluence", "drive"],
        },
    )
    assert s1.status_code == 200
    d1 = s1.json()
    assert d1["mode"] == "hybrid_rerank"
    assert len(d1["results"]) == 5
    assert d1["citations"]["all_citations_valid"] is True

    # Test Baseline Vector-Only search with single-source filter
    s2 = client.post(
        "/api/search",
        json={
            "query": "EU failover RPO",
            "mode": "baseline_vector",
            "top_k": 3,
            "sources": ["email"],
        },
    )
    assert s2.status_code == 200
    d2 = s2.json()
    assert d2["mode"] == "baseline_vector"
    assert all(r["source"] == "email" for r in d2["results"])

    # Test document lookup
    doc_id = d1["results"][0]["doc_id"]
    doc_resp = client.get(f"/api/documents/{doc_id}")
    assert doc_resp.status_code == 200
    assert doc_resp.json()["doc_id"] == doc_id


def test_lambda_handler_routes_and_error_sanitization(monkeypatch) -> None:
    import json

    from enterprise_search import lambda_handler
    from enterprise_search.embeddings import DeterministicHashEmbedder
    from enterprise_search.generator import ExtractiveTestGenerator

    monkeypatch.setattr(lambda_handler._PIPELINE, "embedder", DeterministicHashEmbedder(dimensions=512))
    monkeypatch.setattr(lambda_handler._PIPELINE, "generator", ExtractiveTestGenerator())
    monkeypatch.setattr(lambda_handler._BASELINE, "embedder", DeterministicHashEmbedder(dimensions=512))
    monkeypatch.setattr(lambda_handler._BASELINE, "generator", ExtractiveTestGenerator())

    health = lambda_handler.handler({"requestContext": {"http": {"method": "GET", "path": "/api/health"}}})
    assert health["statusCode"] == 200
    hbody = json.loads(health["body"])
    assert hbody["status"] == "ok"
    assert hbody["reranker_model"] == "pairwise-lexical-metadata-rescorer-v1"

    bad = lambda_handler.handler(
        {
            "requestContext": {"http": {"method": "POST", "path": "/api/search"}},
            "body": json.dumps({"query": ""}),
        }
    )
    assert bad["statusCode"] == 400

    missing = lambda_handler.handler({"requestContext": {"http": {"method": "GET", "path": "/api/unknown"}}})
    assert missing["statusCode"] == 404
