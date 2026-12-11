"""AWS Lambda Function URL entrypoint for CloudFront `/api/*`.

Serves live multi-source enterprise search on the pre-embedded EnterpriseRAG-Bench
index using AWS Bedrock Titan Embed Text V2 + Okapi BM25 + RRF (k=60) + pairwise
lexical-metadata rescoring + citation-enforced Bedrock Claude Haiku 4.5.

Protected automatically by the attached `portfolio-bedrock-rate-limiter:2` Lambda Layer
(`PYTHONPATH=/var/task:/opt/python`, `PORTFOLIO_RATE_LIMIT_ENABLED=1`).
"""

from __future__ import annotations

import base64
import json
import logging
import os
from pathlib import Path
from typing import Any

from enterprise_search.baseline import NaiveBaselineSearch
from enterprise_search.embeddings import TITAN_EMBED_MODEL_ID, DeterministicHashEmbedder, TitanEmbedder
from enterprise_search.generator import CLAUDE_HAIKU_MODEL_ID, BedrockGenerator, ExtractiveTestGenerator
from enterprise_search.index import HybridIndex
from enterprise_search.ingestion import chunk_corpus, load_corpus, load_questions
from enterprise_search.models import ALL_SOURCES, SearchRequest
from enterprise_search.pipeline import EnterpriseSearchPipeline
from enterprise_search.reranker import build_default_reranker

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

REPO_ROOT = Path(os.environ.get("LAMBDA_TASK_ROOT") or Path(__file__).resolve().parents[2])
DATA_DIR = REPO_ROOT / "bench" / "data"
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"

_OFFLINE = os.getenv("OFFLINE_TEST_MODE", "0") == "1"
_EMBEDDER = DeterministicHashEmbedder(dimensions=512) if _OFFLINE else TitanEmbedder()
_GENERATOR = ExtractiveTestGenerator() if _OFFLINE else BedrockGenerator()
_RERANKER = build_default_reranker(prefer_onnx=False)

_DOCS = load_corpus(DATA_DIR / "corpus.jsonl")
_DOCS_BY_ID = {d.doc_id: d.model_dump() for d in _DOCS}
_QUESTIONS = load_questions(DATA_DIR / "questions_60.jsonl")

_PROD_BUNDLE = DATA_DIR / "prod_index_bundle.json"
_BASE_BUNDLE = DATA_DIR / "baseline_index_bundle.json"

if not _OFFLINE and _PROD_BUNDLE.exists():
    _PROD_INDEX = HybridIndex.load_bundle(_PROD_BUNDLE)
else:
    _p_chunks = chunk_corpus(_DOCS, strategy="source-aware-metadata")
    _PROD_INDEX = HybridIndex(_p_chunks, _EMBEDDER.embed_batch([c.text for c in _p_chunks]), strategy="source-aware-metadata")

if not _OFFLINE and _BASE_BUNDLE.exists():
    _BASE_INDEX = HybridIndex.load_bundle(_BASE_BUNDLE)
else:
    _b_chunks = chunk_corpus(_DOCS, strategy="fixed-512")
    _BASE_INDEX = HybridIndex(_b_chunks, _EMBEDDER.embed_batch([c.text for c in _b_chunks]), strategy="fixed-512")

_PIPELINE = EnterpriseSearchPipeline(
    index=_PROD_INDEX,
    embedder=_EMBEDDER,
    reranker=_RERANKER,
    generator=_GENERATOR,
)
_BASELINE = NaiveBaselineSearch(
    index=_BASE_INDEX,
    embedder=_EMBEDDER,
    generator=_GENERATOR,
)


def _json_response(status: int, payload: Any) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-store",
    }
    allowed_origin = os.getenv("ALLOWED_ORIGIN", "").strip()
    if allowed_origin:
        headers["Access-Control-Allow-Origin"] = allowed_origin
        headers["Access-Control-Allow-Headers"] = "Content-Type"
        headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return {
        "statusCode": status,
        "headers": headers,
        "body": json.dumps(payload),
    }


def _parse_body(event: dict[str, Any]) -> dict[str, Any]:
    raw = event.get("body") or ""
    if event.get("isBase64Encoded") and raw:
        raw = base64.b64decode(raw).decode("utf-8")
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    return json.loads(raw)


def handler(event: dict[str, Any], _context: Any = None) -> dict[str, Any]:
    http_ctx = event.get("requestContext", {}).get("http", {})
    method = (http_ctx.get("method") or event.get("httpMethod") or "GET").upper()
    path = (
        http_ctx.get("path")
        or event.get("rawPath")
        or event.get("path")
        or "/api/health"
    ).rstrip("/")

    if method == "OPTIONS":
        return _json_response(200, {"ok": True})

    if path == "/api/health" and method == "GET":
        return _json_response(
            200,
            {
                "status": "ok",
                "service": "enterprise-search-rag-bench",
                "version": "1.0.0",
                "runtime": "aws_lambda_function_url",
                "aws_region": os.getenv("AWS_REGION", "us-west-2"),
                "llm_model_id": CLAUDE_HAIKU_MODEL_ID,
                "embedding_model_id": TITAN_EMBED_MODEL_ID,
                "reranker_model": _RERANKER.model_name,
                "rate_limiter_enabled": os.getenv("PORTFOLIO_RATE_LIMIT_ENABLED", "0") == "1",
                "indexed_chunks": len(_PROD_INDEX.chunks),
                "baseline_chunks": len(_BASE_INDEX.chunks),
                "documents_loaded": len(_DOCS_BY_ID),
                "questions_loaded": len(_QUESTIONS),
                "sources": list(ALL_SOURCES),
            },
        )

    if path == "/api/questions" and method == "GET":
        return _json_response(200, {"count": len(_QUESTIONS), "questions": _QUESTIONS})

    if path == "/api/benchmark" and method == "GET":
        if not RESULTS_PATH.exists():
            return _json_response(404, {"error": "Benchmark results not found"})
        return _json_response(200, json.loads(RESULTS_PATH.read_text(encoding="utf-8")))

    if path.startswith("/api/documents/") and method == "GET":
        doc_id = path.split("/api/documents/", 1)[1].strip("/")
        doc = _DOCS_BY_ID.get(doc_id)
        if not doc:
            return _json_response(404, {"error": f"Document not found: {doc_id}"})
        return _json_response(200, doc)

    if path == "/api/search" and method == "POST":
        try:
            body = _parse_body(event)
            req = SearchRequest.model_validate(body)
        except Exception:
            return _json_response(400, {"error": "Invalid search request payload."})

        try:
            if req.mode == "baseline_vector":
                resp = _BASELINE.search(
                    query=req.query,
                    top_k=req.top_k,
                    sources=req.sources,
                    generate_answer=req.generate_answer,
                )
            else:
                resp = _PIPELINE.search(
                    query=req.query,
                    mode=req.mode,
                    top_k=req.top_k,
                    sources=req.sources,
                    generate_answer=req.generate_answer,
                )
            return _json_response(200, resp.model_dump())
        except Exception as exc:
            logger.exception("Search request failed: %s", exc)
            msg = str(exc).lower()
            if "rate limit" in msg or "throttl" in msg or "budget" in msg:
                return _json_response(429, {"error": "Rate limit reached. Please retry shortly."})
            return _json_response(500, {"error": "Search request failed. Please try again."})

    return _json_response(404, {"error": f"Route not found: {method} {path}"})
