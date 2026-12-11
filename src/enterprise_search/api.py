"""FastAPI server for local & Docker deployment of Enterprise Search with RAG."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from enterprise_search.baseline import NaiveBaselineSearch
from enterprise_search.embeddings import (
    TITAN_EMBED_MODEL_ID,
    DeterministicHashEmbedder,
    TitanEmbedder,
)
from enterprise_search.generator import CLAUDE_HAIKU_MODEL_ID, BedrockGenerator, ExtractiveTestGenerator
from enterprise_search.index import HybridIndex
from enterprise_search.ingestion import chunk_corpus, load_corpus, load_questions
from enterprise_search.models import ALL_SOURCES, SearchRequest, SearchResponse
from enterprise_search.pipeline import EnterpriseSearchPipeline
from enterprise_search.reranker import build_default_reranker

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "bench" / "data"
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
PROD_BUNDLE = DATA_DIR / "prod_index_bundle.json"
BASE_BUNDLE = DATA_DIR / "baseline_index_bundle.json"
UI_DIR = REPO_ROOT / "ui"


def build_runtime(offline_test_mode: bool = False) -> dict[str, Any]:
    """Load pre-embedded EnterpriseRAG-Bench bundles or build an offline test index."""
    embedder = DeterministicHashEmbedder() if offline_test_mode else TitanEmbedder()
    generator = ExtractiveTestGenerator() if offline_test_mode else BedrockGenerator()
    reranker = build_default_reranker(prefer_onnx=not offline_test_mode)

    if not offline_test_mode and PROD_BUNDLE.exists():
        prod_index = HybridIndex.load_bundle(PROD_BUNDLE)
    else:
        docs = load_corpus(DATA_DIR / "corpus.jsonl")
        chunks = chunk_corpus(docs, strategy="source-aware-metadata")
        vecs = embedder.embed_batch([c.text for c in chunks])
        prod_index = HybridIndex(chunks, vecs, strategy="source-aware-metadata", embedding_model_id=embedder.model_id)

    if not offline_test_mode and BASE_BUNDLE.exists():
        base_index = HybridIndex.load_bundle(BASE_BUNDLE)
    else:
        docs = load_corpus(DATA_DIR / "corpus.jsonl")
        chunks = chunk_corpus(docs, strategy="fixed-512")
        vecs = embedder.embed_batch([c.text for c in chunks])
        base_index = HybridIndex(chunks, vecs, strategy="fixed-512", embedding_model_id=embedder.model_id)

    questions = load_questions(DATA_DIR / "questions_60.jsonl") if (DATA_DIR / "questions_60.jsonl").exists() else []
    docs_by_id = {}
    if (DATA_DIR / "corpus.jsonl").exists():
        for d in load_corpus(DATA_DIR / "corpus.jsonl"):
            docs_by_id[d.doc_id] = d.model_dump()

    return {
        "pipeline": EnterpriseSearchPipeline(prod_index, embedder, reranker, generator),
        "baseline": NaiveBaselineSearch(base_index, embedder, generator),
        "prod_index": prod_index,
        "base_index": base_index,
        "questions": questions,
        "docs_by_id": docs_by_id,
    }


def create_app(offline_test_mode: bool | None = None) -> FastAPI:
    if offline_test_mode is None:
        offline_test_mode = os.getenv("OFFLINE_TEST_MODE", "0") == "1"

    app = FastAPI(title="Enterprise Search RAG Bench API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    rt = build_runtime(offline_test_mode=offline_test_mode)
    app.state.rt = rt

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "enterprise-search-rag-bench",
            "version": "1.0.0",
            "runtime": "fastapi",
            "aws_region": os.getenv("AWS_REGION", "us-west-2"),
            "llm_model_id": rt["pipeline"].generator.model_id,
            "embedding_model_id": rt["pipeline"].embedder.model_id,
            "reranker_model": rt["pipeline"].reranker.model_name,
            "indexed_chunks": len(rt["prod_index"].chunks),
            "baseline_chunks": len(rt["base_index"].chunks),
            "documents_loaded": len(rt["docs_by_id"]),
            "questions_loaded": len(rt["questions"]),
            "sources": list(ALL_SOURCES),
        }

    @app.get("/api/questions")
    def get_questions() -> dict[str, Any]:
        return {"count": len(rt["questions"]), "questions": rt["questions"]}

    @app.get("/api/benchmark")
    def get_benchmark() -> dict[str, Any]:
        if not RESULTS_PATH.exists():
            raise HTTPException(status_code=404, detail="Benchmark results not generated yet")
        return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str) -> dict[str, Any]:
        doc = rt["docs_by_id"].get(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail=f"Document not found: {doc_id}")
        return doc

    @app.post("/api/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        if req.mode == "baseline_vector":
            return rt["baseline"].search(
                query=req.query,
                top_k=req.top_k,
                sources=req.sources,
                generate_answer=req.generate_answer,
            )
        return rt["pipeline"].search(
            query=req.query,
            mode=req.mode,
            top_k=req.top_k,
            sources=req.sources,
            generate_answer=req.generate_answer,
        )

    if UI_DIR.exists():
        app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")

    return app


__all__ = ["CLAUDE_HAIKU_MODEL_ID", "TITAN_EMBED_MODEL_ID", "create_app"]
