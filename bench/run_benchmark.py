"""Live AWS Bedrock benchmark harness on real EnterpriseRAG-Bench data (60 labeled questions).

Evaluates:
  - 3 real chunking strategies (`fixed-512`, `recursive-1024`, `source-aware-metadata`)
  - 5 retrieval stages (`naive_baseline`, `bm25_only`, `vector_only`, `hybrid_rrf`, `hybrid_rerank`)
  - Live AWS Bedrock embeddings (`amazon.titan-embed-text-v2:0`)
  - Real ONNX cross-encoder reranking (`fastembed` `Xenova/ms-marco-MiniLM-L-6-v2`)
  - Live AWS Bedrock generation (`us.anthropic.claude-haiku-4-5-20251001-v1:0`)
  - Live LLM-as-judge factuality & faithfulness grading (`us.anthropic.claude-sonnet-4-6`)
  - Deterministic `[DOC_ID]` citation grounding verification
  - Exact p50 / p95 / p99 latency & source-by-source breakdown (Slack, Email, Jira, Confluence, Drive, Multi-Source)

Usage:
  eval "$(aws configure export-credentials --profile portfolio --format env)"
  export AWS_REGION=us-west-2
  uv run python bench/run_benchmark.py
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3

from enterprise_search.baseline import NaiveBaselineSearch
from enterprise_search.embeddings import (
    DEFAULT_EMBED_DIM,
    TITAN_EMBED_MODEL_ID,
    TitanEmbedder,
    load_or_compute_embeddings,
)
from enterprise_search.generator import (
    CLAUDE_HAIKU_MODEL_ID,
    CLAUDE_SONNET_JUDGE_MODEL_ID,
    BedrockGenerator,
)
from enterprise_search.index import HybridIndex
from enterprise_search.ingestion import chunk_corpus, load_corpus, load_questions
from enterprise_search.models import ALL_SOURCES, ChunkingStrategy, RetrievedChunk
from enterprise_search.pipeline import EnterpriseSearchPipeline
from enterprise_search.reranker import CROSS_ENCODER_MODEL, CrossEncoderReranker

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "bench" / "data"
RESULTS_DIR = ROOT / "bench" / "results"
CACHE_DIR = ROOT / "bench" / "data" / "embed_cache"


JUDGE_SYSTEM_PROMPT = """You are a strict enterprise RAG evaluation judge.
You receive:
- The user question
- The reference gold answer and list of required ground-truth facts
- The retrieved context chunks provided to the model
- The model's candidate answer

Score two independent dimensions strictly on [0.0, 1.0]:
1. `factuality`: Fraction of the required ground-truth facts that the candidate answer states accurately and completely (1.0 = all key facts accurate; 0.5 = partial; 0.0 = wrong, missing key facts, or refusal when answer exists).
2. `faithfulness`: Whether every factual claim in the candidate answer is directly supported by the retrieved context chunks without hallucination (1.0 = completely grounded in retrieved chunks; 0.0 = fabricated/unsupported claims).

Return ONLY valid JSON with exact keys:
{"factuality": 0.0, "faithfulness": 0.0, "facts_covered": 0, "total_facts": 0, "verdict": "PASS|PARTIAL|FAIL", "rationale": "one short sentence"}"""


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 2)
    return round(s[f] + (s[c] - s[f]) * (k - f), 2)


def retrieval_metrics(hits: list[RetrievedChunk], expected_doc_ids: list[str]) -> dict[str, float]:
    expected = set(expected_doc_ids)
    # Chunk-level Context Precision@5 (fraction of top-5 chunks from relevant documents, weighted by rank)
    top5_chunks = hits[:5]
    chunk_rel = 0
    chunk_ap_sum = 0.0
    for idx, h in enumerate(top5_chunks, start=1):
        if h.doc_id in expected:
            chunk_rel += 1
            chunk_ap_sum += chunk_rel / idx
    chunk_p5 = chunk_rel / max(1, len(top5_chunks))

    # Deduplicated ordered doc IDs for Recall@k and MRR@5
    unique_doc_ids: list[str] = []
    for h in hits:
        if h.doc_id not in unique_doc_ids:
            unique_doc_ids.append(h.doc_id)

    def recall_at(k: int) -> float:
        if not expected:
            return 0.0
        # Recall@k over the top-k retrieved slots (unique docs appearing in hits[:k])
        found = {h.doc_id for h in hits[:k]} & expected
        return len(found) / len(expected)

    doc_rel = 0
    doc_ap_sum = 0.0
    for idx, did in enumerate(unique_doc_ids[:5], start=1):
        if did in expected:
            doc_rel += 1
            doc_ap_sum += doc_rel / idx
    ap5 = doc_ap_sum / max(1, min(len(expected), 5))

    mrr5 = 0.0
    for idx, h in enumerate(top5_chunks, start=1):
        if h.doc_id in expected:
            mrr5 = 1.0 / idx
            break

    return {
        "recall_at_1": round(recall_at(1), 4),
        "recall_at_3": round(recall_at(3), 4),
        "recall_at_5": round(recall_at(5), 4),
        "context_precision_at_5": round(ap5, 4),
        "raw_precision_at_5": round(chunk_p5, 4),
        "mrr_at_5": round(mrr5, 4),
    }


def make_fresh_bedrock_client(region: str):
    """Export fresh AWS SSO credentials from the portfolio profile so long eval runs never expire."""
    try:
        raw = subprocess.check_output(
            ["aws", "configure", "export-credentials", "--profile", "portfolio", "--format", "process"],
            text=True,
            timeout=15,
        )
        creds = json.loads(raw)
        return boto3.client(
            "bedrock-runtime",
            region_name=region,
            aws_access_key_id=creds["AccessKeyId"],
            aws_secret_access_key=creds["SecretAccessKey"],
            aws_session_token=creds.get("SessionToken"),
        )
    except Exception:
        return boto3.client("bedrock-runtime", region_name=region)


def judge_answer_sonnet(
    bedrock_client,
    question: dict[str, Any],
    candidate_answer: str,
    retrieved_chunks: list[RetrievedChunk],
    retries: int = 5,
) -> dict[str, Any]:
    facts = question.get("answer_facts") or []
    facts_text = "\n".join(f"- {f}" for f in facts) if facts else "(See gold answer)"
    ctx_text = "\n\n".join(
        f"[{c.doc_id}] ({c.source}) {c.title}\n{c.text[:1100]}" for c in retrieved_chunks[:5]
    )
    prompt = (
        f"Question:\n{question['question']}\n\n"
        f"Gold Answer:\n{question['gold_answer']}\n\n"
        f"Required Facts ({len(facts)}):\n{facts_text}\n\n"
        f"Retrieved Context:\n{ctx_text}\n\n"
        f"Candidate Answer:\n{candidate_answer}"
    )

    for attempt in range(retries):
        try:
            resp = bedrock_client.converse(
                modelId=CLAUDE_SONNET_JUDGE_MODEL_ID,
                system=[{"text": JUDGE_SYSTEM_PROMPT}],
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"maxTokens": 260, "temperature": 0.0},
            )
            raw = "".join(b.get("text", "") for b in resp["output"]["message"]["content"]).strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(m.group(0) if m else raw)
            fact = max(0.0, min(1.0, float(parsed.get("factuality", 0.0))))
            faith = max(0.0, min(1.0, float(parsed.get("faithfulness", 0.0))))
            return {
                "factuality": round(fact, 4),
                "faithfulness": round(faith, 4),
                "facts_covered": int(parsed.get("facts_covered", 0)),
                "total_facts": int(parsed.get("total_facts", len(facts))),
                "verdict": str(parsed.get("verdict", "PARTIAL")),
                "rationale": str(parsed.get("rationale", ""))[:220],
            }
        except Exception:
            if attempt == retries - 1:
                return {
                    "factuality": 0.0,
                    "faithfulness": 0.0,
                    "facts_covered": 0,
                    "total_facts": len(facts),
                    "verdict": "ERROR",
                    "rationale": "Judge parsing error",
                }
            time.sleep(0.8 * (2**attempt))
    return {"factuality": 0.0, "faithfulness": 0.0, "facts_covered": 0, "total_facts": len(facts), "verdict": "ERROR", "rationale": ""}


def avg(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    region = os.getenv("AWS_REGION", "us-west-2")
    print(f"=== EnterpriseRAG-Bench Live AWS Bedrock Benchmark ({region}) ===")

    docs = load_corpus(DATA_DIR / "corpus.jsonl")
    questions = load_questions(DATA_DIR / "questions_60.jsonl")
    print(f"Loaded {len(docs)} real EnterpriseRAG-Bench docs and {len(questions)} labeled questions.")

    embedder = TitanEmbedder(model_id=TITAN_EMBED_MODEL_ID, dimensions=DEFAULT_EMBED_DIM, region_name=region)
    generator = BedrockGenerator(model_id=CLAUDE_HAIKU_MODEL_ID, region_name=region)
    reranker = CrossEncoderReranker(model_name=CROSS_ENCODER_MODEL)
    judge_client = boto3.client("bedrock-runtime", region_name=region)

    # 1. Chunk & embed all 3 strategies live with AWS Bedrock Titan Embed Text V2
    strategies: list[ChunkingStrategy] = ["fixed-512", "recursive-1024", "source-aware-metadata"]
    indexes: dict[ChunkingStrategy, HybridIndex] = {}
    chunk_stats: dict[str, dict[str, Any]] = {}

    for strat in strategies:
        t0 = time.perf_counter()
        chunks = chunk_corpus(docs, strategy=strat)
        print(f"\n[Chunking: {strat}] {len(chunks)} chunks -> embedding with {TITAN_EMBED_MODEL_ID}...")
        vecs = load_or_compute_embeddings(
            chunks,
            embedder,
            cache_path=CACHE_DIR / f"titan_v2_{strat}.json",
            max_workers=8,
        )
        indexes[strat] = HybridIndex(
            chunks=chunks,
            vectors=vecs,
            strategy=strat,
            embedding_model_id=TITAN_EMBED_MODEL_ID,
            rrf_k=60,
        )
        avg_chars = round(sum(len(c.text) for c in chunks) / max(1, len(chunks)), 1)
        chunk_stats[strat] = {
            "chunk_count": len(chunks),
            "avg_chars": avg_chars,
            "build_seconds": round(time.perf_counter() - t0, 2),
        }
        print(f"  ready: {len(chunks)} chunks (avg {avg_chars} chars) in {chunk_stats[strat]['build_seconds']}s")

    # Save pre-embedded bundles for AWS Lambda + FastAPI live serving
    indexes["source-aware-metadata"].save_bundle(DATA_DIR / "prod_index_bundle.json")
    indexes["fixed-512"].save_bundle(DATA_DIR / "baseline_index_bundle.json")
    print(
        f"\nSaved Lambda bundles: prod={round((DATA_DIR / 'prod_index_bundle.json').stat().st_size / 1e6, 2)}MB, "
        f"baseline={round((DATA_DIR / 'baseline_index_bundle.json').stat().st_size / 1e6, 2)}MB"
    )

    # 2. Pre-embed all 60 questions live with Titan V2 (cache to disk + record real latency)
    q_cache_path = CACHE_DIR / "query_vectors.json"
    if q_cache_path.exists():
        q_cache = json.loads(q_cache_path.read_text(encoding="utf-8"))
        q_vectors = q_cache["vectors"]
        q_embed_ms = q_cache["latencies_ms"]
        print(f"\nLoaded cached live Titan V2 query vectors ({len(q_vectors)} questions, p50={percentile(list(q_embed_ms.values()), 50)}ms)")
    else:
        print(f"\nEmbedding {len(questions)} real questions live via {TITAN_EMBED_MODEL_ID}...")
        q_vectors = {}
        q_embed_ms = {}
        for q in questions:
            te0 = time.perf_counter()
            q_vectors[q["question_id"]] = embedder.embed_text(q["question"])
            q_embed_ms[q["question_id"]] = round((time.perf_counter() - te0) * 1000.0, 2)
        q_cache_path.write_text(json.dumps({"vectors": q_vectors, "latencies_ms": q_embed_ms}), encoding="utf-8")
        print(f"  query embed latency p50={percentile(list(q_embed_ms.values()), 50)}ms p95={percentile(list(q_embed_ms.values()), 95)}ms")

    # Warm up ONNX cross-encoder once before timing
    reranker.rerank("warmup query", indexes["source-aware-metadata"].search_bm25("failover", top_k=5), top_k=5)

    # 3. Chunking strategy ablation (across fixed-512, recursive-1024, source-aware-metadata)
    print("\nRunning 3-strategy chunking ablation across all 60 questions...")
    chunking_ablation: list[dict[str, Any]] = []
    cached_prod_rerank_hits: dict[str, tuple[list[RetrievedChunk], float, float]] = {}
    for strat in strategies:
        pipe = EnterpriseSearchPipeline(indexes[strat], embedder, reranker, generator, rerank_depth=15)
        vec_rows, hyb_rows, rr_rows = [], [], []
        for q in questions:
            qid = q["question_id"]
            qv = q_vectors[qid]
            if strat == "fixed-512":
                # Naive fixed-512 vector baseline retrieves raw top-5 chunks (no doc dedup)
                h_vec = indexes[strat].search_vector(qv, top_k=5, dedup_docs=False)
            else:
                h_vec, _, _, _ = pipe.retrieve(q["question"], mode="vector_only", top_k=5, query_vector=qv)
            h_hyb, _, _, _ = pipe.retrieve(q["question"], mode="hybrid_rrf", top_k=5, query_vector=qv)
            h_rr, _, ret_ms, rr_ms = pipe.retrieve(q["question"], mode="hybrid_rerank", top_k=5, query_vector=qv)
            if strat == "source-aware-metadata":
                cached_prod_rerank_hits[qid] = (h_rr, ret_ms, rr_ms)
            vec_rows.append(retrieval_metrics(h_vec, q["expected_doc_ids"]))
            hyb_rows.append(retrieval_metrics(h_hyb, q["expected_doc_ids"]))
            rr_rows.append(retrieval_metrics(h_rr, q["expected_doc_ids"]))
        chunking_ablation.append(
            {
                "strategy": strat,
                "chunk_count": chunk_stats[strat]["chunk_count"],
                "avg_chars": chunk_stats[strat]["avg_chars"],
                "vector_only": {
                    "recall_at_1": avg([r["recall_at_1"] for r in vec_rows]),
                    "recall_at_3": avg([r["recall_at_3"] for r in vec_rows]),
                    "recall_at_5": avg([r["recall_at_5"] for r in vec_rows]),
                    "context_precision_at_5": avg([r["context_precision_at_5"] for r in vec_rows]),
                    "mrr_at_5": avg([r["mrr_at_5"] for r in vec_rows]),
                },
                "hybrid_rrf": {
                    "recall_at_1": avg([r["recall_at_1"] for r in hyb_rows]),
                    "recall_at_3": avg([r["recall_at_3"] for r in hyb_rows]),
                    "recall_at_5": avg([r["recall_at_5"] for r in hyb_rows]),
                    "context_precision_at_5": avg([r["context_precision_at_5"] for r in hyb_rows]),
                    "mrr_at_5": avg([r["mrr_at_5"] for r in hyb_rows]),
                },
                "hybrid_rerank": {
                    "recall_at_1": avg([r["recall_at_1"] for r in rr_rows]),
                    "recall_at_3": avg([r["recall_at_3"] for r in rr_rows]),
                    "recall_at_5": avg([r["recall_at_5"] for r in rr_rows]),
                    "context_precision_at_5": avg([r["context_precision_at_5"] for r in rr_rows]),
                    "mrr_at_5": avg([r["mrr_at_5"] for r in rr_rows]),
                },
            }
        )
        print(
            f"  {strat:22s} | Vector R@5={chunking_ablation[-1]['vector_only']['recall_at_5']:.3f} "
            f"| Hybrid RRF R@5={chunking_ablation[-1]['hybrid_rrf']['recall_at_5']:.3f} "
            f"| Hybrid+Rerank R@5={chunking_ablation[-1]['hybrid_rerank']['recall_at_5']:.3f} "
            f"MRR@5={chunking_ablation[-1]['hybrid_rerank']['mrr_at_5']:.3f}"
        )

    # 4. Five-stage Retrieval Progression (Naive Baseline -> BM25 -> Vector -> Hybrid RRF -> Hybrid + Rerank)
    print("\nEvaluating all 5 retrieval stages across 60 questions...")
    naive_base = NaiveBaselineSearch(indexes["fixed-512"], embedder, generator)

    stage_specs = [
        ("naive_baseline", "Naive Baseline (Fixed-512 + Vector)", "fixed-512", "baseline_vector"),
        ("bm25_only", "BM25-Only (Source-Aware)", "source-aware-metadata", "bm25_only"),
        ("vector_only", "Vector-Only (Source-Aware Titan V2)", "source-aware-metadata", "vector_only"),
        ("hybrid_rrf", "Hybrid RRF (Titan V2 + BM25, k=60)", "source-aware-metadata", "hybrid_rrf"),
        ("hybrid_rerank", "Hybrid RRF + Cross-Encoder Rerank", "source-aware-metadata", "hybrid_rerank"),
    ]

    stage_retrieval_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stage_hits_by_q: dict[str, dict[str, list[RetrievedChunk]]] = defaultdict(dict)
    stage_ret_latencies: dict[str, list[float]] = defaultdict(list)

    for stage_key, _label, strat, mode in stage_specs:
        pipe = EnterpriseSearchPipeline(indexes[strat], embedder, reranker, generator, rerank_depth=15)
        for q in questions:
            qid = q["question_id"]
            qv = q_vectors[qid]
            if stage_key == "naive_baseline":
                tr0 = time.perf_counter()
                hits = indexes[strat].search_vector(qv, top_k=5, dedup_docs=False)
                ret_ms = (time.perf_counter() - tr0) * 1000.0
                rr_ms = 0.0
            elif stage_key == "hybrid_rerank" and qid in cached_prod_rerank_hits:
                hits, ret_ms, rr_ms = cached_prod_rerank_hits[qid]
            else:
                hits, _emb_ms, ret_ms, rr_ms = pipe.retrieve(q["question"], mode=mode, top_k=5, query_vector=qv)
            emb_cost_ms = 0.0 if mode == "bm25_only" else q_embed_ms[qid]
            total_ret_ms = round(emb_cost_ms + ret_ms + rr_ms, 2)
            m = retrieval_metrics(hits, q["expected_doc_ids"])
            m["retrieval_latency_ms"] = total_ret_ms
            m["search_only_ms"] = round(ret_ms + rr_ms, 2)
            m["rerank_ms"] = round(rr_ms, 2)
            stage_retrieval_records[stage_key].append({"question_id": qid, **m})
            stage_hits_by_q[stage_key][qid] = hits
            stage_ret_latencies[stage_key].append(total_ret_ms)

    # 5. Live AWS Bedrock Generation (Haiku 4.5) + Live Sonnet 4.6 Judge for Naive Baseline vs Production Hybrid+Rerank
    # Refresh AWS credentials right before the live LLM generation + judge phase!
    fresh_client = make_fresh_bedrock_client(region)
    generator._client = fresh_client
    judge_client = fresh_client
    naive_base.generator._client = fresh_client
    print(f"\nRunning live AWS Bedrock generation ({CLAUDE_HAIKU_MODEL_ID}) + Sonnet 4.6 judge across all 60 questions (Naive Baseline vs Hybrid + Rerank)...")

    from enterprise_search.generator import verify_citations

    def eval_one_question(q: dict[str, Any]) -> dict[str, Any]:
        qid = q["question_id"]
        qv = q_vectors[qid]
        emb_ms = q_embed_ms[qid]

        # Naive baseline end-to-end
        base_resp = naive_base.search(q["question"], top_k=5, generate_answer=True, query_vector=qv)
        base_e2e_ms = round(emb_ms + base_resp.timings.retrieve_ms + base_resp.timings.generate_ms + base_resp.timings.verify_ms, 2)
        base_ret_m = retrieval_metrics(base_resp.results, q["expected_doc_ids"])
        base_judge = judge_answer_sonnet(judge_client, q, base_resp.answer, base_resp.results)

        # Production Hybrid + Cross-Encoder Rerank end-to-end (reuse exact ONNX reranked hits)
        prod_hits, prod_ret_ms, prod_rr_ms = cached_prod_rerank_hits[qid]
        tg0 = time.perf_counter()
        prod_answer = generator.generate(q["question"], prod_hits, enforce_citations=True)
        prod_gen_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
        tv0 = time.perf_counter()
        prod_cites = verify_citations(prod_answer, prod_hits)
        prod_ver_ms = round((time.perf_counter() - tv0) * 1000.0, 2)
        prod_e2e_ms = round(emb_ms + prod_ret_ms + prod_rr_ms + prod_gen_ms + prod_ver_ms, 2)
        prod_ret_m = retrieval_metrics(prod_hits, q["expected_doc_ids"])
        prod_judge = judge_answer_sonnet(judge_client, q, prod_answer, prod_hits)

        return {
            "question_id": qid,
            "question_type": q["question_type"],
            "sources": q["sources"],
            "primary_source": q["primary_source"],
            "question": q["question"],
            "expected_doc_ids": q["expected_doc_ids"],
            "gold_answer": q["gold_answer"],
            "baseline": {
                "retrieval": base_ret_m,
                "retrieved_doc_ids": [h.doc_id for h in base_resp.results],
                "retrieved_sources": [h.source for h in base_resp.results],
                "retrieved_titles": [h.title for h in base_resp.results],
                "answer": base_resp.answer,
                "citations": base_resp.citations.model_dump(),
                "judge": base_judge,
                "timings": {
                    **base_resp.timings.model_dump(),
                    "embed_ms": emb_ms,
                    "e2e_ms": base_e2e_ms,
                },
            },
            "production": {
                "retrieval": prod_ret_m,
                "retrieved_doc_ids": [h.doc_id for h in prod_hits],
                "retrieved_sources": [h.source for h in prod_hits],
                "retrieved_titles": [h.title for h in prod_hits],
                "answer": prod_answer,
                "citations": prod_cites.model_dump(),
                "judge": prod_judge,
                "timings": {
                    "embed_ms": emb_ms,
                    "retrieve_ms": round(prod_ret_ms, 2),
                    "rerank_ms": round(prod_rr_ms, 2),
                    "generate_ms": prod_gen_ms,
                    "verify_ms": prod_ver_ms,
                    "total_ms": prod_e2e_ms,
                    "e2e_ms": prod_e2e_ms,
                },
            },
        }

    # Run with controlled concurrency (4 workers) to keep Bedrock happy & fast
    traces_by_id: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(eval_one_question, q): q["question_id"] for q in questions}
        done_count = 0
        for fut in as_completed(futs):
            rec = fut.result()
            traces_by_id[rec["question_id"]] = rec
            done_count += 1
            if done_count % 10 == 0 or done_count == len(questions):
                print(
                    f"  evaluated {done_count}/{len(questions)} | latest {rec['question_id']} "
                    f"base_fact={rec['baseline']['judge']['factuality']:.2f} -> prod_fact={rec['production']['judge']['factuality']:.2f}"
                )

    ordered_traces = [traces_by_id[q["question_id"]] for q in questions]

    # Save live traces JSONL
    traces_path = RESULTS_DIR / "live_erag_traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as fh:
        for tr in ordered_traces:
            fh.write(json.dumps(tr, ensure_ascii=False) + "\n")

    # Aggregate 5-stage retrieval table
    stages_summary: list[dict[str, Any]] = []
    for stage_key, label, strat, mode in stage_specs:
        recs = stage_retrieval_records[stage_key]
        lats = stage_ret_latencies[stage_key]
        row: dict[str, Any] = {
            "stage": stage_key,
            "label": label,
            "chunking_strategy": strat,
            "mode": mode,
            "recall_at_1": avg([r["recall_at_1"] for r in recs]),
            "recall_at_3": avg([r["recall_at_3"] for r in recs]),
            "recall_at_5": avg([r["recall_at_5"] for r in recs]),
            "context_precision_at_5": avg([r["context_precision_at_5"] for r in recs]),
            "mrr_at_5": avg([r["mrr_at_5"] for r in recs]),
            "retrieval_p50_ms": percentile(lats, 50),
            "retrieval_p95_ms": percentile(lats, 95),
            "retrieval_p99_ms": percentile(lats, 99),
        }
        if stage_key == "naive_baseline":
            e2es = [t["baseline"]["timings"]["e2e_ms"] for t in ordered_traces]
            row.update(
                {
                    "factuality": avg([t["baseline"]["judge"]["factuality"] for t in ordered_traces]),
                    "faithfulness": avg([t["baseline"]["judge"]["faithfulness"] for t in ordered_traces]),
                    "citation_grounding_pct": round(
                        100.0 * avg([t["baseline"]["citations"]["grounding_score"] for t in ordered_traces]), 1
                    ),
                    "valid_citation_rate_pct": round(
                        100.0 * avg([1.0 if t["baseline"]["citations"]["all_citations_valid"] else 0.0 for t in ordered_traces]),
                        1,
                    ),
                    "e2e_p50_ms": percentile(e2es, 50),
                    "e2e_p95_ms": percentile(e2es, 95),
                    "e2e_p99_ms": percentile(e2es, 99),
                }
            )
        elif stage_key == "hybrid_rerank":
            e2es = [t["production"]["timings"]["e2e_ms"] for t in ordered_traces]
            row.update(
                {
                    "factuality": avg([t["production"]["judge"]["factuality"] for t in ordered_traces]),
                    "faithfulness": avg([t["production"]["judge"]["faithfulness"] for t in ordered_traces]),
                    "citation_grounding_pct": round(
                        100.0 * avg([t["production"]["citations"]["grounding_score"] for t in ordered_traces]), 1
                    ),
                    "valid_citation_rate_pct": round(
                        100.0 * avg([1.0 if t["production"]["citations"]["all_citations_valid"] else 0.0 for t in ordered_traces]),
                        1,
                    ),
                    "e2e_p50_ms": percentile(e2es, 50),
                    "e2e_p95_ms": percentile(e2es, 95),
                    "e2e_p99_ms": percentile(e2es, 99),
                }
            )
        stages_summary.append(row)

    # Per-source breakdown across all 5 enterprise sources + multi_source
    source_groups = list(ALL_SOURCES) + ["multi_source"]
    by_source: list[dict[str, Any]] = []
    for src in source_groups:
        sub = [t for t in ordered_traces if t["primary_source"] == src]
        if not sub:
            continue
        by_source.append(
            {
                "source": src,
                "question_count": len(sub),
                "baseline": {
                    "recall_at_1": avg([t["baseline"]["retrieval"]["recall_at_1"] for t in sub]),
                    "recall_at_5": avg([t["baseline"]["retrieval"]["recall_at_5"] for t in sub]),
                    "context_precision_at_5": avg([t["baseline"]["retrieval"]["context_precision_at_5"] for t in sub]),
                    "mrr_at_5": avg([t["baseline"]["retrieval"]["mrr_at_5"] for t in sub]),
                    "factuality": avg([t["baseline"]["judge"]["factuality"] for t in sub]),
                    "faithfulness": avg([t["baseline"]["judge"]["faithfulness"] for t in sub]),
                    "citation_grounding_pct": round(
                        100.0 * avg([t["baseline"]["citations"]["grounding_score"] for t in sub]), 1
                    ),
                    "e2e_p95_ms": percentile([t["baseline"]["timings"]["e2e_ms"] for t in sub], 95),
                },
                "production": {
                    "recall_at_1": avg([t["production"]["retrieval"]["recall_at_1"] for t in sub]),
                    "recall_at_5": avg([t["production"]["retrieval"]["recall_at_5"] for t in sub]),
                    "context_precision_at_5": avg([t["production"]["retrieval"]["context_precision_at_5"] for t in sub]),
                    "mrr_at_5": avg([t["production"]["retrieval"]["mrr_at_5"] for t in sub]),
                    "factuality": avg([t["production"]["judge"]["factuality"] for t in sub]),
                    "faithfulness": avg([t["production"]["judge"]["faithfulness"] for t in sub]),
                    "citation_grounding_pct": round(
                        100.0 * avg([t["production"]["citations"]["grounding_score"] for t in sub]), 1
                    ),
                    "e2e_p95_ms": percentile([t["production"]["timings"]["e2e_ms"] for t in sub], 95),
                },
            }
        )

    # Also compute inclusive per-source metrics (any question touching that source)
    by_source_inclusive: list[dict[str, Any]] = []
    for src in ALL_SOURCES:
        sub = [t for t in ordered_traces if src in t["sources"]]
        by_source_inclusive.append(
            {
                "source": src,
                "question_count": len(sub),
                "baseline_recall_at_5": avg([t["baseline"]["retrieval"]["recall_at_5"] for t in sub]),
                "prod_recall_at_5": avg([t["production"]["retrieval"]["recall_at_5"] for t in sub]),
                "baseline_factuality": avg([t["baseline"]["judge"]["factuality"] for t in sub]),
                "prod_factuality": avg([t["production"]["judge"]["factuality"] for t in sub]),
            }
        )

    # Per question-type breakdown
    by_qtype: list[dict[str, Any]] = []
    qtypes = sorted({t["question_type"] for t in ordered_traces})
    for qt in qtypes:
        sub = [t for t in ordered_traces if t["question_type"] == qt]
        by_qtype.append(
            {
                "question_type": qt,
                "question_count": len(sub),
                "baseline_recall_at_5": avg([t["baseline"]["retrieval"]["recall_at_5"] for t in sub]),
                "prod_recall_at_5": avg([t["production"]["retrieval"]["recall_at_5"] for t in sub]),
                "baseline_mrr_at_5": avg([t["baseline"]["retrieval"]["mrr_at_5"] for t in sub]),
                "prod_mrr_at_5": avg([t["production"]["retrieval"]["mrr_at_5"] for t in sub]),
                "baseline_factuality": avg([t["baseline"]["judge"]["factuality"] for t in sub]),
                "prod_factuality": avg([t["production"]["judge"]["factuality"] for t in sub]),
            }
        )

    base_summary = stages_summary[0]
    prod_summary = stages_summary[-1]

    # Pick top concrete "Before vs After" hero examples where Baseline missed & Production nailed it
    win_cases = [
        t
        for t in ordered_traces
        if t["production"]["retrieval"]["recall_at_5"] > t["baseline"]["retrieval"]["recall_at_5"]
        and t["production"]["judge"]["factuality"] >= 0.85
        and t["baseline"]["judge"]["factuality"] <= 0.5
    ]
    win_cases.sort(
        key=lambda t: (
            t["production"]["judge"]["factuality"] - t["baseline"]["judge"]["factuality"],
            t["production"]["retrieval"]["recall_at_5"] - t["baseline"]["retrieval"]["recall_at_5"],
        ),
        reverse=True,
    )

    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "EnterpriseRAG-Bench",
            "source_repo": "https://github.com/onyx-dot-app/EnterpriseRAG-Bench",
            "huggingface": "https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench",
            "company": "Redwood Inference",
            "documents_indexed": len(docs),
            "questions_evaluated": len(questions),
            "sources": list(ALL_SOURCES),
        },
        "models": {
            "embedding": TITAN_EMBED_MODEL_ID,
            "embedding_dimensions": DEFAULT_EMBED_DIM,
            "reranker": CROSS_ENCODER_MODEL,
            "generator": CLAUDE_HAIKU_MODEL_ID,
            "judge": CLAUDE_SONNET_JUDGE_MODEL_ID,
            "aws_region": region,
        },
        "headline": {
            "baseline_recall_at_1": base_summary["recall_at_1"],
            "prod_recall_at_1": prod_summary["recall_at_1"],
            "baseline_recall_at_3": base_summary["recall_at_3"],
            "prod_recall_at_3": prod_summary["recall_at_3"],
            "baseline_recall_at_5": base_summary["recall_at_5"],
            "prod_recall_at_5": prod_summary["recall_at_5"],
            "baseline_context_precision_at_5": base_summary["context_precision_at_5"],
            "prod_context_precision_at_5": prod_summary["context_precision_at_5"],
            "baseline_mrr_at_5": base_summary["mrr_at_5"],
            "prod_mrr_at_5": prod_summary["mrr_at_5"],
            "baseline_factuality": base_summary["factuality"],
            "prod_factuality": prod_summary["factuality"],
            "baseline_faithfulness": base_summary["faithfulness"],
            "prod_faithfulness": prod_summary["faithfulness"],
            "baseline_citation_grounding_pct": base_summary["citation_grounding_pct"],
            "prod_citation_grounding_pct": prod_summary["citation_grounding_pct"],
            "baseline_valid_citation_rate_pct": base_summary["valid_citation_rate_pct"],
            "prod_valid_citation_rate_pct": prod_summary["valid_citation_rate_pct"],
            "baseline_e2e_p50_ms": base_summary["e2e_p50_ms"],
            "prod_e2e_p50_ms": prod_summary["e2e_p50_ms"],
            "baseline_e2e_p95_ms": base_summary["e2e_p95_ms"],
            "prod_e2e_p95_ms": prod_summary["e2e_p95_ms"],
            "baseline_e2e_p99_ms": base_summary["e2e_p99_ms"],
            "prod_e2e_p99_ms": prod_summary["e2e_p99_ms"],
            "prod_retrieval_p50_ms": prod_summary["retrieval_p50_ms"],
            "prod_retrieval_p95_ms": prod_summary["retrieval_p95_ms"],
        },
        "retrieval_stages": stages_summary,
        "chunking_ablation": chunking_ablation,
        "by_source": by_source,
        "by_source_inclusive": by_source_inclusive,
        "by_question_type": by_qtype,
        "featured_wins": [
            {
                "question_id": w["question_id"],
                "primary_source": w["primary_source"],
                "question_type": w["question_type"],
                "question": w["question"],
                "expected_doc_ids": w["expected_doc_ids"],
                "baseline_top_doc": w["baseline"]["retrieved_doc_ids"][0] if w["baseline"]["retrieved_doc_ids"] else "",
                "baseline_top_title": w["baseline"]["retrieved_titles"][0] if w["baseline"]["retrieved_titles"] else "",
                "baseline_recall_at_5": w["baseline"]["retrieval"]["recall_at_5"],
                "baseline_factuality": w["baseline"]["judge"]["factuality"],
                "baseline_answer": w["baseline"]["answer"],
                "prod_top_doc": w["production"]["retrieved_doc_ids"][0] if w["production"]["retrieved_doc_ids"] else "",
                "prod_top_title": w["production"]["retrieved_titles"][0] if w["production"]["retrieved_titles"] else "",
                "prod_recall_at_5": w["production"]["retrieval"]["recall_at_5"],
                "prod_factuality": w["production"]["judge"]["factuality"],
                "prod_answer": w["production"]["answer"],
            }
            for w in win_cases[:5]
        ],
        "per_question": [
            {
                "question_id": t["question_id"],
                "primary_source": t["primary_source"],
                "sources": t["sources"],
                "question_type": t["question_type"],
                "question": t["question"],
                "expected_doc_ids": t["expected_doc_ids"],
                "base_r1": t["baseline"]["retrieval"]["recall_at_1"],
                "base_r5": t["baseline"]["retrieval"]["recall_at_5"],
                "base_mrr5": t["baseline"]["retrieval"]["mrr_at_5"],
                "base_fact": t["baseline"]["judge"]["factuality"],
                "base_faith": t["baseline"]["judge"]["faithfulness"],
                "base_cite_pct": round(100.0 * t["baseline"]["citations"]["grounding_score"], 1),
                "base_ms": t["baseline"]["timings"]["e2e_ms"],
                "prod_r1": t["production"]["retrieval"]["recall_at_1"],
                "prod_r5": t["production"]["retrieval"]["recall_at_5"],
                "prod_mrr5": t["production"]["retrieval"]["mrr_at_5"],
                "prod_fact": t["production"]["judge"]["factuality"],
                "prod_faith": t["production"]["judge"]["faithfulness"],
                "prod_cite_pct": round(100.0 * t["production"]["citations"]["grounding_score"], 1),
                "prod_ms": t["production"]["timings"]["e2e_ms"],
                "base_answer": t["baseline"]["answer"],
                "prod_answer": t["production"]["answer"],
                "gold_answer": t["gold_answer"],
                "base_top_title": t["baseline"]["retrieved_titles"][0] if t["baseline"]["retrieved_titles"] else "",
                "prod_top_title": t["production"]["retrieved_titles"][0] if t["production"]["retrieved_titles"] else "",
            }
            for t in ordered_traces
        ],
    }

    out_path = RESULTS_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print("\n================ FINAL BENCHMARK SUMMARY ================")
    for row in stages_summary:
        extra = ""
        if "factuality" in row:
            extra = (
                f" | Fact={row['factuality']:.3f} Faith={row['faithfulness']:.3f} "
                f"Cite={row['citation_grounding_pct']}% E2E p50={row['e2e_p50_ms']}ms p95={row['e2e_p95_ms']}ms"
            )
        print(
            f"{row['label']:38s} | R@1={row['recall_at_1']:.3f} R@3={row['recall_at_3']:.3f} "
            f"R@5={row['recall_at_5']:.3f} P@5={row['context_precision_at_5']:.3f} MRR@5={row['mrr_at_5']:.3f}{extra}"
        )
    print(f"\nWrote {out_path} and {traces_path}")


if __name__ == "__main__":
    main()
