# Enterprise Search with RAG (`EnterpriseRAG-Bench`)

**Live Interactive Demo:** [https://d1u04x8l0d8t3e.cloudfront.net/](https://d1u04x8l0d8t3e.cloudfront.net/)

Company knowledge rarely lives in one clean wiki. A single launch decision starts in a Slack channel, gets negotiated over Email, breaks in a Jira ticket, and lands in a Google Drive checklist.

Standard vector search strips away that structure and slices messages mid-sentence. This project builds and evaluates a multi-source enterprise search pipeline on real data from [`onyx-dot-app/EnterpriseRAG-Bench`](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) across **Slack, Email, Jira, Confluence, and Google Drive**.

![Enterprise Search RAG Architecture](doc/architecture.svg)

---

## Why Basic Vector Search Fails on Company Data

Two real questions from the 60-question benchmark run on live AWS Bedrock show where naive fixed-window vector RAG breaks:

1. **Missing document headers (`qst_0008`, Google Drive):**
   - *Query:* "In the internal shiproom runner notes, what is the target time-to-recover threshold for a verified rollback in staging?"
   - *Naive baseline (`fixed-512` + vector only):* Drops the Drive document title `"Shiproom runner: personal prep log and sticky notes"`, retrieves an unrelated Cascade Financial customer rollback escalation, and answers that no threshold is mentioned (**Recall@5: 0.00, Factuality: 0.00**).
   - *Production pipeline:* Preserves the Drive header, fuses BM25 + Titan V2 via RRF, reranks the top passages, and returns **less than 10 minutes** with a verified citation `[dsid_5fc2dba9f6ac4af2b49b4f546a4298d0]` (**Recall@5: 1.00, Factuality: 1.00**).

2. **Mid-word slicing (`qst_0451`, Slack):**
   - *Query:* "In the team chat about posting jokes when an AI makes things up in production, what tagging requirement did someone propose for the memes?"
   - *Naive baseline (`fixed-512`):* Cuts Ava Chen's Slack turn mid-word right through *model version*, so the model reports `"Ava Chen proposed that memes be tagged with 'mode' (the message was cut off)"` (**Factuality: 0.50**).
   - *Production pipeline:* Splits Slack threads on speaker turns and returns that Ava Chen proposed tagging memes with **model version** `[dsid_c91a34ed8dcb44aeacf7713c5aab8dea]` (**Factuality: 1.00**).

---

## How the Pipeline Works

1. **Source-Aware Chunking** (`src/enterprise_search/ingestion.py`): Parses each enterprise tool natively instead of cutting on raw character counts.
   - Compares `fixed-512` (no headers), `recursive-1024` (+title), and `source-aware-metadata`.
   - Stamps `#channel`, Email `From/To/Subject/Date`, Jira ticket key/status, Confluence page headings, and Drive titles onto every chunk.
2. **Hybrid Dense + Sparse Retrieval** (`src/enterprise_search/index.py`): Combines semantic similarity with exact identifier matching.
   - Dense branch: AWS Bedrock `amazon.titan-embed-text-v2:0` (512-dim, L2-normalized cosine).
   - Sparse branch: Okapi BM25 (`k1=1.5, b=0.75`, 4.4 ms p50) with a tokenizer that preserves ticket keys and dotted metric names.
   - Fusion: Reciprocal Rank Fusion (`k=60`) with per-source filtering (`slack`, `email`, `jira`, `confluence`, `drive`) — evaluated in-memory here, with a Qdrant dense+sparse schema and Docker Compose setup included for scale.
3. **Cross-Encoder Reranking** (`src/enterprise_search/reranker.py`): Rescores fused candidates to surface the exact answer-bearing paragraph.
   - Offline benchmark uses `fastembed` ONNX (`Xenova/ms-marco-MiniLM-L-6-v2`) over top-15 candidates using query-aligned 900-char windows blended with the RRF rank prior.
   - Live serverless API uses a zero-dependency pairwise lexical-metadata rescorer (`pairwise-lexical-metadata-rescorer-v1`) to avoid CPU ONNX cold starts.
4. **Citation-Enforced Generation & Verification** (`src/enterprise_search/generator.py`): Grounded answers with deterministic post-checks.
   - AWS Bedrock `us.anthropic.claude-haiku-4-5-20251001-v1:0` enforces inline `[dsid_...]` tags on every factual claim.
   - Deterministic verifier checks every cited ID against the retrieved top-5 set, sentence citation coverage, and lexical claim overlap.

---

## Before vs. After Results (60 Real `EnterpriseRAG-Bench` Questions)

All numbers below come from live AWS Bedrock runs (`us-west-2`) over **260 EnterpriseRAG-Bench documents** (52 per source across Slack, Email, Jira, Confluence, Drive — see `bench/data/manifest.json`) and **60 labeled questions** (10 per single source + 10 cross-source), graded live by `us.anthropic.claude-sonnet-4-6`.

### 1. Retrieval Progression (60 Queries)

| Pipeline Stage | Chunker | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR@5 | Retrieval p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Naive Baseline (Vector Only)** | `fixed-512` | 77.5% | 93.8% | 95.0% | 90.3% | 93.3% | 334 / 360 ms |
| **BM25-Only** | `source-aware-metadata` | 79.2% | **95.8%** | 97.9% | 94.2% | 94.6% | **4 / 10 ms** |
| **Vector-Only (Titan V2)** | `source-aware-metadata` | 76.7% | 90.8% | 97.5% | 90.3% | 91.7% | 333 / 360 ms |
| **Hybrid RRF (Titan V2 + BM25, k=60)** | `source-aware-metadata` | **82.5%** | 94.2% | **98.3%** | **95.6%** | **95.8%** | 336 / 362 ms |
| **Hybrid RRF + Cross-Encoder Rerank** | `source-aware-metadata` | 79.2% | 88.8% | 91.7% | 89.7% | 93.3% | 1,252 / 2,309 ms |

### 2. End-to-End Answer Quality (Live Bedrock Haiku 4.5 + Sonnet 4.6 Judge)

| Arm | Factuality | Faithfulness | Citation Grounding | Valid Citation Rate | E2E p50 / p95 |
|---|---:|---:|---:|---:|---:|
| **Naive Baseline (Fixed-512 + Vector, Uncited)** | 71.4% | 92.8% | 0.0% *(not asked to cite)* | 0.0% | 2,689 / 3,928 ms |
| **Production Pipeline (Hybrid + Rerank + Cited)** | **76.2%** (+4.8 pp) | **97.5%** (+4.7 pp) | **85.3%** | **100.0%** | 4,619 / 6,621 ms |

### 3. Source-by-Source Breakdown (Baseline vs. Production)

| Enterprise Source | Queries | Recall@1 (Base → Prod) | Recall@5 (Base → Prod) | Factuality (Base → Prod) | Faithfulness (Base → Prod) | Citation Grounding |
|---|---:|---:|---:|---:|---:|---:|
| **Google Drive** | 10 | 70.0% → **100.0%** | 90.0% → **100.0%** | 63.2% → **75.5%** (+12.3 pp) | 98.5% → **100.0%** | 91.4% |
| **Multi-Source (Cross-Tool)** | 10 | 45.0% → 45.0% | 80.0% → 80.0% | 59.2% → **69.7%** (+10.5 pp) | 82.7% → **93.0%** | 80.3% |
| **Email (Gmail)** | 10 | 90.0% → 90.0% | 100.0% → 90.0% | 82.8% → **87.5%** (+4.7 pp) | 99.0% → **100.0%** | 86.9% |
| **Jira** | 10 | 100.0% → 90.0% | 100.0% → 100.0% | 80.4% → **83.8%** (+3.4 pp) | 96.0% → **100.0%** | 88.0% |
| **Slack** | 10 | 80.0% → **90.0%** | 100.0% → 90.0% | 75.0% → **77.4%** (+2.4 pp) | 93.5% → **99.0%** | 84.2% |
| **Confluence** | 10 | 80.0% → 60.0% | 100.0% → 90.0% | 67.5% → 63.3% (-4.2 pp) | 87.0% → **93.0%** | 80.7% |

### 4. Chunking Strategy Ablation (60 Queries, Live Titan V2)

| Chunking Strategy | Total Chunks | Avg Chars | Vector R@5 | Hybrid RRF R@5 | Hybrid RRF MRR@5 | Hybrid + Rerank MRR@5 |
|---|---:|---:|---:|---:|---:|---:|
| `fixed-512` | 3,602 | 501.1 | 95.0% | **100.0%** | 95.4% | 92.8% |
| `recursive-1024` | 2,511 | 853.3 | 96.7% | 98.3% | **95.8%** | **94.5%** |
| `source-aware-metadata` | 2,476 | 946.6 | **97.5%** | 98.3% | **95.8%** | 93.3% |

---

## Trade-Offs & Limits

- **Chunk density vs. document recall:** The full production pipeline lifts answer factuality from 71.4% to 76.2%, while doc-level Recall@5 drops below Hybrid RRF (91.7% vs. 98.3%), BM25-only (97.9%), and the naive baseline (95.0%). Allowing up to 3 chunks from the same document gives Haiku 4.5 complete thread context on Email and Jira, but displaces distinct docs on Slack, Email, and Confluence (each drops 100% → 90% Recall@5; Confluence factuality dips -4.2 pp and semantic queries dip 68.1% → 58.6%). Expanding generation context to top-8 chunks would likely recover multi-doc recall (not yet tested).
- **CPU cross-encoder latency:** Scoring top-15 passages with `ms-marco-MiniLM-L-6-v2` on CPU adds ~0.9 s at p50 (336 ms → 1,252 ms) and ~1.9 s at p95 (362 ms → 2,309 ms), while cited generation adds roughly another second at p50. The live serverless API avoids the CPU ONNX bottleneck by running `pairwise-lexical-metadata-rescorer-v1` on pre-embedded vectors; GPU inference or Bedrock Rerank would remove the gap at scale.
- **Corpus scale & permissions:** This benchmark indexes 260 real EnterpriseRAG-Bench documents so embeddings and traces remain reproducible. Scaling to 500,000+ records requires Qdrant HNSW + sparse inverted indexes and pre-retrieval ACL filtering for private Slack channels and Drive shares.

---

## Quick Start

### 1. Run Offline Tests (No AWS Credentials Required)

```bash
uv sync
uv run ruff check src tests bench
OFFLINE_TEST_MODE=1 uv run pytest -v
```

### 2. Re-Run the Live AWS Bedrock Benchmark

```bash
eval "$(aws configure export-credentials --profile <your-profile> --format env)"
export AWS_REGION=us-west-2
uv run python bench/run_benchmark.py
```

### 3. Run Locally or with Qdrant Docker Compose

```bash
# Local FastAPI server (offline test mode or live Bedrock)
OFFLINE_TEST_MODE=1 uv run uvicorn enterprise_search.api:create_app --factory --port 8000

# Full Docker Compose stack with Qdrant + API
docker compose up --build
```

---

## Repository Structure

```text
enterprise-search-rag-bench/
├── src/enterprise_search/
│   ├── models.py           # Pydantic v2 domain & API schemas
│   ├── ingestion.py        # 3 chunkers: fixed-512, recursive-1024, source-aware-metadata
│   ├── embeddings.py       # Live AWS Bedrock Titan Embed V2 + disk cache
│   ├── index.py            # Dense cosine + Okapi BM25 + RRF (k=60) + Qdrant schema
│   ├── reranker.py         # ONNX ms-marco-MiniLM-L-6-v2 + slim pairwise rescorer
│   ├── generator.py        # Live Bedrock Claude Haiku 4.5 + deterministic citation verifier
│   ├── baseline.py         # Naive fixed-512 vector baseline
│   ├── pipeline.py         # Production hybrid + rerank + citation pipeline
│   ├── api.py              # FastAPI local & Docker server
│   └── lambda_handler.py   # Slim serverless Function URL handler
├── bench/
│   ├── fetch_erag_data.py  # Reproducible EnterpriseRAG-Bench downloader
│   ├── run_benchmark.py    # 60-question live AWS Bedrock eval & Sonnet 4.6 judge
│   ├── data/               # 260 real docs + 60 labeled questions + manifest
│   └── results/            # results.json + live_erag_traces.jsonl
├── doc/                    # Excalidraw generator + architecture.svg
├── ui/                     # Static frontend + live workbench
├── scripts/                # AWS deployment automation
└── tests/                  # 18 offline unit & API tests
```

## License

MIT — Benchmark corpus & questions sourced from [`onyx-dot-app/EnterpriseRAG-Bench`](https://github.com/onyx-dot-app/EnterpriseRAG-Bench).
