"""Generate doc/architecture.excalidraw for Enterprise Search with RAG (EnterpriseRAG-Bench)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/Users/ritwika/projects/interview-prep/portfolio/scripts/excalidraw-render")

from excal import (
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_ORANGE,
    BG_VIOLET,
    BG_YELLOW,
    GRAY,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

ROOT = Path(__file__).resolve().parents[1]


def build() -> Diagram:
    d = Diagram()
    d.title(
        "Enterprise Search with RAG — Hybrid Retrieval, Reranking & Citation Verification",
        "EnterpriseRAG-Bench (Slack, Email, Jira, Confluence, Drive) · AWS Bedrock Titan V2 + Claude Haiku 4.5 + ONNX Cross-Encoder",
        x=40,
        y=20,
    )

    # Column 1: 5 Enterprise Data Sources (x=40..270)
    d.group(40, 120, 235, 455, "1. Enterprise Sources (260 Docs)", color=STROKE_BLUE)
    sources = [
        ("src_slack", 160, "Slack Channels\n#channels · speakers · threads", BG_BLUE, STROKE_BLUE),
        ("src_email", 240, "Email Threads (Gmail)\nFrom · To · Subject · Date", BG_YELLOW, STROKE_YELLOW),
        ("src_jira", 320, "Jira Tickets\nKey · Status · Priority · Impact", BG_ORANGE, STROKE_YELLOW),
        ("src_conf", 400, "Confluence Wikis\nPage Title · Heading Hierarchy", BG_GREEN, STROKE_GREEN),
        ("src_drive", 480, "Google Drive Specs\nDocument · Owner · Sections", BG_VIOLET, STROKE_VIOLET),
    ]
    for box_id, y, label, bg, stroke in sources:
        d.box(box_id, 58, y, 199, 64, label, bg=bg, stroke=stroke, size=13)

    # Column 2: Source-Aware Chunking (x=330..570)
    d.group(330, 120, 245, 455, "2. Source-Aware Ingestion", color=STROKE_GREEN)
    d.box(
        "chunker",
        350,
        175,
        205,
        155,
        "Source-Aware Chunker\nPreserves channel, headers,\nticket keys & page titles\non every chunk\n(~1050 chars)",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
        size=13,
    )
    d.box(
        "chunk_ablation",
        350,
        385,
        205,
        145,
        "Chunking Ablation\n• fixed-512 (no headers)\n• recursive-1024 (+title)\n• source-aware-metadata\nEvaluated on 60 queries",
        bg=BG_GRAY,
        stroke=GRAY,
        size=13,
        dashed=True,
    )

    # Column 3: Hybrid Vector + Sparse Index + RRF (x=630..920)
    d.group(630, 120, 295, 455, "3. Hybrid Retrieval (Qdrant Pattern)", color=STROKE_BLUE)
    d.box(
        "dense",
        650,
        162,
        255,
        104,
        "Dense Vector Index\nAWS Bedrock Titan Embed V2\n512-dim L2-normalized cosine\nSemantic paraphrases",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=13,
    )
    d.box(
        "bm25",
        650,
        292,
        255,
        104,
        "Sparse Lexical Index\nOkapi BM25 (k1=1.5, b=0.75)\nExact ticket keys, flags,\nmetrics & codenames",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
        size=13,
    )
    d.box(
        "rrf",
        650,
        428,
        255,
        118,
        "Reciprocal Rank Fusion\nscore = sum(1 / (60 + rank))\nSource filters + doc dedup\nReturns top-20 candidates",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=13,
    )

    # Column 4: Cross-Encoder Rerank + Cited Generation (x=980..1295)
    d.group(980, 120, 315, 455, "4. Rerank, Cite & Verify", color=STROKE_VIOLET)
    d.box(
        "rerank",
        1002,
        162,
        271,
        108,
        "Cross-Encoder Reranker\nfastembed ONNX\nXenova/ms-marco-MiniLM-L-6-v2\nRescores top-20 -> top-5",
        bg=BG_VIOLET,
        stroke=STROKE_VIOLET,
        size=13,
    )
    d.box(
        "gen",
        1002,
        298,
        271,
        112,
        "Citation-Enforced Generator\nAWS Bedrock Claude Haiku 4.5\nInline [dsid_...] tags required\nRefuses when unsupported",
        bg=BG_ORANGE,
        stroke=STROKE_YELLOW,
        size=13,
    )
    d.box(
        "verify",
        1002,
        438,
        271,
        108,
        "Deterministic Citation Check\nValidates every [dsid_...] tag\nChecks sentence coverage &\nlexical claim overlap",
        bg=BG_GREEN,
        stroke=STROKE_GREEN,
        size=13,
    )

    # Bottom Bar: Live Eval & Serving Runtime (y=615..735)
    d.group(40, 608, 1255, 126, "5. Live Serving & Benchmark Evaluation Harness", color=GRAY)
    d.box(
        "serving",
        62,
        646,
        590,
        72,
        "Live Search API (AWS Lambda + CloudFront + FastAPI)\nPre-embedded Titan V2 index · Live query embed + hybrid search + Bedrock Haiku 4.5",
        bg=BG_BLUE,
        stroke=STROKE_BLUE,
        size=13,
    )
    d.box(
        "eval",
        686,
        646,
        586,
        72,
        "EnterpriseRAG-Bench Eval Harness (60 Labeled Questions)\nRecall@1/3/5 · Context Precision@5 · MRR@5 · Claude Sonnet 4.6 Factuality Judge · p95/p99",
        bg=BG_YELLOW,
        stroke=STROKE_YELLOW,
        size=13,
    )

    # Clean orthogonal arrows (no box crossings, labels beside arrows)
    d.arrow(
        [(275, 252), (350, 252)],
        start="src_email",
        end="chunker",
        label="parse",
        label_at=(288, 228),
    )
    d.arrow(
        [(555, 214), (650, 214)],
        start="chunker",
        end="dense",
        label="embed",
        label_at=(576, 190),
    )
    d.arrow(
        [(555, 285), (602, 285), (602, 344), (650, 344)],
        start="chunker",
        end="bm25",
        label="tokenize",
        label_at=(562, 352),
    )
    d.arrow(
        [(905, 214), (945, 214), (945, 487), (905, 487)],
        start="dense",
        end="rrf",
        color=STROKE_BLUE,
    )
    d.arrow(
        [(777, 396), (777, 428)],
        start="bm25",
        end="rrf",
        color=STROKE_YELLOW,
    )
    d.arrow(
        [(905, 466), (958, 466), (958, 216), (1002, 216)],
        start="rrf",
        end="rerank",
        label="top-20",
        label_at=(930, 188),
        color=STROKE_VIOLET,
    )
    d.arrow(
        [(1137, 270), (1137, 298)],
        start="rerank",
        end="gen",
        label="top-5",
        label_at=(1146, 273),
    )
    d.arrow(
        [(1137, 410), (1137, 438)],
        start="gen",
        end="verify",
        label="check",
        label_at=(1146, 413),
    )
    d.arrow(
        [(1137, 546), (1137, 646)],
        start="verify",
        end="eval",
        label="traces",
        label_at=(1146, 580),
        dashed=True,
        color=GRAY,
    )
    d.arrow(
        [(356, 646), (356, 575)],
        start="serving",
        end="chunker",
        label="query",
        label_at=(366, 580),
        dashed=True,
        color=STROKE_BLUE,
    )

    return d


def main() -> None:
    doc_dir = ROOT / "doc"
    doc_dir.mkdir(parents=True, exist_ok=True)
    out = doc_dir / "architecture.excalidraw"
    build().save(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
