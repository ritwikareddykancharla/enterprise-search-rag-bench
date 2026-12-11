"""Cross-encoder reranking with ONNX `Xenova/ms-marco-MiniLM-L-6-v2` and slim Lambda rescorer."""

from __future__ import annotations

import math
from typing import Protocol

from enterprise_search.index import tokenize
from enterprise_search.models import RetrievedChunk

CROSS_ENCODER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Real ONNX cross-encoder reranker via fastembed (`Xenova/ms-marco-MiniLM-L-6-v2`)."""

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    @staticmethod
    def _focused_window(query: str, text: str, max_chars: int = 900) -> str:
        """Keep source header + best query-aligned window within MiniLM's 512-token budget."""
        if len(text) <= max_chars:
            return text
        header = ""
        body = text
        if text.startswith("[SOURCE:") and "\n" in text:
            header, body = text.split("\n", 1)
            header = header[:220] + "\n"
        budget = max(200, max_chars - len(header))
        if len(body) <= budget:
            return header + body
        q_terms = set(tokenize(query))
        if not q_terms:
            return header + body[:budget]
        best_start = 0
        best_hits = -1
        step = 180
        for start in range(0, max(1, len(body) - budget + 1), step):
            window = body[start : start + budget]
            hits = len(q_terms & set(tokenize(window)))
            if hits > best_hits:
                best_hits = hits
                best_start = start
        return header + body[best_start : best_start + budget]

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._load()
        passages = [self._focused_window(query, c.text, max_chars=900) for c in candidates]
        logits = list(model.rerank(query, passages))
        max_rrf = max((c.rrf_score or c.score or 1e-6) for c in candidates)

        # Rank-calibrated fusion of Cross-Encoder score + Hybrid RRF prior:
        # preserves exact enterprise identifier matches while letting the cross-encoder
        # promote the exact answer-bearing chunk inside long threads/tickets/specs.
        ce_order = sorted(range(len(candidates)), key=lambda i: float(logits[i]), reverse=True)
        ce_rank = {idx: r for r, idx in enumerate(ce_order, start=1)}
        rrf_k = 20.0

        scored: list[tuple[float, RetrievedChunk]] = []
        for idx, (logit, cand) in enumerate(zip(logits, candidates, strict=True)):
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit)))))
            rrf_norm = (cand.rrf_score or cand.score) / max_rrf if max_rrf > 0 else 0.0
            rank_blend = (1.0 / (rrf_k + ce_rank[idx])) + 0.85 * (1.0 / (rrf_k + idx + 1))
            # Normalize rank_blend to roughly [0, 1] and combine with calibrated CE probability
            max_rb = (1.0 / (rrf_k + 1.0)) + 0.85 * (1.0 / (rrf_k + 1.0))
            rb_norm = rank_blend / max_rb
            blended = 0.45 * prob + 0.35 * rb_norm + 0.20 * rrf_norm
            updated = cand.model_copy(
                update={
                    "rerank_score": round(blended, 5),
                    "score": round(blended, 5),
                }
            )
            scored.append((blended, updated))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[RetrievedChunk] = []
        for rank, (_, item) in enumerate(scored[:top_k], start=1):
            out.append(item.model_copy(update={"rank": rank}))
        return out


class LexicalCrossRescorer:
    """Zero-dependency pairwise rescorer for slim AWS Lambda / offline unit tests.

    Combines query-term coverage, exact bigram/phrase overlap, title & metadata match,
    and RRF prior when ONNXRuntime (`fastembed`) is not packaged in the runtime.
    """

    def __init__(self) -> None:
        self.model_name = "pairwise-lexical-metadata-rescorer-v1"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_toks = tokenize(query)
        q_set = set(q_toks)
        q_bigrams = set(zip(q_toks, q_toks[1:], strict=False)) if len(q_toks) >= 2 else set()
        max_rrf = max((c.rrf_score or c.score or 1e-6) for c in candidates)

        scored: list[tuple[float, RetrievedChunk]] = []
        for cand in candidates:
            doc_toks = tokenize(cand.text)
            doc_set = set(doc_toks)
            title_set = set(tokenize(cand.title))
            coverage = (len(q_set & doc_set) / len(q_set)) if q_set else 0.0
            title_hit = (len(q_set & title_set) / len(q_set)) if q_set else 0.0

            doc_bigrams = set(zip(doc_toks, doc_toks[1:], strict=False))
            bigram_hit = (len(q_bigrams & doc_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            rrf_norm = (cand.rrf_score or cand.score) / max_rrf if max_rrf > 0 else 0.0
            dense_prior = max(0.0, cand.dense_score or 0.0)

            combined = (
                0.38 * rrf_norm
                + 0.27 * coverage
                + 0.17 * bigram_hit
                + 0.10 * title_hit
                + 0.08 * dense_prior
            )
            updated = cand.model_copy(
                update={
                    "rerank_score": round(combined, 5),
                    "score": round(combined, 5),
                }
            )
            scored.append((combined, updated))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[RetrievedChunk] = []
        for rank, (_, item) in enumerate(scored[:top_k], start=1):
            out.append(item.model_copy(update={"rank": rank}))
        return out


def build_default_reranker(prefer_onnx: bool = True) -> Reranker:
    """Use ONNX CrossEncoderReranker when fastembed is installed, else LexicalCrossRescorer."""
    if prefer_onnx:
        try:
            import fastembed  # noqa: F401

            return CrossEncoderReranker()
        except ImportError:
            pass
    return LexicalCrossRescorer()
