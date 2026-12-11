"""Citation-enforced AWS Bedrock generation (`claude-haiku-4-5`) and deterministic grounding verifier."""

from __future__ import annotations

import os
import re
import time
from typing import Protocol

import boto3

from enterprise_search.index import tokenize
from enterprise_search.models import CitationCheck, RetrievedChunk

CLAUDE_HAIKU_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
CLAUDE_SONNET_JUDGE_MODEL_ID = "us.anthropic.claude-sonnet-4-6"

CITATION_RE = re.compile(r"\[(dsid_[a-zA-Z0-9]+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

CITED_SYSTEM_PROMPT = """You are an enterprise search assistant for Redwood Inference.
Answer the user's question using ONLY the provided enterprise context chunks (Slack, Email, Jira, Confluence, Google Drive).

STRICT GROUNDING RULES:
1. Every factual sentence or bullet MUST include an inline citation tag using the exact document ID in brackets right before the period, e.g. [dsid_8e838ab6a98f4cbcb672d41f210ff89c].
2. Only cite document IDs that appear verbatim in the retrieved context below. Never invent or alter a document ID.
3. Include ALL relevant specifics from the retrieved chunks: exact numbers, thresholds, SLA windows, ticket keys, dates, names, root causes, and final agreed decisions.
4. If the retrieved sources conflict or show an updated decision across messages, state both facts clearly with timestamps/sources and cite each document ID.
5. Only reply "Insufficient evidence in retrieved enterprise sources." if NONE of the retrieved chunks contain information relevant to answering the question."""

BASELINE_SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question concisely based on the context provided."""


class AnswerGenerator(Protocol):
    model_id: str

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        enforce_citations: bool = True,
    ) -> str: ...


def format_context_block(chunks: list[RetrievedChunk], include_doc_id_headers: bool = True) -> str:
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        if include_doc_id_headers:
            blocks.append(
                f"--- CONTEXT {idx} | DOC_ID: [{ch.doc_id}] | SOURCE: {ch.source.upper()} | TITLE: {ch.title} ---\n"
                f"{ch.text[:1800]}"
            )
        else:
            blocks.append(f"Passage {idx}:\n{ch.text[:1400]}")
    return "\n\n".join(blocks)


class BedrockGenerator:
    """Live AWS Bedrock generator using `us.anthropic.claude-haiku-4-5-20251001-v1:0`."""

    def __init__(
        self,
        model_id: str = CLAUDE_HAIKU_MODEL_ID,
        region_name: str | None = None,
        max_tokens: int = 600,
    ) -> None:
        self.model_id = model_id
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self.max_tokens = max_tokens
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        enforce_citations: bool = True,
        retries: int = 5,
    ) -> str:
        if not chunks:
            return "Insufficient evidence in retrieved enterprise sources."
        system_prompt = CITED_SYSTEM_PROMPT if enforce_citations else BASELINE_SYSTEM_PROMPT
        ctx = format_context_block(chunks, include_doc_id_headers=enforce_citations)
        user_prompt = f"Question:\n{query}\n\nRetrieved Enterprise Context:\n{ctx}"

        for attempt in range(retries):
            try:
                resp = self.client.converse(
                    modelId=self.model_id,
                    system=[{"text": system_prompt}],
                    messages=[{"role": "user", "content": [{"text": user_prompt}]}],
                    inferenceConfig={
                        "maxTokens": self.max_tokens,
                        "temperature": 0.0,
                    },
                )
                blocks = resp["output"]["message"]["content"]
                text = "".join(b.get("text", "") for b in blocks).strip()
                return text or "Insufficient evidence in retrieved enterprise sources."
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(0.8 * (2**attempt))
        return "Insufficient evidence in retrieved enterprise sources."


class ExtractiveTestGenerator:
    """Deterministic extractive generator for offline unit tests (never used in live benchmarks)."""

    def __init__(self) -> None:
        self.model_id = "offline-extractive-test-v1"

    def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        enforce_citations: bool = True,
    ) -> str:
        if not chunks:
            return "Insufficient evidence in retrieved enterprise sources."
        top = chunks[0]
        lead = top.snippet.replace("\n", " ").strip()[:240]
        if enforce_citations:
            return f"According to {top.title}, {lead} [{top.doc_id}]."
        return f"Based on the retrieved context, {lead}"


def verify_citations(answer: str, retrieved_chunks: list[RetrievedChunk]) -> CitationCheck:
    """Deterministically verify inline `[dsid_...]` citations against retrieved chunks.

    Checks:
      1. Every cited `[dsid_...]` exists in `retrieved_chunks` (0 hallucinated IDs).
      2. Fraction of factual sentences that include at least one valid citation.
      3. Token overlap grounding between each cited sentence and its referenced chunk(s).
    """
    retrieved_map: dict[str, str] = {}
    for ch in retrieved_chunks:
        retrieved_map[ch.doc_id] = retrieved_map.get(ch.doc_id, "") + "\n" + ch.text

    raw_cited = CITATION_RE.findall(answer or "")
    unique_cited: list[str] = []
    for cid in raw_cited:
        if cid not in unique_cited:
            unique_cited.append(cid)

    valid_ids = [cid for cid in unique_cited if cid in retrieved_map]
    invalid_ids = [cid for cid in unique_cited if cid not in retrieved_map]

    # Normalize period-before-citation ("sentence. [dsid_x]") so citations stay attached to their sentence
    normalized_answer = re.sub(
        r"([.!?])\s+(\[(?:dsid_[a-zA-Z0-9]+)\](?:\s*\[(?:dsid_[a-zA-Z0-9]+)\])*)\.?",
        r" \2\1",
        (answer or "").strip(),
    )

    # Split into factual sentences (ignore tiny headers/blank lines)
    raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(normalized_answer) if len(s.strip()) >= 18]
    if not raw_sentences and normalized_answer:
        raw_sentences = [normalized_answer]

    # Refusal with no fabricated citations counts as grounded refusal
    is_refusal = "insufficient evidence" in (answer or "").lower()

    cited_sentences = 0
    supported_citations = 0
    for sent in raw_sentences:
        cids = [c for c in CITATION_RE.findall(sent) if c in retrieved_map]
        if not cids:
            continue
        cited_sentences += 1
        sent_tokens = set(tokenize(CITATION_RE.sub("", sent)))
        if not sent_tokens:
            supported_citations += 1
            continue
        combined_src_tokens: set[str] = set()
        for cid in cids:
            combined_src_tokens.update(tokenize(retrieved_map[cid]))
        overlap = len(sent_tokens & combined_src_tokens) / max(1, min(len(sent_tokens), 12))
        if overlap >= 0.25:
            supported_citations += 1

    total_sentences = len(raw_sentences)
    if unique_cited:
        citation_precision = len(valid_ids) / len(unique_cited)
    else:
        citation_precision = 1.0 if is_refusal else 0.0

    sentence_coverage = (cited_sentences / total_sentences) if total_sentences > 0 else 0.0
    if is_refusal and not invalid_ids:
        grounding_score = 1.0
    elif total_sentences == 0 or not valid_ids:
        grounding_score = 0.0
    else:
        support_ratio = supported_citations / max(1, cited_sentences)
        grounding_score = citation_precision * (0.5 * sentence_coverage + 0.5 * support_ratio)

    all_valid = (len(invalid_ids) == 0) and (len(valid_ids) > 0 or is_refusal)

    return CitationCheck(
        cited_doc_ids=unique_cited,
        valid_cited_doc_ids=valid_ids,
        invalid_cited_doc_ids=invalid_ids,
        total_sentences=total_sentences,
        cited_sentences=cited_sentences,
        supported_citations=supported_citations,
        citation_precision=round(citation_precision, 4),
        sentence_citation_coverage=round(sentence_coverage, 4),
        grounding_score=round(grounding_score, 4),
        all_citations_valid=all_valid,
    )
