"""Embedding clients for AWS Bedrock Amazon Titan Embed Text V2 and offline test fallback."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Protocol

import boto3

TITAN_EMBED_MODEL_ID = "amazon.titan-embed-text-v2:0"
DEFAULT_EMBED_DIM = 512


class Embedder(Protocol):
    model_id: str
    dimensions: int

    def embed_text(self, text: str) -> list[float]: ...
    def embed_batch(self, texts: list[str], max_workers: int = 8) -> list[list[float]]: ...


class TitanEmbedder:
    """Live AWS Bedrock Amazon Titan Embed Text V2 embedder."""

    def __init__(
        self,
        model_id: str = TITAN_EMBED_MODEL_ID,
        dimensions: int = DEFAULT_EMBED_DIM,
        region_name: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.dimensions = dimensions
        self.region_name = region_name or os.getenv("AWS_REGION", "us-west-2")
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def embed_text(self, text: str, retries: int = 5) -> list[float]:
        # Titan V2 accepts up to 8,192 tokens (~28k chars); truncate safely for chunk inputs
        clean = (text or "").strip()[:16000]
        if not clean:
            return [0.0] * self.dimensions
        payload = json.dumps(
            {
                "inputText": clean,
                "dimensions": self.dimensions,
                "normalize": True,
            }
        )
        for attempt in range(retries):
            try:
                resp = self.client.invoke_model(
                    modelId=self.model_id,
                    body=payload,
                    contentType="application/json",
                    accept="application/json",
                )
                body = json.loads(resp["body"].read())
                return [float(x) for x in body["embedding"]]
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(0.5 * (2**attempt))
        return [0.0] * self.dimensions

    def embed_batch(self, texts: list[str], max_workers: int = 8) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float] | None] = [None] * len(texts)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(self.embed_text, t): idx for idx, t in enumerate(texts)}
            for fut in as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
        return [r if r is not None else [0.0] * self.dimensions for r in results]


class DeterministicHashEmbedder:
    """Fast deterministic bag-of-trigrams + token hash embedder for offline unit tests only."""

    def __init__(self, dimensions: int = 128) -> None:
        self.model_id = "offline-deterministic-hash-v1"
        self.dimensions = dimensions

    def embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9_.-]+", (text or "").lower())
        if not tokens:
            return vec
        for tok in tokens:
            h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.dimensions
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] += sign
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    tri = tok[i : i + 3]
                    th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=8).hexdigest(), 16)
                    vec[th % self.dimensions] += 0.35 if (th >> 16) & 1 else -0.35
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_batch(self, texts: list[str], max_workers: int = 1) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


def load_or_compute_embeddings(
    chunks: list,
    embedder: Embedder,
    cache_path: str | Path,
    max_workers: int = 8,
) -> list[list[float]]:
    """Compute Titan V2 embeddings with persistent JSON cache keyed by chunk_id + text hash."""
    path = Path(cache_path)
    cache: dict[str, list[float]] = {}
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        cache = raw.get("vectors", {})

    keys: list[str] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for idx, ch in enumerate(chunks):
        digest = hashlib.sha1(ch.text.encode("utf-8")).hexdigest()[:12]
        key = f"{ch.chunk_id}::{digest}"
        keys.append(key)
        if key not in cache:
            missing_indices.append(idx)
            missing_texts.append(ch.text)

    if missing_texts:
        computed = embedder.embed_batch(missing_texts, max_workers=max_workers)
        for idx, vec in zip(missing_indices, computed, strict=True):
            # Round to 5 decimal places for compact Lambda/git bundle without losing cosine precision
            cache[keys[idx]] = [round(v, 5) for v in vec]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model_id": embedder.model_id,
                    "dimensions": embedder.dimensions,
                    "count": len(keys),
                    "vectors": {k: cache[k] for k in keys},
                }
            ),
            encoding="utf-8",
        )

    return [cache[k] for k in keys]
