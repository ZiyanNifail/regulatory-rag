"""Embedding clients. Shared file: identical in all five RAG repos.

`HttpEmbedder` speaks the OpenAI-compatible `/embeddings` format, which Cloudflare Workers AI accepts.
The Worker embeds questions with the same model, so both sides must use the same one.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from .config import EMBED_DIM, EMBED_MODEL, Settings
from .http import request_with_retry

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HttpEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, dim: int, batch_size: int = 32,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.dim, self.model, self.batch_size = dim, model, batch_size
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=60, transport=transport,
                                    headers={"Authorization": f"Bearer {api_key}"})

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            resp = request_with_retry(self._client, "POST", "/embeddings", json={"model": self.model, "input": batch})
            if resp.is_error:
                raise RuntimeError(f"Embedding request failed with HTTP {resp.status_code}: {resp.text[:300]}")
            rows = sorted(resp.json()["data"], key=lambda d: d["index"])
            if len(rows) != len(batch):
                raise ValueError(f"Asked for {len(batch)} embeddings and got {len(rows)}")
            vectors.extend(d["embedding"] for d in rows)
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"The embedding model returned {len(v)} dimensions, expected {self.dim}")
        return vectors


class HashEmbedder:
    """Feature-hashed bag of words for tests. Its rankings say nothing about real relevance."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]


def build_embedder(settings: Settings) -> Embedder:
    return HttpEmbedder(settings.embed_base_url, settings.embed_api_key, EMBED_MODEL, EMBED_DIM)
