"""Embedding clients.

`HttpEmbedder` speaks the OpenAI-compatible `/embeddings` wire format, which Voyage AI,
OpenAI, Google Gemini (OpenAI-compat endpoint), Mistral and most hosted providers accept.
`HashEmbedder` is a dependency-free fallback for tests and offline demos.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class HttpEmbedder:
    def __init__(self, base_url: str, api_key: str | None, model: str, dim: int,
                 dimensions: int | None = None, batch_size: int = 64,
                 transport: httpx.BaseTransport | None = None) -> None:
        if not api_key:
            raise ValueError("EMBED_API_KEY is required when EMBED_PROVIDER=http")
        self.dim = dim
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        # Voyage distinguishes queries from documents, which improves retrieval quality.
        self.send_input_type = "voyageai.com" in base_url
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
            transport=transport,
        )

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            body: dict = {"model": self.model, "input": batch}
            if self.dimensions:
                body["dimensions"] = self.dimensions
            if self.send_input_type:
                body["input_type"] = input_type
            resp = self._client.post("/embeddings", json=body)
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            vectors.extend(d["embedding"] for d in data)
        for v in vectors:
            if len(v) != self.dim:
                raise ValueError(f"Embedding has {len(v)} dims but EMBED_DIM={self.dim}; fix EMBED_DIM")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


class HashEmbedder:
    """Feature-hashed bag of words. Deterministic, free, and good enough for tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in _TOKEN.findall(text.lower()):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "hash":
        return HashEmbedder(settings.embed_dim)
    return HttpEmbedder(settings.embed_base_url, settings.embed_api_key, settings.embed_model,
                        settings.embed_dim, settings.embed_dimensions_param)
