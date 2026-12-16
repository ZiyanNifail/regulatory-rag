"""Ingestion pipeline: documents -> chunks -> embeddings -> vector store (idempotent upserts)."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .embeddings import Embedder
from .store import Chunk, VectorStore

log = logging.getLogger("ingest")


@dataclass
class Document:
    id: str
    title: str
    url: str
    text: str
    metadata: dict = field(default_factory=dict)


Chunker = Callable[[Document], list[Chunk]]


def run_ingest(documents: Iterable[Document], chunker: Chunker, embedder: Embedder,
               store: VectorStore, batch_size: int = 64) -> dict:
    store.ensure_schema(embedder.dim)
    n_docs = n_chunks = 0
    batch: list[Chunk] = []

    def flush() -> None:
        nonlocal n_chunks
        if batch:
            store.upsert(batch, embedder.embed_documents([c.text for c in batch]))
            n_chunks += len(batch)
            log.info("upserted %d chunks (%d total)", len(batch), n_chunks)
            batch.clear()

    for doc in documents:
        n_docs += 1
        for chunk in chunker(doc):
            batch.append(chunk)
            if len(batch) >= batch_size:
                flush()
    flush()
    return {"documents": n_docs, "chunks": n_chunks}
