"""Ingestion: documents -> chunks -> embeddings -> store. Shared file: identical in all five RAG repos."""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from .embeddings import Embedder
from .store import Chunk, Store

log = logging.getLogger("app.ingest")


@dataclass
class Document:
    id: str
    title: str
    url: str
    text: str
    metadata: dict = field(default_factory=dict)


Chunker = Callable[[Document], list[Chunk]]


def run_ingest(documents: Iterable[Document], chunker: Chunker, embedder: Embedder, store: Store, *,
               prune: bool, batch_docs: int = 40) -> dict:
    """Index documents. Only new or changed chunks are embedded, chunks that vanished from a document are
    deleted, and finished batches stay saved if a later one fails, so a rerun carries on from there.

    With `prune`, documents that were not fetched are removed. Use it only when `documents` is the whole
    collection. A fetch that would remove more than half of the index is treated as a fault at the source.
    """
    stats = {"documents": 0, "chunks": 0, "embedded": 0, "deleted": 0}
    seen: set[str] = set()
    batch: list[tuple[str, list[Chunk]]] = []

    def flush() -> None:
        if not batch:
            return
        known = store.content_hashes([doc_id for doc_id, _ in batch])
        if known == {c.id: c.content_hash for _, chunks in batch for c in chunks}:  # nothing new, changed or gone
            stats["chunks"] += len(known)
            batch.clear()
            return
        changed = [c for _, chunks in batch for c in chunks if known.get(c.id) != c.content_hash]
        vectors = dict(zip((c.id for c in changed), embedder.embed([c.text for c in changed]), strict=True))
        for doc_id, chunks in batch:
            stats["deleted"] += store.replace_document(doc_id, chunks, vectors)
            stats["chunks"] += len(chunks)
        stats["embedded"] += len(changed)
        log.info("%d documents, %d chunks, %d embedded", stats["documents"], stats["chunks"], stats["embedded"])
        batch.clear()

    for doc in documents:
        if doc.id in seen:
            continue
        chunks = chunker(doc)
        if not chunks:
            log.warning("no text to index in %s", doc.id)
            continue
        seen.add(doc.id)
        stats["documents"] += 1
        batch.append((doc.id, chunks))
        if len(batch) >= batch_docs:
            flush()
    flush()

    if not seen:
        raise RuntimeError("The source returned no documents, so nothing was indexed or removed.")
    if prune:
        existing = store.document_ids()
        missing = existing - seen
        if len(missing) > len(existing) / 2:
            raise RuntimeError(f"The source returned {len(seen)} documents; refusing to remove {len(missing)} "
                               f"of {len(existing)} from the index.")
        if missing:
            stats["deleted"] += store.delete_documents(missing)
    return stats
