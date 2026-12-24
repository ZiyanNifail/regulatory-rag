"""Ingestion command: `python -m app.ingest [--topics "quantum computing"] [--days 30]`.

Every run lists the documents of the last KEEP_DAYS days and reads in full those that are not indexed yet,
plus the last week again. So a run that failed, whether for one document or for a month, loses nothing.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterable
from datetime import date, timedelta

import httpx

from .config import get_settings
from .embeddings import Embedder, build_embedder
from .pipeline import run_ingest
from .sources import KEEP_DAYS, TOPICS, Sleep, chunk_document, fetch_documents, list_documents, new_client
from .store import PgStore

log = logging.getLogger("app.ingest")
REREAD_DAYS = 7


class RegisterStore(PgStore):
    def published(self) -> dict[str, str]:
        """The publication date of every indexed document."""
        return self._run(lambda cur: dict(cur.execute(
            f"select doc_id, max(metadata->>'published') from {self.table} group by doc_id").fetchall()))

    def vectors(self, texts: list[str]) -> dict[str, list[float]]:
        """The vectors of those texts that are indexed already."""
        return self._run(lambda cur: {text: json.loads(vector) for text, vector in cur.execute(
            f"select distinct on (content) content, embedding::text from {self.table} where content = any(%s)", (texts,))})


class ReusingEmbedder:
    """The pipeline embeds a passage again when anything about it changed. Its vector depends on the text alone."""

    def __init__(self, embedder: Embedder, store) -> None:
        self.dim, self.reused = embedder.dim, 0
        self._embedder, self._store = embedder, store

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._store.vectors(texts) if texts else {}
        self.reused += sum(text in vectors for text in texts)
        new = [text for text in dict.fromkeys(texts) if text not in vectors]
        if new:
            vectors |= zip(new, self._embedder.embed(new), strict=True)
        return [vectors[text] for text in texts]


def _to_read(listed: list[dict], published: dict[str, str]) -> list[dict]:
    if not published:
        return listed
    since = (date.fromisoformat(max(published.values())) - timedelta(days=REREAD_DAYS)).isoformat()
    return [d for d in listed if d["document_number"] not in published or d["publication_date"] >= since]


def update_index(store, embedder: Embedder, client: httpx.Client, *, topics: Iterable[str] = tuple(TOPICS),
                 days: int | None = None, today: date | None = None, sleep: Sleep = time.sleep) -> dict:
    today, topics = today or date.today(), list(topics)
    published = store.published()
    # The built-in topics are always searched, because all topics of a document decide which chunks are kept.
    searched = dict.fromkeys([*TOPICS, *topics])
    listed = [d for d in list_documents(searched, today - timedelta(days=days or KEEP_DAYS), client, sleep)
              if set(topics) & set(d["topics"])]
    if not listed:
        raise RuntimeError("The search returned no documents for any topic, so nothing was changed.")
    wanted = listed if days else _to_read(listed, published)
    failed: list[str] = []
    stats = {"documents": 0, "chunks": 0, "embedded": 0, "deleted": 0}
    reusing = ReusingEmbedder(embedder, store)
    if wanted:
        stats = run_ingest(fetch_documents(wanted, client, failed, sleep), chunk_document, reusing, store, prune=False)
        stats["embedded"] -= reusing.reused
    oldest = (today - timedelta(days=KEEP_DAYS)).isoformat()
    expired = {doc_id for doc_id, day in published.items() if day < oldest}
    if expired:
        store.delete_documents(expired)
    return stats | {"reused": reusing.reused, "aged_out": len(expired), "failed": failed}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Index Federal Register rules and proposed rules.")
    p.add_argument("--topics", help="comma-separated search topics (default: the built-in compliance topics)")
    p.add_argument("--days", type=int, choices=range(1, KEEP_DAYS + 1), metavar=f"1-{KEEP_DAYS}",
                   help="read everything from this many days again (default: new documents and the last week)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    topics = [t.strip().lower() for t in args.topics.split(",") if t.strip()] if args.topics else tuple(TOPICS)
    s = get_settings()
    with RegisterStore(s.database_url, "federal_register_chunks") as store, new_client() as client:
        stats = update_index(store, build_embedder(s), client, topics=topics, days=args.days)
    log.info("done: %s", stats)
    if stats["failed"]:
        raise SystemExit(f"{len(stats['failed'])} documents could not be read and will be tried again on the next run: "
                         f"{', '.join(stats['failed'])}")


if __name__ == "__main__":
    main()
