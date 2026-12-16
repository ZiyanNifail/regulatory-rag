"""Ingestion CLI: `python -m app.ingest --topics "artificial intelligence" --days 120`."""
from __future__ import annotations

import argparse
import logging

from .config import get_settings
from .embeddings import build_embedder
from .pipeline import run_ingest
from .sources import DEFAULT_TOPICS, chunk_document, fetch_documents
from .store import build_store


def main() -> None:
    p = argparse.ArgumentParser(description="Index Federal Register rules and proposed rules.")
    p.add_argument("--topics", help="comma-separated search topics (default: built-in compliance topics)")
    p.add_argument("--days", type=int, default=120, help="look back this many days")
    p.add_argument("--max-docs", type=int, default=40, help="max documents per topic")
    p.add_argument("--types", default="RULE,PRORULE", help="RULE, PRORULE, NOTICE, PRESDOCU")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    topics = [t.strip() for t in args.topics.split(",")] if args.topics else DEFAULT_TOPICS
    s = get_settings()
    docs = fetch_documents(topics, args.days, args.max_docs, args.types.split(","))
    stats = run_ingest(docs, chunk_document, build_embedder(s), build_store(s, ("agency", "type", "year")))
    logging.info("done: %s", stats)


if __name__ == "__main__":
    main()
