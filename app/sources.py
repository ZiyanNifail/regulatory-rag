"""US Federal Register source (https://www.federalregister.gov/developers/documentation/api/v1).

No API key is required. Federal Register documents are US government works and are not
subject to copyright; republishers may not use official NARA/OFR logos or seals. The
FederalRegister.gov text is not the official legal edition, so verify against govinfo.gov
before relying on it.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator
from datetime import date, timedelta

import httpx

from .chunking import clean, split_text
from .pipeline import Document
from .store import Chunk

log = logging.getLogger(__name__)
API = "https://www.federalregister.gov/api/v1/documents.json"
FIELDS = ["title", "abstract", "action", "agencies", "document_number", "html_url", "publication_date",
          "raw_text_url", "type", "effective_on", "docket_ids"]
TYPES = {"RULE": "Rule", "PRORULE": "Proposed Rule", "NOTICE": "Notice", "PRESDOCU": "Presidential Document"}
DEFAULT_TOPICS = ["artificial intelligence", "cybersecurity incident reporting", "consumer data privacy",
                  "anti-money laundering", "export controls semiconductors", "climate disclosure"]
MAX_TEXT_CHARS = 60_000


def _agency_names(agencies) -> list[str]:
    names = []
    for a in agencies or []:
        name = a.get("name") or a.get("raw_name") if isinstance(a, dict) else str(a)
        if name:
            names.append(name)
    return names


def search_documents(topic: str, since: date, client: httpx.Client, types: Iterable[str] = ("RULE", "PRORULE"),
                     max_docs: int = 50) -> Iterator[dict]:
    params: list[tuple[str, str]] = [("conditions[term]", topic), ("order", "newest"),
                                     ("per_page", str(min(max_docs, 100))),
                                     ("conditions[publication_date][gte]", since.isoformat())]
    params += [("conditions[type][]", t) for t in types]
    params += [("fields[]", f) for f in FIELDS]
    url: str | None = API
    seen = 0
    while url and seen < max_docs:
        resp = client.get(url, params=params if url == API else None)
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.get("results", []):
            if seen >= max_docs:
                return
            seen += 1
            yield item
        url = payload.get("next_page_url")


def to_document(item: dict, topic: str, client: httpx.Client) -> Document:
    text = ""
    if item.get("raw_text_url"):
        try:
            resp = client.get(item["raw_text_url"])
            resp.raise_for_status()
            text = clean(resp.text)[:MAX_TEXT_CHARS]
        except httpx.HTTPError as err:
            log.warning("full text unavailable for %s: %s", item.get("document_number"), err)
    if not text:
        text = clean(item.get("abstract") or "")
    agencies = _agency_names(item.get("agencies"))
    doc_type = item.get("type") or ""
    return Document(
        id=item["document_number"],
        title=item.get("title") or item["document_number"],
        url=item.get("html_url") or f"https://www.federalregister.gov/d/{item['document_number']}",
        text=text,
        metadata={
            "document_number": item["document_number"],
            "agency": agencies[0] if agencies else "Unknown agency",
            "agencies": agencies,
            "type": TYPES.get(doc_type, doc_type),
            "action": item.get("action") or "",
            "published": item.get("publication_date") or "",
            "effective_on": item.get("effective_on") or "",
            "abstract": clean(item.get("abstract") or ""),
            "topic": topic,
        },
    )


def fetch_documents(topics: Iterable[str], days: int = 120, max_docs: int = 40,
                    types: Iterable[str] = ("RULE", "PRORULE"), client: httpx.Client | None = None,
                    pause: float = 0.2) -> Iterator[Document]:
    client = client or httpx.Client(timeout=60, follow_redirects=True,
                                    headers={"User-Agent": "regulatory-rag/1.0"})
    since = date.today() - timedelta(days=days)
    seen: set[str] = set()
    for topic in topics:
        for item in search_documents(topic, since, client, types, max_docs):
            if item["document_number"] in seen:
                continue
            seen.add(item["document_number"])
            yield to_document(item, topic, client)
            time.sleep(pause)


def chunk_document(doc: Document) -> list[Chunk]:
    m = doc.metadata
    header = f"{doc.title} ({m['type']}, {m['agency']}, published {m['published']}, FR Doc. {m['document_number']})"
    base = {"title": doc.title, "url": doc.url, "agency": m["agency"], "type": m["type"],
            "published": m["published"], "year": m["published"][:4], "document_number": m["document_number"],
            "effective_on": m["effective_on"]}
    pieces = split_text(doc.text, max_chars=1400, overlap=180)
    if m["abstract"] and (not pieces or m["abstract"][:200] not in pieces[0]):
        pieces.insert(0, "Summary: " + m["abstract"])
    return [Chunk(f"{doc.id}:{i}", f"{header}\n{piece}", dict(base)) for i, piece in enumerate(pieces)]
