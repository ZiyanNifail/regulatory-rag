"""US Federal Register source (https://www.federalregister.gov/developers/documentation/api/v1).

No API key is required. Federal Register documents are US government works and are not
subject to copyright; republishers may not use official NARA/OFR logos or seals. The
FederalRegister.gov text is not the official legal edition, so verify against govinfo.gov
before relying on it.
"""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta
from textwrap import shorten

import httpx

from .chunking import clean, split_text
from .http import request_with_retry
from .pipeline import Document
from .store import Chunk

log = logging.getLogger("app.sources")
Sleep = Callable[[float], None]

API = "https://www.federalregister.gov/api/v1/documents.json"
FIELDS = ["title", "abstract", "action", "agencies", "document_number", "html_url", "publication_date", "raw_text_url",
          "type", "effective_on", "comments_close_on", "citation", "dates"]
TYPES = {"Rule": "Rule", "Proposed Rule": "Proposed rule"}

#: What the index follows, and the wording that counts as a mention of each topic inside a document.
TOPICS = {name: re.compile(pattern) for name, pattern in {
    "artificial intelligence": r"(?i:(?:artificial|super)\s+intelligence|machine\s+learning|algorithm)|\b[AS]I\b",
    # The name that federal documents use since October 2026 (Executive Order 14434).
    "super intelligence": r"(?i:super\s+intelligence)|\bSI\b",
    "cybersecurity incident reporting": r"(?i)cyber|incident\s+report|security\s+incident|data\s+breach",
    "consumer data privacy": r"(?i)privacy|personal(?:ly\s+identifiable)?\s+information|personal\s+data|consumer\s+data",
    "anti-money laundering": r"(?i:money[-\s]+launder|bank\s+secrecy|suspicious\s+activity)|\bAML\b|\bBSA\b",
    "export controls semiconductors": r"(?i:export\s+control|semiconductor|integrated\s+circuit)|\bECCNs?\b|\bEAR\b",
    "climate disclosure": r"(?i)climate|greenhouse\s+gas",
}.items()}

KEEP_DAYS = 120       # documents older than this leave the index
MAX_PER_TOPIC = 100   # newest first; the busiest topic had 82 documents in 120 days in December 2026
FIRST_CHUNKS = 12     # summary, dates and background come first in these documents
MAX_CHUNKS = 120
GIVE_UP_AFTER = 3     # documents in a row that could not be read
DATES_CHARS = 500     # every passage of a document carries its dates

_HEAD_END = "[FR Doc No:"
_RUNNING_HEAD = re.compile(r"\0+(?:[^\0]{0,100}Federal Register[^\0]{0,120}|[=\s]*)\0+")
_PAGE = re.compile(r"\s*\[\[Page \d+\]\]\n*")
_LINE = re.compile(r"^[-=]{5,}[ \t]*$", re.MULTILINE)
# "\12\" is a footnote number after punctuation, but an exponent in "[mu]g/m\3\".
_FOOTNOTE = re.compile(r"""(?<=[.,;:)"'])\\\d+\\""")
_INDENT = re.compile(r"\n {4}(?=\S)")
_SCRIPT = re.compile(r"<script\b.*?</script>", re.DOTALL)
_EMAIL = re.compile(r'<span\b[^<>]*data-cfemail="([0-9a-f]+)"[^<>]*>.*?</span>', re.DOTALL)
_DATES = re.compile(r"^DATES?:(.{1,6000}?)(?=^[A-Z][A-Z /]{6,}:)", re.DOTALL | re.MULTILINE)
_DAY = re.compile(r"(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}")


def new_client() -> httpx.Client:
    return httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "rag-ingest/1.0"})


def _line(value: str | None) -> str:
    return " ".join(clean(value or "").split())


def _email(match: re.Match) -> str:
    """The site hides addresses from robots: the first byte is the key for the others."""
    key, *rest = bytes.fromhex(match[1])
    return bytes(b ^ key for b in rest).decode("utf-8", "replace")


def tidy(text: str) -> str:
    """Remove what belongs to the web page and the printed page, so that sentences and paragraphs are whole again."""
    text = _EMAIL.sub(_email, _SCRIPT.sub("", text))
    start = text.find(_HEAD_END)
    text = text[text.find("\n", start) + 1:] if start >= 0 else text
    text = _LINE.sub("", _PAGE.sub("\n", _RUNNING_HEAD.sub("", text)))
    text = _FOOTNOTE.sub("", text.replace("``", '"').replace("''", '"'))
    return _INDENT.sub("\n\n", text)


def list_documents(topics: Iterable[str], since: date, client: httpx.Client, sleep: Sleep = time.sleep) -> list[dict]:
    """Rules and proposed rules that mention a topic, newest first, each once with all its topics."""
    found: dict[str, dict] = {}
    for topic in topics:
        resp = request_with_retry(client, "GET", API, sleep=sleep, params=[
            ("conditions[term]", topic), ("conditions[publication_date][gte]", since.isoformat()),
            ("conditions[type][]", "RULE"), ("conditions[type][]", "PRORULE"), ("order", "newest"),
            ("per_page", str(MAX_PER_TOPIC)), *(("fields[]", f) for f in FIELDS)])
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("results", [])
        log.info("%s: %d documents since %s", topic, payload["count"], since)
        if payload["count"] > len(items):
            log.warning("%s: only the newest %d of %d documents are used", topic, len(items), payload["count"])
        for item in items:
            found.setdefault(item["document_number"], {**item, "topics": []})["topics"].append(topic)
        sleep(0.5)
    return sorted(found.values(), key=lambda d: (d["publication_date"], d["document_number"]), reverse=True)


def _full_text(item: dict, client: httpx.Client, sleep: Sleep) -> str:
    """Empty when the register has no full text for this document. Raises when it could not be read."""
    if not item.get("raw_text_url"):
        return ""
    # Under load the server answers 429 for a minute or so without saying how long to wait.
    resp = request_with_retry(client, "GET", item["raw_text_url"], attempts=8, sleep=sleep)
    if resp.status_code in (404, 410):
        return ""
    if resp.is_error:
        raise ValueError(f"HTTP {resp.status_code}")
    text = tidy(resp.text)
    # The site can answer an automated visitor with a notice instead of the document, with status 200.
    if _HEAD_END not in resp.text or not clean(text):
        raise ValueError("the page is not the document's text")
    return text


def _dates(item: dict, text: str) -> dict:
    """The register's record holds one effective date and often misses a deadline, so the printed section is kept
    too. `other_dates` says that it names later dates than the record does."""
    published = date.fromisoformat(item["publication_date"])
    effective = item.get("effective_on")
    # Proposals can carry one too, but it is a publication or comment date. Far before publication it is a misprint.
    if item["type"] != "Rule" or (effective and date.fromisoformat(effective) < published - timedelta(days=30)):
        effective = None
    section = _DATES.search(text)
    printed = _line(section[1] if section else item.get("dates"))
    known = {effective, item.get("comments_close_on")}
    named = set()
    for day in _DAY.findall(printed):
        try:
            named.add(datetime.strptime(" ".join(day.split()), "%B %d, %Y").date())
        except ValueError:  # "February 30"
            continue
    return {"effective_on": effective, "comments_close_on": item.get("comments_close_on"),
            "dates": shorten(printed, DATES_CHARS, placeholder=" ..."),
            "other_dates": any(day > published and day.isoformat() not in known for day in named)}


def _document(item: dict, text: str) -> Document:
    number = _line(item["document_number"])
    kind = TYPES.get(item["type"], item["type"])
    agencies = item.get("agencies") or []
    # Offices without a name of their own ("Office of the Secretary") come with the department they belong to.
    names = [a["name"] for a in agencies if a.get("name")] or [a["raw_name"] for a in agencies if a.get("raw_name")]
    dates = _dates(item, text)
    if not text:
        text = "\n\n".join(f"{label}: {item[key]}" for label, key in (("Summary", "abstract"), ("Dates", "dates"))
                           if item.get(key))
    optional = {"action": _line(item.get("action")), "citation": _line(item.get("citation")), **dates}
    return Document(
        id=number,
        title=_line(item.get("title")) or number,
        url=_line(item.get("html_url")) or f"https://www.federalregister.gov/d/{number}",
        text=text,
        metadata={"document_number": number, "type": _line(kind), "agencies": [_line(n) for n in names],
                  "published": item["publication_date"], "year": item["publication_date"][:4], "topics": item["topics"],
                  **{key: value for key, value in optional.items() if value}},
    )


def fetch_documents(listed: list[dict], client: httpx.Client, failed: list[str],
                    sleep: Sleep = time.sleep) -> Iterator[Document]:
    """Read the listed documents in full. The numbers of those that could not be read go into `failed`."""
    in_a_row = 0
    for position, item in enumerate(listed):
        try:
            text = _full_text(item, client, sleep)
        except (httpx.HTTPError, ValueError) as err:
            log.error("could not read %s: %s", item["document_number"], err)
            failed.append(item["document_number"])
            in_a_row += 1
            if in_a_row == GIVE_UP_AFTER:
                rest = [d["document_number"] for d in listed[position + 1:]]
                log.error("%d documents in a row failed, leaving out the other %d", in_a_row, len(rest))
                failed.extend(rest)
                return
            continue
        in_a_row = 0
        yield _document(item, text)
        sleep(0.5)


def _mentions(topic: str, text: str) -> int:
    if topic in TOPICS:
        return len(TOPICS[topic].findall(text))
    return min(text.lower().count(word) for word in topic.lower().split())  # 0 unless every word is there


def _selection(pieces: list[str], topics: list[str]) -> list[int]:
    """The first chunks, then those that mention a topic. When there are too many, the strongest mentions."""
    mentions = {i: count for i, piece in enumerate(pieces)
                if i >= FIRST_CHUNKS and (count := sum(_mentions(t, piece) for t in topics))}
    strongest = sorted(mentions, key=lambda i: (-mentions[i], i))[:MAX_CHUNKS - FIRST_CHUNKS]
    return [*range(min(FIRST_CHUNKS, len(pieces))), *sorted(strongest)]


def chunk_document(doc: Document) -> list[Chunk]:
    m = doc.metadata
    day = date.fromisoformat(m["published"])
    about = [m["type"], *m["agencies"], f"published {day:%B} {day.day}, {day.year}", f"FR Doc. {doc.id}"]
    if "citation" in m:
        about.append(m["citation"])
    header = f"{shorten(doc.title, 200, placeholder=' ...')} | {', '.join(about)}"
    pieces = split_text(doc.text, max_chars=1300, overlap=160)
    kept = _selection(pieces, m["topics"])
    metadata = {"title": doc.title, "url": doc.url, "trimmed": len(kept) < len(pieces),
                **{key: value for key, value in m.items() if key != "topics"}}
    return [Chunk(f"{doc.id}:{i}", f"{header}\n{pieces[i]}", dict(metadata)) for i in kept]
