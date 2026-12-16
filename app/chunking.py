"""Text cleaning and chunking helpers."""
from __future__ import annotations

import html
import re

_WS = re.compile(r"[ \t\r\f\v\u00a0]+")
_BLANKS = re.compile(r"\n{3,}")
_TAGS = re.compile(r"<[^>]+>")
_SENT = re.compile(r"(?<=[.!?])\s+")


def clean(text: str) -> str:
    text = html.unescape(_TAGS.sub(" ", text))
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.splitlines())
    return _BLANKS.sub("\n\n", text).strip()


def split_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split on paragraphs, then sentences, packing pieces up to `max_chars` with overlap."""
    text = clean(text)
    if not text:
        return []
    pieces: list[str] = []
    for para in text.split("\n\n"):
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        for sent in _SENT.split(para):
            while len(sent) > max_chars:  # very long sentence: hard wrap
                pieces.append(sent[:max_chars])
                sent = sent[max_chars - overlap:]
            pieces.append(sent)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail} {piece}" if len(tail) + len(piece) + 1 <= max_chars else piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks
