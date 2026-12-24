"""Text cleaning and chunking helpers. Shared file: identical in all five RAG repos."""
from __future__ import annotations

import html
import re

# Only real markup is removed. A bare "<" is common in this kind of text ("clearance < 30 mL/min",
# "x < \infty") and a loose pattern such as <[^>]+> deletes everything up to the next ">".
_ATTR = r"""(?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>]+))*"""
_INLINE = re.compile(rf"</?(?:a|abbr|b|big|cite|code|em|font|i|mark|q|s|small|span|strike|strong|sub|sup|tt|u){_ATTR}\s*/?>",
                     re.IGNORECASE)
_BLOCK = re.compile(r"</?(?:address|article|aside|blockquote|body|br|caption|center|col|colgroup|content|dd|div|dl|dt|"
                    r"figure|footer|h[1-6]|head|header|hr|html|img|item|li|link|list|main|meta|ol|p|paragraph|pre|"
                    rf"section|table|tbody|td|tfoot|th|thead|title|tr|ul){_ATTR}\s*/?>", re.IGNORECASE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f]")  # Postgres text columns reject NUL bytes
_WS = re.compile(r"[ \t\r\f\v\u00a0]+")
_BLANKS = re.compile(r"\n{3,}")
_SENT = re.compile(r"(?<=[.!?])\s+")
_START = re.compile(r"(?:(?<=[.!?])\s+|\n+)(?=[A-Z0-9(\u25a0\u2022])")
_CLAUSE = re.compile(r"[;:,]\s")


def clean(text: str) -> str:
    text = _COMMENT.sub(" ", _CONTROL.sub("", text))
    text = html.unescape(_BLOCK.sub(" ", _INLINE.sub("", text)))
    text = _CONTROL.sub("", text)  # entities can decode to control characters
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.splitlines())
    return _BLANKS.sub("\n\n", text).strip()


def _whole_sentences(text: str, size: int) -> str:
    """The last whole sentences of a text, at most `size` characters. A passage must not start in the middle of
    one: "not recommended during treatment" would lose its "not"."""
    return next((text[m.end():] for m in _START.finditer(text) if len(text) - m.end() <= size), "")


def _break(sentence: str, size: int) -> int:
    """Where to cut a sentence that is too long: after a clause if possible, else between words."""
    clauses = [m.end() for m in _CLAUSE.finditer(sentence, size // 2, size)]
    return clauses[-1] if clauses else sentence.rfind(" ", 1, size) + 1 or size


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
                cut = _break(sent, max_chars)
                pieces.append(sent[:cut].rstrip())
                sent = sent[cut:]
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
            tail = _whole_sentences(current, overlap)
            current = f"{tail} {piece}" if tail and len(tail) + len(piece) + 1 <= max_chars else piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks
