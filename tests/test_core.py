import os

import pytest

from app.chunking import clean, split_text
from app.embeddings import HashEmbedder
from app.store import Chunk, MemoryStore, PgVectorStore


def test_clean_strips_tags_and_whitespace():
    assert clean("<p>Hello&nbsp;  <b>world</b></p>\n\n\n\nBye") == "Hello world\n\nBye"


def test_split_text_respects_max_chars_and_keeps_content():
    text = " ".join(f"Sentence number {i} talks about dosing." for i in range(200))
    chunks = split_text(text, max_chars=500, overlap=80)
    assert len(chunks) > 5
    assert all(len(c) <= 500 for c in chunks)
    assert "Sentence number 199" in chunks[-1]


def test_hash_embedder_is_normalised_and_deterministic():
    e = HashEmbedder(64)
    a, b = e.embed_query("warfarin bleeding risk"), e.embed_query("warfarin bleeding risk")
    assert a == b and abs(sum(x * x for x in a) - 1) < 1e-6


def _store_roundtrip(store):
    e = HashEmbedder(64)
    store.ensure_schema(64)
    chunks = [Chunk("a", "metformin lactic acidosis warning", {"drug": "metformin", "title": "A"}),
              Chunk("b", "ibuprofen stomach bleeding risk", {"drug": "ibuprofen", "title": "B"})]
    store.upsert(chunks, e.embed_documents([c.text for c in chunks]))
    store.upsert(chunks[:1], e.embed_documents([chunks[0].text]))  # idempotent upsert
    assert store.count() == 2
    hits = store.search(e.embed_query("lactic acidosis"), 2)
    assert hits[0].chunk.id == "a"
    assert [h.chunk.id for h in store.search(e.embed_query("lactic acidosis"), 2, {"drug": "ibuprofen"})] == ["b"]
    assert store.keyword_search("bleeding", 2)[0].chunk.id == "b"
    assert store.distinct("drug") == ["ibuprofen", "metformin"]


def test_memory_store():
    _store_roundtrip(MemoryStore())


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="TEST_DATABASE_URL not set")
def test_pgvector_store():
    import psycopg

    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS test_chunks")
    _store_roundtrip(PgVectorStore(url, "test_chunks"))


def test_rejects_unsafe_table_name():
    with pytest.raises(ValueError):
        PgVectorStore("postgresql://x", "chunks; drop table users")
