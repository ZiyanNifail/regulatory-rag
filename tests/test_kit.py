"""Tests for the shared ingestion kit. This file is identical in all five RAG repos."""
import os
import re
import socket
from pathlib import Path

import httpx
import pytest

from app.chunking import clean, split_text
from app.embeddings import HashEmbedder, HttpEmbedder
from app.http import request_with_retry
from app.pipeline import Document, run_ingest
from app.store import Chunk, MemoryStore, PgStore


# --- cleaning --------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    "For creatinine clearance < 30 mL/min start at 5 mg. If > 30 mL/min start at 10 mg.",
    "The bound holds for $x <\\infty$. For a fixed input, y > 0.",
    "If a <b and c> d then stop.",
    "Contact <help@example.org> or see <https://example.org/a?b=1>.",
])
def test_clean_keeps_text_between_comparison_signs(text):
    assert clean(text) == text


def test_clean_strips_real_tags_and_entities():
    assert clean('<p class="x">Hello&nbsp;  <b>world</b></p>\n\n\n\nBye<br/>') == "Hello world\n\nBye"
    assert clean("1.73 m<sup>2</sup>, dose &lt; 5 mg <!-- note -->") == "1.73 m2, dose < 5 mg"


def test_clean_removes_nul_and_control_characters():
    assert clean("rule\x00 text\x07 here") == "rule text here"


def test_split_text_respects_max_chars_and_keeps_content():
    text = " ".join(f"Sentence number {i} talks about dosing." for i in range(200))
    chunks = split_text(text, max_chars=500, overlap=80)
    assert all(len(c) <= 500 for c in chunks)
    joined = " ".join(chunks)
    assert all(f"Sentence number {i} " in joined for i in range(200))


def test_a_passage_never_starts_in_the_middle_of_a_sentence():
    sentences = [f"Breastfeeding is not recommended during treatment number {i} because of possible harm." for i in range(30)]
    chunks = split_text(" ".join(sentences), max_chars=400, overlap=120)
    assert len(chunks) > 5 and all(c.startswith("Breastfeeding is not") for c in chunks)
    assert sum(c.count("Breastfeeding") for c in chunks) > 30  # the overlap is still there


def test_a_very_long_sentence_is_cut_after_a_clause_and_loses_nothing():
    text = "Avoid " + ", ".join(f"use with medicine {i} in patients" for i in range(60)) + "."
    chunks = split_text(text, max_chars=300, overlap=80)
    assert all(len(c) <= 300 for c in chunks) and all(c.endswith((",", ".")) for c in chunks)
    assert " ".join(" ".join(chunks).split()) == text
    assert "".join(split_text("x" * 700, max_chars=300, overlap=80)).replace("\n", "") == "x" * 700


def test_split_text_without_overlap_repeats_nothing():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 15 for i in range(12))
    assert " ".join(" ".join(split_text(text, max_chars=200, overlap=0)).split()) == " ".join(text.split())


# --- HTTP retries ----------------------------------------------------------------------------
def scripted(*responses):
    """A client that plays back responses (or raises exceptions) in order."""
    calls = []

    def handler(request):
        calls.append(request)
        item = responses[min(len(calls), len(responses)) - 1]
        if isinstance(item, Exception):
            raise item
        return item
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test"), calls


def test_retry_honours_retry_after():
    waits = []
    client, calls = scripted(httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json={"ok": 1}))
    resp = request_with_retry(client, "GET", "/x", sleep=waits.append)
    assert resp.json() == {"ok": 1} and len(calls) == 2 and waits == [7.0]


def test_retry_recovers_from_server_and_network_errors():
    client, calls = scripted(httpx.Response(503), httpx.ConnectError("down"), httpx.Response(200))
    assert request_with_retry(client, "GET", "/x", sleep=lambda s: None).status_code == 200
    assert len(calls) == 3


def test_retry_gives_up_and_does_not_retry_client_errors():
    client, calls = scripted(httpx.Response(503))
    assert request_with_retry(client, "GET", "/x", attempts=3, sleep=lambda s: None).status_code == 503
    assert len(calls) == 3
    client, calls = scripted(httpx.Response(404))
    assert request_with_retry(client, "GET", "/x", sleep=lambda s: None).status_code == 404
    assert len(calls) == 1


def test_retry_does_not_sleep_through_a_very_long_retry_after():
    waits = []
    client, calls = scripted(httpx.Response(429, headers={"Retry-After": "86400"}))
    assert request_with_retry(client, "GET", "/x", sleep=waits.append).status_code == 429
    assert len(calls) == 1 and waits == []


def test_retry_logs_never_contain_the_query_string(caplog):
    client, _ = scripted(httpx.Response(503), httpx.Response(200))
    with caplog.at_level("DEBUG", logger="app"):
        request_with_retry(client, "GET", "/x", params={"api_key": "s3cret"}, sleep=lambda s: None)
    assert "s3cret" not in caplog.text


# --- embeddings ------------------------------------------------------------------------------
def test_http_embedder_batches_orders_and_checks_dimensions():
    seen = []

    def handler(request):
        import json
        texts = json.loads(request.content)["input"]
        seen.append(len(texts))
        data = [{"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(texts)]
        return httpx.Response(200, json={"data": data[::-1]})

    def embedder(dim):
        return HttpEmbedder("https://ai.test/v1", "token", "m", dim, batch_size=2,
                            transport=httpx.MockTransport(handler))

    assert embedder(2).embed(["a", "bb", "ccc"]) == [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]
    assert seen == [2, 1]
    with pytest.raises(ValueError, match="2 dimensions"):
        embedder(1024).embed(["a"])


# --- pipeline --------------------------------------------------------------------------------
class CountingEmbedder(HashEmbedder):
    def __init__(self):
        super().__init__(64)
        self.count = 0

    def embed(self, texts):
        self.count += len(texts)
        return super().embed(texts)


def doc(doc_id, *paragraphs):
    return Document(id=doc_id, title=doc_id, url="", text="\n".join(paragraphs))


def by_line(d):
    return [Chunk(f"{d.id}:{i}", line, {"title": d.title}) for i, line in enumerate(d.text.splitlines())]


def ingest(store, docs, prune=True, embedder=None):
    return run_ingest(docs, by_line, embedder or CountingEmbedder(), store, prune=prune)


def test_shortened_document_loses_its_old_chunks():
    store = MemoryStore()
    ingest(store, [doc("a", "one", "two", "three")])
    stats = ingest(store, [doc("a", "one")])
    assert store.ids() == {"a:0"} and stats["deleted"] == 2


def test_unchanged_chunks_are_not_embedded_again():
    store, first, second = MemoryStore(), CountingEmbedder(), CountingEmbedder()
    ingest(store, [doc("a", "one", "two")], embedder=first)
    stats = ingest(store, [doc("a", "one", "changed")], embedder=second)
    assert (first.count, second.count, stats["embedded"]) == (2, 1, 1)


def test_an_unchanged_batch_writes_nothing(monkeypatch):
    store = MemoryStore()
    ingest(store, [doc("a", "one", "two")])
    monkeypatch.setattr(store, "replace_document", lambda *a: pytest.fail("wrote an unchanged document"))
    assert ingest(store, [doc("a", "one", "two")]) == {"documents": 1, "chunks": 2, "embedded": 0, "deleted": 0}


def test_removed_documents_are_pruned_only_when_asked():
    store = MemoryStore()
    ingest(store, [doc("a", "x"), doc("b", "y"), doc("c", "z")])
    ingest(store, [doc("a", "x"), doc("b", "y")], prune=False)
    assert store.document_ids() == {"a", "b", "c"}
    ingest(store, [doc("a", "x"), doc("b", "y")], prune=True)
    assert store.document_ids() == {"a", "b"}


def test_a_suspicious_fetch_never_wipes_the_index():
    store = MemoryStore()
    ingest(store, [doc(str(i), "x") for i in range(10)])
    with pytest.raises(RuntimeError, match="no documents"):
        ingest(store, [])
    with pytest.raises(RuntimeError, match="refusing to remove"):
        ingest(store, [doc("0", "x"), doc("1", "x")])
    assert len(store.document_ids()) == 10


def test_progress_survives_a_crash():
    store = MemoryStore()

    def docs():
        for i in range(200):
            yield doc(str(i), "text %d" % i)
        raise RuntimeError("source went away")
    with pytest.raises(RuntimeError, match="source went away"):
        ingest(store, docs())
    assert len(store.document_ids()) == 200


# --- Postgres --------------------------------------------------------------------------------
def test_store_rejects_unsafe_table_name():
    with pytest.raises(ValueError):
        PgStore("postgresql://x", "chunks; drop table users")


@pytest.fixture
def pg():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    import psycopg
    schema = (Path(__file__).parent.parent / "db" / "schema.sql").read_text(encoding="utf-8")
    table = re.search(r"create table if not exists rag\.(\w+)", schema).group(1)
    with psycopg.connect(url, autocommit=True) as conn:
        for role in ("anon", "authenticated", "service_role"):
            conn.execute(f"do $$ begin create role {role} nologin; exception when duplicate_object then null; end $$")
        conn.execute(schema)
        conn.execute(schema)  # applying it twice must be safe
        conn.execute(f"truncate rag.{table}")
    return url, table


def test_pg_store_matches_memory_store(pg):
    url, table = pg
    embedder = HashEmbedder(1024)
    with PgStore(url, table) as store:
        run_ingest([doc("a", "one", "two"), doc("b", "three")], by_line, embedder, store, prune=True)
        stats = run_ingest([doc("a", "one")], by_line, embedder, store, prune=False)
        assert stats == {"documents": 1, "chunks": 1, "embedded": 0, "deleted": 1}
        assert store.document_ids() == {"a", "b"}


def test_pg_store_reconnects_after_a_dropped_connection(pg):
    url, table = pg
    with PgStore(url, table) as store:
        assert store.document_ids() == set()
        store._conn.close()
        assert store.document_ids() == set()
        # The network drops while the client still believes it is connected.
        sock = socket.socket(fileno=store._conn.pgconn.socket)
        sock.shutdown(socket.SHUT_RDWR)
        sock.detach()
        assert store._conn.closed is False
        assert store.document_ids() == set()
