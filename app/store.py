"""Where chunks are stored. Shared file: identical in all five RAG repos.

`PgStore` writes to a table in the `rag` schema (see db/schema.sql). Reading happens in the Worker,
through SQL functions. `MemoryStore` has the same methods, for tests.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

log = logging.getLogger("app.store")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,40}$")
T = TypeVar("T")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        payload = json.dumps([self.text, self.metadata], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()[:32]


class Store(Protocol):
    def content_hashes(self, doc_ids: list[str]) -> dict[str, str]: ...

    def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: dict[str, list[float]]) -> int: ...

    def document_ids(self) -> set[str]: ...

    def delete_documents(self, doc_ids: set[str]) -> int: ...


class MemoryStore:
    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, Chunk, list[float]]] = {}

    def ids(self) -> set[str]:
        return set(self.rows)

    def content_hashes(self, doc_ids: list[str]) -> dict[str, str]:
        return {cid: chunk.content_hash for cid, (did, chunk, _) in self.rows.items() if did in doc_ids}

    def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: dict[str, list[float]]) -> int:
        keep = {c.id for c in chunks}
        stale = [cid for cid, (did, _, _) in self.rows.items() if did == doc_id and cid not in keep]
        for cid in stale:
            del self.rows[cid]
        for c in chunks:
            if c.id in vectors:
                self.rows[c.id] = (doc_id, c, vectors[c.id])
        return len(stale)

    def document_ids(self) -> set[str]:
        return {did for did, _, _ in self.rows.values()}

    def delete_documents(self, doc_ids: set[str]) -> int:
        gone = [cid for cid, (did, _, _) in self.rows.items() if did in doc_ids]
        for cid in gone:
            del self.rows[cid]
        return len(gone)


class PgStore:
    def __init__(self, database_url: str, table: str) -> None:
        if not _IDENT.match(table):
            raise ValueError(f"Invalid table name: {table!r}")
        self.database_url, self.table = database_url, f"rag.{table}"
        self._conn = None

    def __enter__(self) -> PgStore:
        return self

    def __exit__(self, *exc) -> None:
        if self._conn is not None:
            self._conn.close()

    def _run(self, work: Callable[..., T]) -> T:
        """Run `work(cursor)` in one transaction. If the connection dropped, reconnect and run it once
        more; every statement here is safe to repeat."""
        import psycopg

        for attempt in (1, 2):
            try:
                if self._conn is None or self._conn.closed:
                    # prepare_threshold=None also works behind a transaction-mode pooler
                    self._conn = psycopg.connect(self.database_url, connect_timeout=15, prepare_threshold=None)
                with self._conn.transaction(), self._conn.cursor() as cur:
                    return work(cur)
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                if self._conn is not None:
                    self._conn.close()
                self._conn = None
                if attempt == 2:
                    raise
                log.warning("database connection lost (%s), reconnecting", type(exc).__name__)
        raise AssertionError("unreachable")

    def content_hashes(self, doc_ids: list[str]) -> dict[str, str]:
        return self._run(lambda cur: dict(cur.execute(
            f"select id, content_hash from {self.table} where doc_id = any(%s)", (doc_ids,)).fetchall()))

    def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: dict[str, list[float]]) -> int:
        rows = [(c.id, doc_id, c.text, json.dumps(c.metadata, ensure_ascii=False), c.content_hash,
                 "[" + ",".join(f"{x:.6g}" for x in vectors[c.id]) + "]") for c in chunks if c.id in vectors]

        def work(cur) -> int:
            cur.execute(f"delete from {self.table} where doc_id = %s and id <> all(%s)",
                        (doc_id, [c.id for c in chunks]))
            deleted = cur.rowcount
            if rows:
                cur.executemany(
                    f"""insert into {self.table} (id, doc_id, content, metadata, content_hash, embedding)
                        values (%s, %s, %s, %s::jsonb, %s, %s::extensions.halfvec)
                        on conflict (id) do update set doc_id = excluded.doc_id, content = excluded.content,
                          metadata = excluded.metadata, content_hash = excluded.content_hash,
                          embedding = excluded.embedding, updated_at = now()""", rows)
            return deleted
        return self._run(work)

    def document_ids(self) -> set[str]:
        return self._run(lambda cur: {r[0] for r in cur.execute(
            f"select distinct doc_id from {self.table}").fetchall()})

    def delete_documents(self, doc_ids: set[str]) -> int:
        return self._run(lambda cur: cur.execute(
            f"delete from {self.table} where doc_id = any(%s)", (sorted(doc_ids),)).rowcount)
