"""Vector store adapters: Supabase/Postgres pgvector, Qdrant, and in-memory (tests/demos).

All adapters share one small interface so the store can be swapped with VECTOR_STORE.
Metadata filters are exact-match on top-level metadata keys.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .config import Settings

_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class VectorStore(Protocol):
    def ensure_schema(self, dim: int) -> None: ...

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int, filters: dict | None = None) -> list[Hit]: ...

    def keyword_search(self, query: str, k: int, filters: dict | None = None) -> list[Hit]: ...

    def distinct(self, key: str, limit: int = 500) -> list[str]: ...

    def count(self) -> int: ...


def _matches(meta: dict, filters: dict | None) -> bool:
    return all(meta.get(k) == v for k, v in (filters or {}).items())


class MemoryStore:
    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self.vectors: dict[str, np.ndarray] = {}

    def ensure_schema(self, dim: int) -> None:
        pass

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for c, v in zip(chunks, vectors, strict=True):
            arr = np.asarray(v, dtype=np.float32)
            self.chunks[c.id] = c
            self.vectors[c.id] = arr / (np.linalg.norm(arr) or 1.0)

    def search(self, vector: list[float], k: int, filters: dict | None = None) -> list[Hit]:
        q = np.asarray(vector, dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        scored = [Hit(c, float(self.vectors[cid] @ q)) for cid, c in self.chunks.items()
                  if _matches(c.metadata, filters)]
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def keyword_search(self, query: str, k: int, filters: dict | None = None) -> list[Hit]:
        terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for c in self.chunks.values():
            if not _matches(c.metadata, filters):
                continue
            words = re.findall(r"[a-z0-9]+", c.text.lower())
            score = sum(words.count(t) for t in terms) / (len(words) or 1)
            if score > 0:
                scored.append(Hit(c, score))
        return sorted(scored, key=lambda h: h.score, reverse=True)[:k]

    def distinct(self, key: str, limit: int = 500) -> list[str]:
        return sorted({str(c.metadata[key]) for c in self.chunks.values() if key in c.metadata})[:limit]

    def count(self) -> int:
        return len(self.chunks)


class PgVectorStore:
    """Postgres + pgvector (works with Supabase, Neon, RDS, or any Postgres 15+).

    One table holds chunk text, JSONB metadata, the embedding and a generated tsvector,
    so dense and full-text search run against the same rows.
    """

    def __init__(self, database_url: str, table: str) -> None:
        if not _IDENT.match(table):
            raise ValueError(f"Invalid table name: {table!r}")
        self.database_url = database_url
        self.table = table
        self._conn = None

    def _connection(self):
        import psycopg
        from pgvector.psycopg import register_vector

        if self._conn is None or self._conn.closed:
            # prepare_threshold=None keeps us compatible with Supabase's transaction pooler.
            self._conn = psycopg.connect(self.database_url, autocommit=True, prepare_threshold=None)
            self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(self._conn)
        return self._conn

    def ensure_schema(self, dim: int) -> None:
        t = self.table
        conn = self._connection()
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {t} (
                id text PRIMARY KEY,
                content text NOT NULL,
                metadata jsonb NOT NULL DEFAULT '{{}}'::jsonb,
                embedding vector({int(dim)}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                updated_at timestamptz NOT NULL DEFAULT now()
            )""")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_embedding_idx ON {t} "
                     "USING hnsw (embedding vector_cosine_ops)")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_tsv_idx ON {t} USING gin (tsv)")
        conn.execute(f"CREATE INDEX IF NOT EXISTS {t}_meta_idx ON {t} USING gin (metadata jsonb_path_ops)")

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        rows = [(c.id, c.text, json.dumps(c.metadata), np.asarray(v, dtype=np.float32))
                for c, v in zip(chunks, vectors, strict=True)]
        with self._connection().cursor() as cur:
            cur.executemany(
                f"""INSERT INTO {self.table} (id, content, metadata, embedding)
                    VALUES (%s, %s, %s::jsonb, %s)
                    ON CONFLICT (id) DO UPDATE SET content = EXCLUDED.content,
                      metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding, updated_at = now()""",
                rows)

    @staticmethod
    def _to_hits(rows) -> list[Hit]:
        return [Hit(Chunk(r[0], r[1], r[2]), float(r[3])) for r in rows]

    def search(self, vector: list[float], k: int, filters: dict | None = None) -> list[Hit]:
        q = np.asarray(vector, dtype=np.float32)
        rows = self._connection().execute(
            f"""SELECT id, content, metadata, 1 - (embedding <=> %s) AS score
                FROM {self.table} WHERE metadata @> %s::jsonb
                ORDER BY embedding <=> %s LIMIT %s""",
            (q, json.dumps(filters or {}), q, k)).fetchall()
        return self._to_hits(rows)

    def keyword_search(self, query: str, k: int, filters: dict | None = None) -> list[Hit]:
        rows = self._connection().execute(
            f"""SELECT id, content, metadata, ts_rank_cd(tsv, q) AS score
                FROM {self.table}, websearch_to_tsquery('english', %s) q
                WHERE tsv @@ q AND metadata @> %s::jsonb
                ORDER BY score DESC LIMIT %s""",
            (query, json.dumps(filters or {}), k)).fetchall()
        return self._to_hits(rows)

    def distinct(self, key: str, limit: int = 500) -> list[str]:
        rows = self._connection().execute(
            f"SELECT DISTINCT metadata->>%s AS v FROM {self.table} WHERE metadata ? %s ORDER BY v LIMIT %s",
            (key, key, limit)).fetchall()
        return [r[0] for r in rows]

    def count(self) -> int:
        return self._connection().execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]


class QdrantStore:
    """Qdrant Cloud (free 1 GB cluster) or self-hosted Qdrant. Use url=':memory:' for tests."""

    def __init__(self, url: str, api_key: str | None, collection: str, index_fields: tuple[str, ...] = ()) -> None:
        from qdrant_client import QdrantClient

        self.client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url, api_key=api_key)
        self.collection = collection
        self.index_fields = index_fields

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))

    def _filter(self, filters: dict | None):
        from qdrant_client import models

        if not filters:
            return None
        return models.Filter(must=[models.FieldCondition(key=k, match=models.MatchValue(value=v))
                                   for k, v in filters.items()])

    def ensure_schema(self, dim: int) -> None:
        from qdrant_client import models

        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        for key in self.index_fields:
            self.client.create_payload_index(self.collection, field_name=key,
                                             field_schema=models.PayloadSchemaType.KEYWORD)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from qdrant_client import models

        points = [models.PointStruct(id=self._point_id(c.id), vector=list(map(float, v)),
                                     payload={"chunk_id": c.id, "text": c.text, **c.metadata})
                  for c, v in zip(chunks, vectors, strict=True)]
        self.client.upsert(self.collection, points=points)

    @staticmethod
    def _to_chunk(payload: dict) -> Chunk:
        payload = dict(payload)
        return Chunk(payload.pop("chunk_id"), payload.pop("text"), payload)

    def search(self, vector: list[float], k: int, filters: dict | None = None) -> list[Hit]:
        res = self.client.query_points(self.collection, query=list(map(float, vector)), limit=k,
                                       query_filter=self._filter(filters), with_payload=True)
        return [Hit(self._to_chunk(p.payload), float(p.score)) for p in res.points]

    def search_with_vectors(self, vector: list[float], k: int, filters: dict | None = None):
        """Like search(), but also returns stored vectors (used for MMR re-ranking)."""
        res = self.client.query_points(self.collection, query=list(map(float, vector)), limit=k,
                                       query_filter=self._filter(filters), with_payload=True, with_vectors=True)
        return [(Hit(self._to_chunk(p.payload), float(p.score)), p.vector) for p in res.points]

    def keyword_search(self, query: str, k: int, filters: dict | None = None) -> list[Hit]:
        return []  # dense-only in this project

    def distinct(self, key: str, limit: int = 500) -> list[str]:
        values: set[str] = set()
        offset = None
        while len(values) < limit:
            points, offset = self.client.scroll(self.collection, limit=256, offset=offset,
                                                with_payload=[key], with_vectors=False)
            values.update(str(p.payload[key]) for p in points if key in (p.payload or {}))
            if offset is None:
                break
        return sorted(values)[:limit]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection, exact=True).count


def build_store(settings: Settings, index_fields: tuple[str, ...] = ()) -> VectorStore:
    if settings.vector_store == "pgvector":
        if not settings.database_url:
            raise ValueError("DATABASE_URL is required when VECTOR_STORE=pgvector")
        return PgVectorStore(settings.database_url, settings.collection)
    if settings.vector_store == "qdrant":
        if not settings.qdrant_url:
            raise ValueError("QDRANT_URL is required when VECTOR_STORE=qdrant")
        return QdrantStore(settings.qdrant_url, settings.qdrant_api_key, settings.collection, index_fields)
    return MemoryStore()
