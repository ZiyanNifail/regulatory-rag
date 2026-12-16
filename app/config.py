"""Runtime configuration, read once from environment variables (12-factor style)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # Generation (Claude)
    llm_provider: str          # "anthropic" or "echo" (offline demo / tests)
    anthropic_api_key: str | None
    claude_model: str
    claude_effort: str
    claude_fallbacks: str      # "default" enables server-side refusal fallbacks, "off" disables
    max_answer_tokens: int

    # Embeddings (any OpenAI-compatible /embeddings endpoint, or "hash" for offline use)
    embed_provider: str        # "http" or "hash"
    embed_base_url: str
    embed_api_key: str | None
    embed_model: str
    embed_dim: int
    embed_dimensions_param: int | None

    # Vector store
    vector_store: str          # "pgvector", "qdrant" or "memory"
    database_url: str | None
    qdrant_url: str | None
    qdrant_api_key: str | None
    collection: str

    # Retrieval / API
    top_k: int
    admin_token: str | None
    rate_limit_per_minute: int


@lru_cache
def get_settings() -> Settings:
    dims = _env("EMBED_DIMENSIONS")
    return Settings(
        llm_provider=_env("LLM_PROVIDER", "anthropic"),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        claude_model=_env("CLAUDE_MODEL", "claude-sonnet-5-5"),
        claude_effort=_env("CLAUDE_EFFORT", "low"),
        claude_fallbacks=_env("CLAUDE_FALLBACKS", "default"),
        max_answer_tokens=_int("MAX_ANSWER_TOKENS", 4000),
        embed_provider=_env("EMBED_PROVIDER", "http"),
        embed_base_url=_env("EMBED_BASE_URL", "https://api.voyageai.com/v1"),
        embed_api_key=_env("EMBED_API_KEY"),
        embed_model=_env("EMBED_MODEL", "voyage-3.5-lite"),
        embed_dim=_int("EMBED_DIM", 1024),
        embed_dimensions_param=int(dims) if dims else None,
        vector_store=_env("VECTOR_STORE", "pgvector"),
        database_url=_env("DATABASE_URL"),
        qdrant_url=_env("QDRANT_URL"),
        qdrant_api_key=_env("QDRANT_API_KEY"),
        collection=_env("COLLECTION", "federal_register_chunks"),
        top_k=_int("TOP_K", 6),
        admin_token=_env("ADMIN_TOKEN"),
        rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 20),
    )
