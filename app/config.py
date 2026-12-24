"""Ingestion settings from environment variables. Shared file: identical in all five RAG repos."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

EMBED_MODEL = "@cf/baai/bge-m3"
EMBED_DIM = 1024


@dataclass(frozen=True)
class Settings:
    database_url: str
    embed_base_url: str
    embed_api_key: str


def get_settings() -> Settings:
    load_dotenv()
    missing = [k for k in ("DATABASE_URL", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN") if not os.getenv(k)]
    if missing:
        raise SystemExit(f"Missing settings: {', '.join(missing)}. See .env.example.")
    account = os.environ["CLOUDFLARE_ACCOUNT_ID"]
    return Settings(
        database_url=os.environ["DATABASE_URL"],
        embed_base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
        embed_api_key=os.environ["CLOUDFLARE_API_TOKEN"],
    )
