"""FastAPI app factory shared by the API: chat UI, JSON + streaming endpoints, rate limiting."""
from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import get_settings

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    filters: dict[str, str] = Field(default_factory=dict)


class RateLimiter:
    """Tiny sliding-window limiter per client IP, to protect API keys on a public demo."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        if self.per_minute <= 0:
            return
        now = time.monotonic()
        window = self.hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            raise HTTPException(429, "Too many requests, please wait a minute.")
        window.append(now)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    return forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "?")


def create_app(get_engine: Callable, branding: dict, allowed_filters: tuple[str, ...] = ()) -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=branding["title"], version="1.0.0", description=branding["tagline"])
    limiter = RateLimiter(settings.rate_limit_per_minute)

    page = (STATIC / "index.html").read_text(encoding="utf-8")
    for key, value in branding.items():
        page = page.replace("{{" + key.upper() + "}}", json.dumps(value) if not isinstance(value, str) else value)

    def clean_filters(filters: dict[str, str]) -> dict[str, str]:
        return {k: v for k, v in filters.items() if k in allowed_filters and v}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return page

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/stats")
    def stats() -> dict:
        return {"chunks": get_engine().store.count()}

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request) -> dict:
        limiter.check(client_ip(request))
        return get_engine().answer(body.question, clean_filters(body.filters)).to_dict()

    @app.post("/api/ask/stream")
    def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
        limiter.check(client_ip(request))
        engine = get_engine()
        events = engine.stream(body.question, clean_filters(body.filters))
        return StreamingResponse((f"data: {json.dumps(e)}\n\n" for e in events), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app
