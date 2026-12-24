"""One polite way to call an API. Shared file: identical in all five RAG repos."""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

log = logging.getLogger("app.http")
RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_WAIT = 90.0


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after", "").strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def request_with_retry(client: httpx.Client, method: str, url: str, *, attempts: int = 6,
                       sleep: Callable[[float], None] = time.sleep, **kwargs) -> httpx.Response:
    """Retry rate limits, server errors and network errors. Returns the last response as it is,
    so callers decide what a final failure means. Logs the host only: query strings can hold keys."""
    for attempt in range(1, attempts + 1):
        wait = None
        try:
            resp = client.request(method, url, **kwargs)
        except httpx.TransportError as exc:
            if attempt == attempts:
                raise
            reason, host = type(exc).__name__, client.base_url.host or httpx.URL(url).host
        else:
            if resp.status_code not in RETRY_STATUS or attempt == attempts:
                return resp
            wait = _retry_after(resp)
            if wait is not None and wait > MAX_WAIT:
                return resp
            reason, host = f"HTTP {resp.status_code}", resp.request.url.host
        if wait is None:
            wait = min(2.0 ** (attempt - 1), MAX_WAIT) + random.uniform(0, 0.5)
        log.warning("%s from %s, retry %d of %d in %.1fs", reason, host, attempt, attempts - 1, wait)
        sleep(wait)
    raise AssertionError("unreachable")
