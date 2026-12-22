"""Sliding-window rate limiter plus the HTTP middleware that installs it."""

import threading
import time
from collections import defaultdict, deque

from fastapi import Request
from starlette.responses import JSONResponse

from . import config


class RateLimiter:
    """Thread-safe sliding-window rate limiter keyed by client."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit = limit
        self.window = window
        self._hits: defaultdict = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, now: float | None = None) -> tuple[bool, int, float]:
        """Record a request for ``key``.

        Returns ``(allowed, remaining, retry_after)``. ``remaining`` is the
        slots left after this hit (0 when rejected); ``retry_after`` is
        seconds until the oldest tracked hit leaves the window.
        """
        if now is None:
            now = time.monotonic()
        cutoff = now - self.window
        with self._lock:
            dq = self._hits[key]
            # Evict hits that have fallen out of the window.
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                retry_after = (dq[0] + self.window) - now
                return False, 0, max(retry_after, 0.0)
            dq.append(now)
            return True, self.limit - len(dq), 0.0


def _client_key(request: Request) -> str:
    """Best-effort client identity: first X-Forwarded-For hop, else peer IP."""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def install_rate_limit(app, limiter: RateLimiter, protect_prefix: str = "/v1") -> None:
    """Attach ``limiter`` to ``app`` for paths under ``protect_prefix``.

    Non-matching paths (e.g. /healthz) stay open. Rejected requests get a
    429 with an OpenAI-shaped error body; allowed ones expose rate headers.
    """

    @app.middleware("http")
    async def _rate_limit_middleware(request: Request, call_next):
        if not request.url.path.startswith(protect_prefix):
            return await call_next(request)

        key = _client_key(request)
        allowed, remaining, retry_after = limiter.hit(key)
        if not allowed:
            window = int(limiter.window)
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "message": (
                            f"Rate limit exceeded: {limiter.limit} requests per "
                            f"{window}s. Retry in {retry_after:.1f}s."
                        ),
                        "type": "rate_limit_error",
                    }
                },
                headers={"Retry-After": str(int(retry_after) + 1)},
            )

        response = await call_next(request)
        reset = int(time.time() + limiter.window)
        response.headers["X-RateLimit-Limit"] = str(limiter.limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset)
        return response


def make_default_limiter() -> RateLimiter:
    """Limiter built from ``config.RATE_LIMIT_PER_MINUTE`` with a 60s window."""
    return RateLimiter(limit=config.RATE_LIMIT_PER_MINUTE, window=60.0)
