"""Per-client rate limit and a concurrency cap for `/v1/predict`.

One request replays Elo and runs the model, so a flood from one caller can starve the rest.
The limit is in the app so it holds wherever the service runs. The client is the peer address:
`X-Forwarded-For` is never read, because any caller can forge it.
"""

from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import FastAPI
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

LIMITED_PATH = "/v1/predict"
MAX_CLIENTS = 1024
UNKNOWN_CLIENT = "unknown"


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


@dataclass
class PredictLimits:
    """Token buckets per client plus one shared in-flight counter."""

    rate_per_minute: int = 60
    burst: int = 10
    max_concurrent: int = 8
    max_clients: int = MAX_CLIENTS
    clock: Callable[[], float] = time.monotonic
    in_flight: int = 0
    _buckets: OrderedDict[str, tuple[float, float]] = field(default_factory=OrderedDict)

    @classmethod
    def from_env(cls) -> PredictLimits:
        return cls(
            rate_per_minute=_env_int("PREDICT_RATE_PER_MINUTE", 60),
            burst=_env_int("PREDICT_BURST", 10),
            max_concurrent=_env_int("PREDICT_MAX_CONCURRENT", 8),
        )

    def take_token(self, client: str) -> int:
        """Spend one token. Returns 0 if allowed, else the seconds to wait."""
        now = self.clock()
        per_second = self.rate_per_minute / 60.0
        tokens, last = self._buckets.pop(client, (float(self.burst), now))
        tokens = min(float(self.burst), tokens + (now - last) * per_second)
        allowed = tokens >= 1.0
        self._buckets[client] = (tokens - 1.0 if allowed else tokens, now)
        while len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)  # drop the least recently seen client
        return 0 if allowed else max(1, math.ceil((1.0 - tokens) / per_second))


class PredictLimitMiddleware:
    """Pure ASGI, so the response body is never buffered."""

    def __init__(self, app: ASGIApp, limits: PredictLimits) -> None:
        self.app = app
        self.limits = limits

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] != LIMITED_PATH:
            await self.app(scope, receive, send)
            return
        client = (scope.get("client") or (UNKNOWN_CLIENT, 0))[0]
        wait = self.limits.take_token(client)
        if wait:
            await _rejection(429, "rate limit exceeded", wait)(scope, receive, send)
            return
        if self.limits.in_flight >= self.limits.max_concurrent:
            await _rejection(503, "server busy", 1)(scope, receive, send)
            return
        self.limits.in_flight += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.limits.in_flight -= 1


def _rejection(status: int, detail: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        {"detail": detail}, status_code=status, headers={"Retry-After": str(retry_after)}
    )


def install_limits(app: FastAPI, limits: PredictLimits | None = None) -> None:
    app.add_middleware(PredictLimitMiddleware, limits=limits or PredictLimits.from_env())
