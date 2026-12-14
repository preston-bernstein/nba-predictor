"""Prometheus metrics for the service's own requests. `metrics_response` serves /metrics."""

import time
from collections.abc import Awaitable, Callable

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.requests import Request
from starlette.responses import Response

METRICS_PATH = "/metrics"
UNMATCHED = "unmatched"

REQUESTS = Counter(
    "nba_predictor_http_requests_total",
    "HTTP requests by method, route template and status code",
    ["method", "route", "status"],
)
LATENCY = Histogram(
    "nba_predictor_http_request_duration_seconds",
    "HTTP request latency by route template",
    ["route"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)


def route_label(request: Request) -> str:
    """The route template (relative to its router prefix). A raw path would make a series per id."""
    route = request.scope.get("route")
    return getattr(route, "path", UNMATCHED)


async def record_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    if request.url.path == METRICS_PATH:
        return await call_next(request)
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        label = route_label(request)
        REQUESTS.labels(request.method, label, str(status)).inc()
        LATENCY.labels(label).observe(time.perf_counter() - started)


async def metrics_response(request: Request) -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
