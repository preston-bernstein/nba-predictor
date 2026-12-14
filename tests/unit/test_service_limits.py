"""Per-client rate limit and concurrency cap on /v1/predict."""

import asyncio

import httpx
import pytest
from fastapi import FastAPI

from nba_predictor.service.limits import LIMITED_PATH, PredictLimits, install_limits


def _app(limits: PredictLimits, gate: asyncio.Event | None = None) -> FastAPI:
    app = FastAPI()

    @app.get(LIMITED_PATH)
    async def predict() -> dict[str, bool]:
        if gate is not None:
            await gate.wait()
        return {"ok": True}

    @app.get("/v1/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    install_limits(app, limits)
    return app


def _client(app: FastAPI, host: str = "192.0.2.1") -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app, client=(host, 1234))
    return httpx.AsyncClient(transport=transport, base_url="http://t")


@pytest.mark.anyio
async def test_burst_over_rate_gets_429_with_retry_after():
    now = [100.0]
    limits = PredictLimits(rate_per_minute=60, burst=3, max_concurrent=10, clock=lambda: now[0])
    async with _client(_app(limits)) as c:
        codes = [(await c.get(LIMITED_PATH)).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        blocked = await c.get(LIMITED_PATH)
        assert int(blocked.headers["retry-after"]) >= 1
        now[0] += 2.0  # 60/min refills one token per second
        assert (await c.get(LIMITED_PATH)).status_code == 200


@pytest.mark.anyio
async def test_each_client_has_its_own_bucket():
    limits = PredictLimits(rate_per_minute=60, burst=1, max_concurrent=10, clock=lambda: 0.0)
    app = _app(limits)
    async with _client(app, "192.0.2.1") as a, _client(app, "192.0.2.2") as b:
        assert (await a.get(LIMITED_PATH)).status_code == 200
        assert (await a.get(LIMITED_PATH)).status_code == 429
        assert (await b.get(LIMITED_PATH)).status_code == 200


@pytest.mark.anyio
async def test_other_routes_are_not_limited():
    limits = PredictLimits(rate_per_minute=60, burst=1, max_concurrent=1, clock=lambda: 0.0)
    async with _client(_app(limits)) as c:
        codes = [(await c.get("/v1/health")).status_code for _ in range(5)]
        assert codes == [200] * 5


@pytest.mark.anyio
async def test_concurrency_cap_gives_503_with_retry_after():
    gate = asyncio.Event()
    limits = PredictLimits(rate_per_minute=6000, burst=100, max_concurrent=2, clock=lambda: 0.0)
    app = _app(limits, gate)
    async with _client(app) as c:
        held = [asyncio.create_task(c.get(LIMITED_PATH)) for _ in range(2)]
        await asyncio.sleep(0.05)
        over = await c.get(LIMITED_PATH)
        assert over.status_code == 503
        assert int(over.headers["retry-after"]) >= 1
        gate.set()
        assert [r.status_code for r in await asyncio.gather(*held)] == [200, 200]
        assert (await c.get(LIMITED_PATH)).status_code == 200


@pytest.mark.anyio
async def test_slot_is_released_when_the_handler_fails():
    app = FastAPI()

    @app.get(LIMITED_PATH)
    async def boom() -> None:
        raise RuntimeError("boom")

    install_limits(
        app, PredictLimits(rate_per_minute=6000, burst=100, max_concurrent=1, clock=lambda: 0.0)
    )
    async with _client(app) as c:
        for _ in range(3):
            with pytest.raises(RuntimeError):
                await c.get(LIMITED_PATH)


def test_bucket_table_stays_bounded():
    limits = PredictLimits(
        rate_per_minute=60, burst=1, max_concurrent=1, max_clients=4, clock=lambda: 0.0
    )
    for i in range(50):
        limits.take_token(f"192.0.2.{i}")
    assert len(limits._buckets) <= 4


def test_limits_from_env(monkeypatch):
    monkeypatch.setenv("PREDICT_RATE_PER_MINUTE", "12")
    monkeypatch.setenv("PREDICT_BURST", "5")
    monkeypatch.setenv("PREDICT_MAX_CONCURRENT", "3")
    limits = PredictLimits.from_env()
    assert (limits.rate_per_minute, limits.burst, limits.max_concurrent) == (12, 5, 3)


def test_bad_env_fails_loudly(monkeypatch):
    monkeypatch.setenv("PREDICT_BURST", "zero")
    with pytest.raises(ValueError, match="PREDICT_BURST"):
        PredictLimits.from_env()


def test_real_app_has_the_limits_installed():
    from nba_predictor.service.app import app

    assert any(m.cls.__name__ == "PredictLimitMiddleware" for m in app.user_middleware)


def test_zero_env_value_fails_loudly(monkeypatch):
    monkeypatch.setenv("PREDICT_MAX_CONCURRENT", "0")
    with pytest.raises(ValueError, match="at least 1"):
        PredictLimits.from_env()
