from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_kafka_consumer_and_ledger_are_gone():
    assert not (ROOT / "src" / "nba_predictor" / "events").exists()
    assert "confluent" not in (ROOT / "pyproject.toml").read_text()


def test_health_still_served_and_ledger_route_gone():
    from fastapi.testclient import TestClient

    from nba_predictor.service.app import app

    client = TestClient(app)
    assert client.get("/v1/health").status_code == 200
    assert client.get("/v1/ledger/summary").status_code == 404
