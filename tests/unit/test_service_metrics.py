"""The service serves Prometheus metrics for its requests; its SLO names a metric that exists."""

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from nba_predictor.service.app import app

ROOT = Path(__file__).resolve().parents[2]


def metrics_text(client: TestClient) -> str:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return response.text


def test_metrics_count_requests_by_route_and_status():
    client = TestClient(app)
    client.get("/v1/health")
    text = metrics_text(client)
    assert 'nba_predictor_http_requests_total{method="GET",route="/health",status="200"}' in text
    assert "nba_predictor_http_request_duration_seconds_bucket" in text


def test_an_unmatched_path_uses_one_label_not_the_raw_path():
    client = TestClient(app)
    client.get("/no/such/path/secret-entity")
    text = metrics_text(client)
    assert "secret-entity" not in text
    assert 'route="unmatched"' in text


def test_the_metrics_route_does_not_count_itself():
    client = TestClient(app)
    metrics_text(client)
    assert 'route="/metrics"' not in metrics_text(client)


def test_slo_file_names_the_request_counter():
    slo = yaml.safe_load((ROOT / "observability" / "slo.yaml").read_text())
    assert slo["service"] == "nba-predictor"
    metrics = {o["metric"] for o in slo["objectives"]}
    assert "nba_predictor_http_requests_total" in metrics
