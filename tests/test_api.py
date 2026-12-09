from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["tickets_loaded"] == 500


def test_anomalies_endpoint(client):
    resp = client.get("/anomalies")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] > 0
    assert all(a["anomaly_type"] in ("long_resolution_time", "long_response_time", "stale_high_priority") for a in body["anomalies"])


def test_anomalies_endpoint_filters_by_type(client):
    resp = client.get("/anomalies", params={"anomaly_type": "stale_high_priority"})
    assert resp.status_code == 200
    body = resp.json()
    assert all(a["anomaly_type"] == "stale_high_priority" for a in body["anomalies"])


def test_tickets_endpoint_pagination_and_filter(client):
    resp = client.get("/tickets", params={"status": "Open", "limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["tickets"]) == 5
    assert all(t["status"] == "Open" for t in body["tickets"])
    assert body["total"] == 111  # known from the dataset


def test_stats_endpoint(client):
    resp = client.get("/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_tickets"] == 500
    assert set(body["by_status"].keys()) == {"Open", "Resolved", "Escalated"}


def test_query_endpoint_with_mocked_llm(client):
    from app.llm.base import LLMProvider

    class StubProvider(LLMProvider):
        def __init__(self):
            self.responses = [
                '{"sql": "SELECT COUNT(*) AS n FROM tickets WHERE status = \'Open\'"}',
            ]

        def complete(self, system_prompt, user_prompt, max_new_tokens=256):
            return self.responses.pop(0)

    with patch("app.nlq.get_provider", return_value=StubProvider()):
        resp = client.post("/query", json={"question": "How many tickets are open?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["rows"] == [{"n": 111}]
    assert body["row_count"] == 1


def test_query_endpoint_rejects_empty_question(client):
    resp = client.post("/query", json={"question": ""})
    assert resp.status_code == 422  # pydantic min_length validation
