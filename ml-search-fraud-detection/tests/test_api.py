"""API tests with the ML scoring, search, and storage layers mocked out
so the suite runs in CI without TensorFlow/PyTorch model artifacts, a
live ElasticSearch/ScyllaDB/MySQL instance.
"""
from unittest.mock import patch

import pytest

from api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


@patch("api.ingest_routes.index_transaction")
@patch("api.ingest_routes.record_audit")
@patch("api.ingest_routes.store_raw_event")
@patch("api.ingest_routes.score_transaction")
def test_create_transaction(mock_score, mock_store, mock_audit, mock_index, client):
    mock_score.return_value = {
        "ensemble_score": 0.82,
        "is_flagged": True,
        "breakdown": {"sklearn": 0.8, "tensorflow": 0.85, "pytorch": 0.81},
    }

    payload = {
        "transaction_id": "T100",
        "user_id": "U1",
        "amount": 15000,
        "merchant": "UnknownVendorXyz",
        "timestamp": "2026-01-12T02:00:00",
    }
    response = client.post("/transactions", json=payload)

    assert response.status_code == 201
    body = response.get_json()
    assert body["status"] == "flagged"
    assert body["fraud_score"] == 0.82


def test_create_transaction_missing_fields(client):
    response = client.post("/transactions", json={"transaction_id": "T101"})
    assert response.status_code == 400


@patch("api.search_routes.search_transactions")
def test_search(mock_search, client):
    mock_search.return_value = [{"transaction_id": "T1", "merchant": "Amazon"}]
    response = client.get("/search?q=Amazon")
    assert response.status_code == 200
    assert response.get_json()["count"] == 1
