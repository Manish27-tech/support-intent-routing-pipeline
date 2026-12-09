from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import create_app


@pytest.fixture()
def client(model_file):
    return TestClient(create_app(model_file))


def test_health_and_classes(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert client.get("/api/classes").json()["classes"]["0"] == "billing"


def test_model_info_and_examples(client):
    info = client.get("/api/model").json()
    assert info["best_model"] == "logistic_regression"
    assert len(info["examples"]) >= 4
    assert client.get("/api/examples").json()["examples"]


def test_predict_text(client):
    response = client.post(
        "/api/predict",
        json={"text": "My parcel is late and tracking has not updated for five days."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"] in {"billing", "shipping", "account", "technical"}
    assert 0 <= body["confidence"] <= 1


def test_predict_batch(client):
    response = client.post(
        "/api/predict/batch",
        json={"texts": ["I need a refund for my invoice.", "The app crashes on upload."]},
    )
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2


def test_validation_errors(client):
    short = client.post("/api/predict", json={"text": "hi"})
    blank = client.post("/api/predict", json={"text": "   "})
    empty_batch = client.post("/api/predict/batch", json={"texts": []})
    blank_batch = client.post("/api/predict/batch", json={"texts": ["   "]})
    assert short.status_code == 422
    assert blank.status_code == 400
    assert empty_batch.status_code == 422
    assert blank_batch.status_code == 400


def test_index_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "ROUTER" in response.text.upper()
