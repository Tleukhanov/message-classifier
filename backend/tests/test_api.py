"""Тесты API, инференса и health-метаданных."""

from fastapi.testclient import TestClient

from app.main import app
from app.ml.predict import predict

client = TestClient(app)


def test_healthz_reports_model_and_metrics():
    response = client.get("/healthz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_version"] == "v1"
    assert data["model_loaded"] is True
    assert 0.0 <= data["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= data["metrics"]["f1_macro"] <= 1.0
    assert data["metrics"]["train_size"] > 0
    assert data["metrics"]["test_size"] > 0


def test_root_serves_frontend():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "message-classifier" in response.text
    assert 'id="predict"' in response.text


def test_predict_returns_real_label_and_confidence():
    response = client.post("/predict", json={"text": "hello, are we meeting today?"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in {"spam", "ham"}
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_invalid_payload():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_returns_503_when_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("app.config.settings.model_dir", str(tmp_path))

    response = client.post("/predict", json={"text": "hello"})

    assert response.status_code == 503
    assert response.json()["detail"] == "model not found"


def test_ml_prediction_direct_call():
    result = predict("WIN a free prize now!!!")
    assert result["label"] in {"spam", "ham"}
    assert 0.0 <= result["confidence"] <= 1.0
