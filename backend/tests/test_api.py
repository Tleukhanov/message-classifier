"""API, inference, health, and grounded explanation tests."""

from fastapi.testclient import TestClient

import app.llm.explain as explain_module
from app.config import settings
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
    assert data["llm"]["provider"] == "openai_compatible"


def test_root_serves_frontend():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "message-classifier" in response.text
    assert 'id="predict"' in response.text


def test_predict_returns_real_label_confidence_and_tokens():
    response = client.post("/predict", json={"text": "WIN a free prize now!!!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in {"spam", "ham"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["top_tokens"], list)
    assert data["top_tokens"]
    assert {"token", "contribution", "direction"} <= set(data["top_tokens"][0])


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
    assert result["top_tokens"]


def test_explain_uses_deterministic_fallback_without_key():
    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert data["fallback_reason"] == "no_api_key"
    assert len(data["reasons"]) >= 2
    assert "не является доказательством" in data["summary"]


def test_explain_uses_llm_when_configured(monkeypatch):
    async def fake_chat(_messages):
        return {
            "summary": (
                "Модель считает сообщение spam из-за слов free и prize. "
                "Это статистический сигнал, он не является доказательством."
            ),
            "reasons": [
                "Слово free часто встречается в spam.",
                "Слово prize усиливает спам-признаки.",
                "Решение основано на совокупности признаков.",
            ],
        }

    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_provider", "test-provider")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    monkeypatch.setattr(explain_module, "chat_json", fake_chat)

    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "llm"
    assert data["provider"] == "test-provider"
    assert data["model"] == "test-model"
    assert data["reasons"]


def test_explain_falls_back_on_accusation(monkeypatch):
    async def fake_chat(_messages):
        return {
            "summary": (
                "Этот отправитель — мошенник, и это не является доказательством."
            ),
            "reasons": ["Плохой текст.", "Плохие слова."],
        }

    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(explain_module, "chat_json", fake_chat)

    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert data["fallback_reason"] == "llm_unavailable"
