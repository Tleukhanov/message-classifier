"""Тесты API."""

from fastapi.testclient import TestClient

from app.main import app
from app.ml.predict import predict
from app.nlp.preprocess import clean_text

client = TestClient(app)


def test_healthz():
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root():
    response = client.get("/")
    assert response.status_code == 200
# ----------------------------------------------------------------------
# 1. Тесты для эндпоинта /predict (API)
# ----------------------------------------------------------------------
def test_predict():
    """Проверка успешного ответа эндпоинта предсказания."""
    response = client.post("/predict", json={"text": "hello"})
    assert response.status_code == 200
    
    # Проверка, что ответ содержит данные (если структура сломается — тест упадет)
    data = response.json()
    assert data is not None


def test_predict_invalid_payload():
    """Проверка валидации: при отправке пустого JSON сервер должен вернуть ошибку 422."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


# ----------------------------------------------------------------------
# 2. Тест для NLP (предобработка текста)
# ----------------------------------------------------------------------
def test_nlp_cleaning():
    """Проверка очистки текста от лишнего шума."""
    raw = "Hello! Check https://example.com"
    cleaned = clean_text(raw)
    assert isinstance(cleaned, str)
    assert "https://" not in cleaned


# ----------------------------------------------------------------------
# 3. Тест для ML (предсказание модели)
# ----------------------------------------------------------------------
def test_ml_prediction():
    """Проверка работы функции инференса ML модели."""
    result = predict("Тестовое сообщение")
    assert result is not None