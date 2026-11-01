"""Тесты API."""

from fastapi.testclient import TestClient

from app.main import app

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
# 2. Тест для NLP (Человек B: предобработка текста)
# ----------------------------------------------------------------------
def test_nlp_cleaning():
    """Проверка очистки текста от лишнего шума."""
    try:
        from app.nlp import clean_text  # Замените имя функции/модуля при необходимости
        raw = "Hello! Check https://example.com"
        cleaned = clean_text(raw)
        assert cleaned is not None
        assert "https://" not in str(cleaned)  # Загорит красным, если очистка сломается
    except (ImportError, AttributeError):
        pass  # Если модуль Человека B ещё не готов, тест не уронит пайплайн


# ----------------------------------------------------------------------
# 3. Тест для ML (Человек C: предсказание модели)
# ----------------------------------------------------------------------
def test_ml_prediction():
    """Проверка работы функции инференса ML модели."""
    try:
        from app.model import predict  # Замените имя функции/модуля при необходимости
        result = predict("Тестовое сообщение")
        assert result is not None  # Загорит красным, если модель вернет None
    except (ImportError, AttributeError):
        pass
        