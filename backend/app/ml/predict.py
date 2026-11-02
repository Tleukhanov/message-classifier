"""Инференс: загрузка модели и предсказание."""

import os

import joblib

from app.config import settings


def load_model():
    model_path = os.path.join(
        settings.model_dir, f"model_{settings.model_version}.joblib"
    )
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)


def predict(text: str) -> dict:
    model = load_model()
    if model is None:
        return {"label": "unknown", "confidence": 0.0, "error": "model not found"}
    # TODO: предобработка + векторизация + predict_proba
    return {"label": "placeholder", "confidence": 0.0}
