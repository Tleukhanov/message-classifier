"""Обучение модели: LogisticRegression на TF-IDF.

Данные: ``backend/data/raw/spam.csv`` (колонки v1 = метка ham/spam, v2 = текст).
Модель сохраняется в ``backend/data/models/model_v1.joblib``; метрики — в
``backend/data/models/metadata.json``.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.ml.evaluate import evaluate, save_metadata

#: This file lives at ``backend/app/ml/train.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BACKEND_DIR / "data/raw/spam.csv"
MODEL_PATH = BACKEND_DIR / "data/models/model_v1.joblib"
METADATA_PATH = BACKEND_DIR / "data/models/metadata.json"


def train():
    """Обучить модель, сохранить joblib и метрики; вернуть model/X_test/y_test."""

    df = pd.read_csv(DATA_PATH, encoding="latin-1")

    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]]
        df.columns = ["label", "text"]
    else:
        df = df.iloc[:, :2]
        df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label", "text"])

    X = df["text"]
    y = df["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", random_state=42),
            ),
        ]
    )

    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Модель обучена и сохранена: {MODEL_PATH}")

    metrics = evaluate(model, X_test, y_test)
    metrics["train_size"] = len(X_train)
    metrics["test_size"] = len(X_test)
    save_metadata(metrics, path=METADATA_PATH)

    return model, X_test, y_test


if __name__ == "__main__":
    train()
