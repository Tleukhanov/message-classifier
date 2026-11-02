"""Обучение модели: LogisticRegression на TF-IDF.

Задача C1 (ML): реализовать train() по шагам ниже.
Данные: backend/data/raw/spam.csv (колонки v1 = метка ham/spam, v2 = текст).
Метки ham/spam остаются как есть (английские), в интерфейсе переводятся отдельно.
"""

"""Обучение модели: LogisticRegression на TF-IDF."""

import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.ml.evaluate import evaluate, save_metadata


def train():
    """Обучить модель и сохранить её в backend/data/models/model_v1.joblib."""

    data_path = "backend/data/raw/spam.csv"
    df = pd.read_csv(data_path, encoding="latin-1")

    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]]
        df.columns = ["label", "text"]
    else:
        df = df.iloc[:, :2]
        df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    X = df["text"]
    y = df["label"]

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

    os.makedirs("backend/data/models", exist_ok=True)
    joblib.dump(model, "backend/data/models/model_v1.joblib")
    print("Модель успешно обучена и сохранена!")

    metrics = evaluate(model, X_test, y_test)
    metrics["train_size"] = len(X_train)
    metrics["test_size"] = len(X_test)
    save_metadata(metrics)

    return model, X_test, y_test


if __name__ == "__main__":
    train()
