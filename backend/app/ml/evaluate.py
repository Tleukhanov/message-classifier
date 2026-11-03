"""Оценка модели: метрики, confusion matrix, кривые переобучения."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

#: This file lives at ``backend/app/ml/evaluate.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent
DATA_PATH = BACKEND_DIR / "data/raw/spam.csv"
DEFAULT_METADATA_PATH = BACKEND_DIR / "data/models/metadata.json"


def load_dataset():
    """Общая функция загрузки и разделения датасета без дублирования."""
    if not DATA_PATH.is_file():
        return None, None, None, None

    df = pd.read_csv(DATA_PATH, encoding="latin-1")
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]]
        df.columns = ["label", "text"]
    else:
        df = df.iloc[:, :2]
        df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["label", "text"])

    return train_test_split(
        df["text"], df["label"].astype(int), test_size=0.2, random_state=42, stratify=df["label"]
    )


def evaluate(model, X_test, y_test):
    """Посчитать accuracy, F1-macro, classification report, сохранить confusion matrix."""
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Accuracy: {acc:.4f}, F1-macro: {f1:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(reports_dir / "confusion_matrix.png")
    plt.close()

    return {"accuracy": float(acc), "f1_macro": float(f1)}


def learning_curve_plot(C_values: list[float]):
    """Для каждого C обучить модель и построить train vs test accuracy."""
    X_train, X_test, y_train, y_test = load_dataset()
    if X_train is None:
        print("Датасет не найден для кривых обучения.")
        return

    vectorizer = TfidfVectorizer(stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    train_accs = []
    test_accs = []

    for c in C_values:
        clf = LogisticRegression(
            C=c, class_weight="balanced", random_state=42, max_iter=1000
        )
        clf.fit(X_train_vec, y_train)

        train_acc = accuracy_score(y_train, clf.predict(X_train_vec))
        test_acc = accuracy_score(y_test, clf.predict(X_test_vec))

        train_accs.append(train_acc)
        test_accs.append(test_acc)

    plt.figure(figsize=(8, 5))
    plt.plot(C_values, train_accs, marker="o", label="Train Accuracy")
    plt.plot(C_values, test_accs, marker="s", label="Test Accuracy")
    plt.xscale("log")
    plt.xlabel("Regularization parameter C (log scale)")
    plt.ylabel("Accuracy")
    plt.title("Effect of Regularization (L2) on Overfitting")
    plt.legend()
    plt.grid(True)

    reports_dir = REPO_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(reports_dir / "regularization.png")
    plt.close()
    print("График регуляризации сохранен в reports/regularization.png")


def binary_head_metrics(
    y_true, probabilities, threshold: float
) -> dict[str, float | int | None]:
    """Метрики одного бинарного head при выбранном пороге.

    ``probabilities`` — вероятность положительного класса (1), а не результат
    ``predict()``: порог выбирается отдельно, поэтому метрики считаем сами.
    """

    import numpy as np

    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    predicted = (scores >= float(threshold)).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )
    support = int(truth.sum())
    accuracy = accuracy_score(truth, predicted)

    roc_auc: float | None
    if len(set(truth.tolist())) < 2:
        roc_auc = None
    else:
        roc_auc = float(roc_auc_score(truth, scores))

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "accuracy": float(accuracy),
        "support": int(support),
        "negatives": int(len(truth) - support),
        "threshold": float(threshold),
    }


def save_metadata(metadata: dict, path: str | Path | None = None):
    """Записать готовую структуру метаданных в JSON.

    Метаданные v2 (per-category metrics, thresholds) собираются в
    ``app.ml.train``; здесь только добавляем версию sklearn и сохраняем.
    """
    target = Path(path) if path is not None else DEFAULT_METADATA_PATH
    payload = dict(metadata)
    payload.setdefault("sklearn_version", sklearn.__version__)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=4) + "\n", encoding="utf-8")
    print(f"Метаданные сохранены: {target}")


if __name__ == "__main__":
    print("Модуль оценки готов к использованию.")
