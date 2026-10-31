"""Оценка модели: метрики, confusion matrix, кривые переобучения.

Задача C2 (ML): реализовать evaluate() ниже.
Задача C3 (ML): реализовать learning_curve_plot() — train vs test при разных C.
Задача C4 (ML): записать metadata.json в backend/data/models/.
Графики сохранять в reports/ (папка создаётся при первом запуске).
"""

"""Оценка модели: метрики, confusion matrix, кривые переобучения."""

"""Оценка модели: метрики, confusion matrix, кривые переобучения."""

import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split


def load_dataset():
    """Общая функция загрузки и разделения датасета без дублирования."""
    data_path = "backend/data/raw/spam.csv"
    if not os.path.exists(data_path):
        return None, None, None, None

    df = pd.read_csv(data_path, encoding="latin-1")
    if "v1" in df.columns and "v2" in df.columns:
        df = df[["v1", "v2"]]
        df.columns = ["label", "text"]
    else:
        df = df.iloc[:, :2]
        df.columns = ["label", "text"]

    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    return train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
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

    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/confusion_matrix.png")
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

    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/regularization.png")
    plt.close()
    print("График регуляризации сохранен в reports/regularization.png")


def save_metadata(metrics: dict, path: str = "backend/data/models/metadata.json"):
    """Записать метрики и параметры модели в JSON."""
    metadata = {
        "model_version": "v1",
        "dataset": "SMS Spam Collection",
        "accuracy": metrics.get("accuracy"),
        "f1_macro": metrics.get("f1_macro"),
        "train_size": metrics.get("train_size", 4000),
        "test_size": metrics.get("test_size", 1000),
    }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"Метаданные успешно сохранены в {path}")

 
if __name__ == "__main__":
    print("Модуль оценки готов к использованию.") 