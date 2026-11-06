"""Weekly retraining layer.

Trains per-category *challenger* heads from the labeled messages stored in
SQLite (the ``messages`` table created by the ingestion layer) and persists a
joblib bundle next to ``model_path``. The production artifact
(``model_v2.joblib``) is never touched.

The module is usable both as a library::

    from app.ml.weekly_training import weekly_retrain
    result = weekly_retrain(
        db_path="data/message_classifier.db",
        model_path="data/models/model_challenger.joblib",
    )

and as a CLI entrypoint::

    cd backend
    python -m app.ml.weekly_training
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

#: This file lives at ``backend/app/ml/weekly_training.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "message_classifier.db"
DEFAULT_MODEL_PATH = (
    BACKEND_DIR / "data" / "models" / "model_challenger.joblib"
)

CATEGORIES: tuple[str, ...] = ("spam", "threat", "manipulation", "abuse")
HAM_LABEL = "ham"
RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.25  # of the remaining rows -> 60/20/20 overall
MIN_TOTAL_ROWS = 20
MIN_CLASS_ROWS = 5
DEFAULT_THRESHOLD = 0.5
BUNDLE_VERSION = "v3-challenger"

logger = logging.getLogger(__name__)


def _load_messages(db_path: Path) -> pd.DataFrame:
    """Read labeled messages from the ingestion SQLite database."""
    with sqlite3.connect(str(db_path)) as conn:
        frame = pd.read_sql_query(
            "SELECT text, label FROM messages "
            "WHERE text IS NOT NULL AND label IS NOT NULL",
            conn,
        )
    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    frame = frame[(frame["text"] != "") & (frame["label"] != "")]
    return frame.drop_duplicates(subset=["text"]).reset_index(drop=True)


def _category_dataset(frame: pd.DataFrame, category: str) -> pd.DataFrame:
    """One head's dataset: category rows as positives, ham rows as negatives."""

    positives = frame[frame["label"] == category][["text"]].copy()
    positives["label"] = 1
    ham = frame[frame["label"] == HAM_LABEL][["text"]].copy()
    ham["label"] = 0
    combined = pd.concat([positives, ham], ignore_index=True)
    return combined.drop_duplicates(subset=["text"]).reset_index(drop=True)


def _build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    max_iter=1000,
                ),
            ),
        ]
    )


def _positive_scores(pipeline: Pipeline, texts) -> np.ndarray:
    probabilities = pipeline.predict_proba(texts)
    classes = list(pipeline.classes_)
    index = classes.index(1) if 1 in classes else len(classes) - 1
    return probabilities[:, index]


def _select_threshold(y_true, probabilities) -> float:
    """Pick the validation threshold that maximises positive-class F1."""

    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if len(set(truth.tolist())) < 2:
        return DEFAULT_THRESHOLD

    candidates = np.unique(
        np.concatenate((np.linspace(0.05, 0.95, 19), np.unique(scores)))
    )
    best_threshold = DEFAULT_THRESHOLD
    best_key: tuple[float, float] | None = None
    for threshold in candidates:
        predicted = (scores >= float(threshold)).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            truth, predicted, average="binary", zero_division=0
        )
        key = (float(f1), -abs(float(threshold) - DEFAULT_THRESHOLD))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return round(best_threshold, 4)


def _head_metrics(y_true, scores, threshold: float) -> dict:
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = (scores >= float(threshold)).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )
    accuracy = accuracy_score(truth, predicted)

    if len(set(truth.tolist())) < 2:
        roc_auc: float | None = None
    else:
        roc_auc = float(roc_auc_score(truth, scores))

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "accuracy": float(accuracy),
        "threshold": float(threshold),
    }


def _train_head(frame: pd.DataFrame, category: str):
    """Train one challenger head; return ``(pipeline, threshold, metrics)``."""

    dataset = _category_dataset(frame, category)
    X_train, X_test, y_train, y_test = train_test_split(
        dataset["text"].tolist(),
        dataset["label"].to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=dataset["label"],
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train,
    )

    pipeline = _build_pipeline()
    pipeline.fit(X_train, y_train)
    threshold = _select_threshold(y_val, _positive_scores(pipeline, X_val))

    final = _build_pipeline()
    final.fit([*X_train, *X_val], np.concatenate((y_train, y_val)))
    test_scores = _positive_scores(final, X_test)

    metrics = _head_metrics(y_test, test_scores, threshold)
    metrics.update(
        {
            "train_size": len(X_train) + len(X_val),
            "validation_size": len(X_val),
            "test_size": len(X_test),
        }
    )
    return final, threshold, metrics


def _skipped(reason: str, model_path: Path) -> dict:
    return {
        "status": "skipped",
        "reason": reason,
        "categories": [],
        "metrics": {},
        "paths": {
            "model": str(model_path),
            "metadata": str(model_path.parent / "challenger_metadata.json"),
        },
    }


def weekly_retrain(
    db_path: str | Path = DEFAULT_DB_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict:
    """Retrain challenger heads from labeled messages.

    Returns a dict with ``status`` (``"trained"`` or ``"skipped"``),
    ``reason``, ``categories``, ``metrics`` and ``paths``. When skipped, no
    model artifact is created.
    """

    db_path = Path(db_path)
    model_path = Path(model_path)

    if not db_path.is_file():
        return _skipped(f"database not found: {db_path}", model_path)

    frame = _load_messages(db_path)

    if len(frame) < MIN_TOTAL_ROWS:
        return _skipped(
            f"only {len(frame)} labeled messages, "
            f"need at least {MIN_TOTAL_ROWS}",
            model_path,
        )

    category_counts = {
        category: int((frame["label"] == category).sum())
        for category in CATEGORIES
    }
    missing = [
        category
        for category in CATEGORIES
        if category_counts[category] < MIN_CLASS_ROWS
    ]
    if missing:
        return _skipped(
            "too few labeled samples for: " + ", ".join(missing),
            model_path,
        )

    heads: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    per_category: dict[str, dict] = {}

    for category in CATEGORIES:
        head, threshold, metrics = _train_head(frame, category)
        heads[category] = head
        thresholds[category] = threshold
        per_category[category] = metrics

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": BUNDLE_VERSION,
        "heads": heads,
        "thresholds": thresholds,
        "categories": list(heads),
    }
    joblib.dump(bundle, model_path, compress=3)

    metadata_path = model_path.parent / "challenger_metadata.json"
    metadata = {
        "model_version": BUNDLE_VERSION,
        "categories": list(heads),
        "metrics": per_category,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    logger.info(
        "Weekly retraining finished: %d heads -> %s", len(heads), model_path
    )
    return {
        "status": "trained",
        "reason": "",
        "categories": list(heads),
        "metrics": per_category,
        "paths": {
            "model": str(model_path),
            "metadata": str(metadata_path),
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    result = weekly_retrain(DEFAULT_DB_PATH, DEFAULT_MODEL_PATH)
    logger.info("weekly_retrain: %s", result["status"])
    if result["status"] == "trained":
        logger.info("categories: %s", ", ".join(result["categories"]))


if __name__ == "__main__":
    main()
