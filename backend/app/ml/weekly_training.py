"""Weekly retraining layer.

Every week the model retrains on accumulated product data stored in SQLite
(``messages`` table) and produces a challenger artifact:

* ``backend/data/models/model_challenger.joblib`` — joblib bundle
  ``{"version": "v3-challenger", "heads": {...}, "thresholds": {...}}``.
* ``backend/data/models/challenger_metadata.json`` — per-category metrics.

The per-category heads (TF-IDF + LogisticRegression) and the evaluation
helpers are reused from :mod:`app.ml.train`.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from app.ml.evaluate import binary_head_metrics, save_metadata
from app.ml.train import (
    CATEGORIES,
    _build_pipeline,
    _positive_scores,
    _select_threshold,
    _split_dataset,
)

logger = logging.getLogger(__name__)

#: This file lives at ``backend/app/ml/weekly_training.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "message_classifier.db"
DEFAULT_MODEL_PATH = BACKEND_DIR / "data" / "models" / "model_challenger.joblib"
CHALLENGER_METADATA_NAME = "challenger_metadata.json"

MIN_TOTAL_ROWS = 20
MIN_CLASS_ROWS = 5
TEST_SIZE = 0.2


def _load_messages(db_path: Path) -> list[tuple[str, str]]:
    """Load ``(text, label)`` pairs from the ``messages`` table.

    Direct sqlite3 is used because :func:`app.db.store.db_path` does not accept
    plain strings (it calls ``str.is_absolute`` on them).
    """

    with sqlite3.connect(str(db_path)) as conn:
        try:
            rows = conn.execute(
                "SELECT text, label FROM messages "
                "WHERE text IS NOT NULL AND label IS NOT NULL"
            ).fetchall()
        except sqlite3.OperationalError:
            logger.warning("messages table is missing in %s", db_path)
            return []

    cleaned: list[tuple[str, str]] = []
    for text, label in rows:
        text = str(text).strip()
        label = str(label).strip().lower()
        if text and label:
            cleaned.append((text, label))

    seen: set[str] = set()
    unique: list[tuple[str, str]] = []
    for text, label in cleaned:
        if text in seen:
            continue
        seen.add(text)
        unique.append((text, label))
    return unique


def _category_dataset(
    rows: list[tuple[str, str]], category: str
) -> tuple[list[tuple[str, str]], int, int]:
    """One-vs-rest binary dataset for a category: (rows, positives, negatives)."""

    positives = [(text, 1) for text, label in rows if label == category]
    negatives = [(text, 0) for text, label in rows if label != category]
    return positives + negatives, len(positives), len(negatives)


def _train_head(
    frame: pd.DataFrame, category: str
) -> tuple[object, float, dict]:
    """Train one head and return ``(pipeline, threshold, metrics)``."""

    X_train, X_val, X_test, y_train, y_val, y_test = _split_dataset(frame)

    candidate = _build_pipeline()
    candidate.fit(X_train, y_train)
    validation_scores = _positive_scores(candidate, X_val)
    threshold = _select_threshold(y_val, validation_scores)

    final = _build_pipeline()
    final.fit(
        [*X_train, *X_val],
        np.concatenate((y_train, y_val)),
    )
    test_scores = _positive_scores(final, X_test)
    metrics = binary_head_metrics(y_test, test_scores, threshold)
    metrics.update(
        {
            "train_size": int(len(X_train) + len(X_val)),
            "validation_size": len(X_val),
            "test_size": len(X_test),
        }
    )
    return final, threshold, metrics


def weekly_retrain(db_path=None, model_path=None) -> dict:
    """Retrain category heads on accumulated messages and save a challenger.

    Returns a dict with ``status``, ``categories``, ``metrics`` and ``paths``.
    When there is not enough labeled data (less than 20 total rows or any
    category with fewer than 5 samples in a class) returns
    ``status="skipped"`` with a ``reason``.
    """

    db_path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    metadata_path = model_path.parent / CHALLENGER_METADATA_NAME

    result = {
        "status": "skipped",
        "categories": [],
        "metrics": {},
        "paths": {"model": str(model_path), "metadata": str(metadata_path)},
    }

    rows = _load_messages(db_path)
    if len(rows) < MIN_TOTAL_ROWS:
        result["reason"] = (
            f"not enough labeled data: {len(rows)} rows (< {MIN_TOTAL_ROWS})"
        )
        logger.warning(result["reason"])
        return result

    category_frames: dict[str, list[tuple[str, int]]] = {}
    for category in CATEGORIES:
        frame, positives, negatives = _category_dataset(rows, category)
        if positives < MIN_CLASS_ROWS or negatives < MIN_CLASS_ROWS:
            result["status"] = "skipped"
            result["reason"] = (
                f"category {category} has too few samples: "
                f"{positives} positive, {negatives} negative "
                f"(< {MIN_CLASS_ROWS} per class)"
            )
            logger.warning(result["reason"])
            return result
        category_frames[category] = frame

    heads: dict[str, object] = {}
    thresholds: dict[str, float] = {}
    per_category: dict[str, dict] = {}

    for category, frame in category_frames.items():
        dataframe = pd.DataFrame(frame, columns=["text", "label"])
        head, threshold, metrics = _train_head(dataframe, category)
        heads[category] = head
        thresholds[category] = threshold
        per_category[category] = metrics
        logger.info(
            "%s: threshold=%.2f precision=%.3f recall=%.3f f1=%.3f",
            category,
            threshold,
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )

    trained_at = datetime.now(UTC).isoformat()
    bundle = {
        "version": "v3-challenger",
        "heads": heads,
        "thresholds": thresholds,
        "categories": list(heads),
        "trained_at": trained_at,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    logger.info("Челленджер сохранен: %s", model_path)

    accuracy_mean = float(np.mean([metrics["accuracy"] for metrics in per_category.values()]))
    f1_macro = float(np.mean([metrics["f1"] for metrics in per_category.values()]))
    metadata = {
        "model_version": "v3-challenger",
        "categories": list(heads),
        "metrics": per_category,
        "thresholds": thresholds,
        "accuracy": accuracy_mean,
        "f1_macro": f1_macro,
        "db_path": str(db_path),
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
        "split": "stratified train/validation/test per category",
    }
    save_metadata(metadata, path=metadata_path)
    logger.info("Метаданные челленджера сохранены: %s", metadata_path)

    result.update(
        {
            "status": "trained",
            "categories": list(heads),
            "metrics": per_category,
            "trained_at": trained_at,
        }
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    weekly_retrain()
