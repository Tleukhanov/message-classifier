"""Train per-category binary heads (multi-label v2).

Each category gets its own TF-IDF + LogisticRegression pipeline:

* ``spam`` — the existing SMS Spam Collection (ham + spam rows);
* ``threat`` / ``manipulation`` / ``abuse`` — positives from
  ``data/external/<category>.csv`` plus ham SMS rows as negatives.

The trained heads are saved together in ``data/models/model_v2.joblib`` as
``{"version": "v2", "heads": {...}, "thresholds": {...}}``. Per-category
metrics and thresholds go to ``data/models/metadata.json``.

Each head uses a stratified train/validation/test split. The decision threshold
is chosen on validation by maximising positive-class F1, then the final head is
refitted on train+validation and evaluated once on the untouched test split.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.ml.evaluate import binary_head_metrics, save_metadata

logger = logging.getLogger(__name__)

#: This file lives at ``backend/app/ml/train.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BACKEND_DIR / "data/raw/spam.csv"
EXTERNAL_DIR = BACKEND_DIR / "data/external"
MODEL_PATH = BACKEND_DIR / "data/models/model_v2.joblib"
METADATA_PATH = BACKEND_DIR / "data/models/metadata.json"

CATEGORIES: tuple[str, ...] = ("spam", "threat", "manipulation", "abuse")
EXTERNAL_FILES = {category: EXTERNAL_DIR / f"{category}.csv" for category in CATEGORIES}

RANDOM_STATE = 42
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.25  # of the remaining rows -> 60/20/20 overall
MIN_TOTAL_ROWS = 20
MIN_CLASS_ROWS = 5
DEFAULT_THRESHOLD = 0.5


def _read_csv(path: Path) -> pd.DataFrame:
    """Read UTF-8 first, but keep the latin-1 fallback used by spam.csv."""

    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"could not decode {path}") from last_error


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame = frame.dropna(subset=["label", "text"])
    frame = frame[frame["text"] != ""]
    frame["label"] = frame["label"].astype(int)
    return frame.drop_duplicates(subset=["text"]).reset_index(drop=True)


def load_spam_dataset() -> pd.DataFrame:
    """Load the binary SMS dataset as ``text``/``label`` with 0=ham, 1=spam."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"spam dataset not found: {DATA_PATH}")

    frame = _read_csv(DATA_PATH)
    if "v1" in frame.columns and "v2" in frame.columns:
        frame = frame[["v1", "v2"]]
        frame.columns = ["label", "text"]
    else:
        frame = frame.iloc[:, :2]
        frame.columns = ["label", "text"]

    frame["label"] = frame["label"].map({"ham": 0, "spam": 1})
    return _clean_frame(frame)


def load_external_dataset(category: str, path: Path | None = None) -> pd.DataFrame:
    """Load ``<category>.csv`` with the shared ``text,label,source`` schema."""

    source_path = path or EXTERNAL_FILES[category]
    frame = _read_csv(source_path)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ValueError(
            f"{source_path} is missing required columns: {sorted(missing)}"
        )

    working = frame[["text", "label"]].copy()
    working["source"] = (
        frame["source"].astype(str) if "source" in frame.columns else category
    )
    return _clean_frame(working)


def _category_dataset(
    category: str, spam: pd.DataFrame
) -> tuple[pd.DataFrame | None, list[str]]:
    """Build one head's dataset: category rows plus ham negatives."""

    if category == "spam":
        return spam.copy(), ["data/raw/spam.csv"]

    path = EXTERNAL_FILES[category]
    if not path.is_file():
        logger.warning("Skipping category %s: %s is missing", category, path)
        return None, []

    external = load_external_dataset(category, path)
    ham = spam[spam["label"] == 0][["text", "label"]].copy()
    ham["source"] = "data/raw/spam.csv:ham"

    combined = pd.concat([external[["text", "label", "source"]], ham], ignore_index=True)
    combined = combined.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return combined, [f"data/external/{category}.csv", "data/raw/spam.csv:ham"]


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
        # Ties go to the threshold closest to the documented 0.5 default.
        key = (float(f1), -abs(float(threshold) - DEFAULT_THRESHOLD))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
    return round(best_threshold, 4)


def _split_dataset(frame: pd.DataFrame):
    texts = frame["text"].tolist()
    labels = frame["label"].astype(int).to_numpy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        texts,
        labels,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _holdout_metrics(category: str, head: Pipeline, threshold: float):
    """Score an optional article-disjoint holdout for a category."""

    path = EXTERNAL_DIR / "holdout" / f"{category}.csv"
    if not path.is_file():
        return None
    frame = load_external_dataset(category, path)
    if frame.empty or frame["label"].nunique() < 2:
        return None
    scores = _positive_scores(head, frame["text"].tolist())
    metrics = binary_head_metrics(frame["label"].to_numpy(), scores, threshold)
    metrics["rows"] = len(frame)
    return metrics


def _sufficient(frame: pd.DataFrame, category: str) -> bool:
    positives = int((frame["label"] == 1).sum())
    negatives = int((frame["label"] == 0).sum())
    if len(frame) < MIN_TOTAL_ROWS or min(positives, negatives) < MIN_CLASS_ROWS:
        logger.warning(
            "Skipping category %s: %d rows (%d positive, %d negative) is too "
            "small for a stratified 60/20/20 split",
            category,
            len(frame),
            positives,
            negatives,
        )
        return False
    return True


def train():
    """Train all available category heads; return ``(bundle, metadata)``."""

    spam = load_spam_dataset()

    heads: dict[str, Pipeline] = {}
    thresholds: dict[str, float] = {}
    per_category: dict[str, dict] = {}
    sources: dict[str, list[str]] = {}

    for category in CATEGORIES:
        frame, category_sources = _category_dataset(category, spam)
        if frame is None or not _sufficient(frame, category):
            continue

        X_train, X_val, X_test, y_train, y_val, y_test = _split_dataset(frame)

        candidate = _build_pipeline()
        candidate.fit(X_train, y_train)
        validation_scores = _positive_scores(candidate, X_val)
        threshold = _select_threshold(y_val, validation_scores)

        # Refit on train+validation; the test split stays untouched until the
        # final metric calculation.
        final = _build_pipeline()
        final.fit(
            [*X_train, *X_val],
            np.concatenate((y_train, y_val)),
        )
        test_scores = _positive_scores(final, X_test)

        metrics = binary_head_metrics(y_test, test_scores, threshold)
        metrics.update(
            {
                "train_size": len(X_train) + len(X_val),
                "validation_size": len(X_val),
                "test_size": len(X_test),
                "sources": category_sources,
            }
        )
        holdout = _holdout_metrics(category, final, threshold)
        if holdout is not None:
            metrics["holdout"] = holdout

        heads[category] = final
        thresholds[category] = threshold
        per_category[category] = metrics
        sources[category] = category_sources
        print(
            f"{category}: threshold={threshold:.2f} "
            f"precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} "
            f"roc_auc={metrics['roc_auc']}"
        )

    missing = [category for category in CATEGORIES if category not in heads]
    if missing:
        raise RuntimeError(
            "missing category heads: "
            + ", ".join(missing)
            + "; run backend/scripts/prepare_external_data.py first"
        )

    trained_at = datetime.now(UTC).isoformat()
    bundle = {
        "version": "v2",
        "heads": heads,
        "thresholds": thresholds,
        "categories": list(heads),
        "trained_at": trained_at,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    print(f"Модель обучена и сохранена: {MODEL_PATH}")

    accuracy_mean = float(
        np.mean([metrics["accuracy"] for metrics in per_category.values()])
    )
    f1_macro = float(np.mean([metrics["f1"] for metrics in per_category.values()]))
    metadata = {
        "model_version": "v2",
        "dataset": (
            "SMS Spam Collection (data/raw/spam.csv) plus external "
            "threat/manipulation/abuse CSV files"
        ),
        "dataset_sources": sources,
        "categories": list(heads),
        "metrics": per_category,
        "thresholds": thresholds,
        "accuracy": accuracy_mean,
        "f1_macro": f1_macro,
        "train_size": int(sum(m["train_size"] for m in per_category.values())),
        "test_size": int(sum(m["test_size"] for m in per_category.values())),
        "validation_size": int(
            sum(m["validation_size"] for m in per_category.values())
        ),
        "metric_definitions": {
            "accuracy": "mean per-category binary accuracy on the test split",
            "f1_macro": "mean per-category positive-class F1 on the test split",
            "train_size": "sum of head train+validation rows across categories",
            "test_size": "sum of head test rows across categories",
        },
        "split": "stratified 60/20/20 train/validation/test per category",
        "threshold_selection": (
            "per-category F1 maximisation on the validation split; "
            "final head refit on train+validation"
        ),
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
    }
    save_metadata(metadata, path=METADATA_PATH)
    return bundle, metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()
