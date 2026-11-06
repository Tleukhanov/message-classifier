"""Model comparison layer: challenger versus production, deploy/no-deploy.

``compare_models()`` loads the production and challenger artifacts, scores both
on a held-out test set (from the SQLite DB when it holds messages, otherwise a
deterministic synthetic set), computes per-category precision/recall/F1/ROC-AUC
for each model, and applies the deployment rule:

* challenger macro-F1 must be at least production macro-F1 + 0.01, and
* no category F1 may drop by more than 0.05.

Scoring reuses the per-head probability logic from ``app.ml.predict`` (the same
logic ``predict()`` applies at inference) and the binary-head metrics from
``app.ml.evaluate`` (the same metrics training writes to metadata).
"""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

from app.config import settings
from app.ml.evaluate import binary_head_metrics
from app.ml.predict import (
    DEFAULT_THRESHOLD,
    LEGACY_CATEGORY,
    ModelNotFoundError,
    _positive_probability,
    artifact_version,
    is_bundle,
    load_model_with_path,
)

#: This file lives at ``backend/app/ml/model_comparator.py``.
BACKEND_DIR = Path(__file__).resolve().parents[2]

#: Challenger macro-F1 must improve on production by this absolute gap.
MIN_MACRO_F1_GAP = 0.01
#: A category F1 may not drop by more than this.
MAX_CATEGORY_F1_DROP = 0.05

MODELS_DIR = BACKEND_DIR / "data" / "models"
DEFAULT_PRODUCTION_PATH = MODELS_DIR / "model_v2.joblib"
DEFAULT_CHALLENGER_PATH = MODELS_DIR / "model_challenger.joblib"
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "message_classifier.db"
COMPARISON_PATH = MODELS_DIR / "comparison.json"


def _resolve_backend_path(raw: str | Path) -> Path:
    """Resolve a path against ``backend/`` like ``app.ml.predict`` does."""
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "backend":
        return BACKEND_DIR.parent / path
    return BACKEND_DIR / path


def _load_requested_model(path: Path):
    """Load exactly ``path`` through ``app.ml.predict.load_model_with_path``.

    The settings are pointed at the artifact's directory/version only for the
    duration of the call and are restored afterwards. A silent fallback to a
    different artifact (for example the legacy v1 pipeline) is treated as a
    miss: the challenger must be the challenger, not a substitute.
    """

    stem = path.stem
    version = stem.removeprefix("model_")
    previous_dir = settings.model_dir
    previous_version = settings.model_version
    try:
        settings.model_dir = str(path.parent)
        settings.model_version = version
        artifact, loaded_path = load_model_with_path()
    finally:
        settings.model_dir = previous_dir
        settings.model_version = previous_version
    if Path(loaded_path).resolve() != path.resolve():
        raise ModelNotFoundError(f"model not found: {path} (resolved to {loaded_path})")
    return artifact


def _score_artifact(artifact, texts: list[str]):
    """Category -> (positive-class probabilities, threshold).

    Reuses ``app.ml.predict._positive_probability``, i.e. the same scoring
    ``predict()`` applies per head at inference time.
    """

    if is_bundle(artifact):
        thresholds = artifact.get("thresholds") or {}
        return {
            category: (
                [_positive_probability(head, text) for text in texts],
                float(thresholds.get(category, DEFAULT_THRESHOLD)),
            )
            for category, head in artifact["heads"].items()
        }
    return {
        LEGACY_CATEGORY: (
            [_positive_probability(artifact, text) for text in texts],
            DEFAULT_THRESHOLD,
        )
    }


def _evaluate_artifact(artifact, texts: list[str], labels: list[str]):
    """Per-category binary metrics plus macro-F1 for one artifact."""

    per_category: dict[str, dict] = {}
    scored = _score_artifact(artifact, texts)
    for category in sorted(scored):
        probabilities, threshold = scored[category]
        truth = [1 if label == category else 0 for label in labels]
        metrics = binary_head_metrics(truth, probabilities, threshold)
        per_category[category] = {
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "roc_auc": metrics["roc_auc"],
            "support": int(metrics["support"]),
            "threshold": float(metrics["threshold"]),
        }
    macro_f1 = (
        sum(item["f1"] for item in per_category.values()) / len(per_category)
        if per_category
        else 0.0
    )
    return per_category, float(macro_f1)


def _synthetic_test_set() -> tuple[list[str], list[str]]:
    """Deterministic held-out set used when the DB has no usable messages."""

    positives = {
        "spam": [
            "win free cash prize now",
            "claim your free prize",
            "free cash win now",
            "congratulations you won cash",
        ],
        "threat": [
            "i will hurt you badly",
            "you will be hurt tonight",
            "i will kill you",
            "hurt destroy kill",
        ],
        "manipulation": [
            "you owe me secret",
            "keep this secret deal",
            "you must keep secret",
            "trust me secret guilt",
        ],
        "abuse": [
            "stupid idiot hate you",
            "you are stupid idiot",
            "hate you stupid loser",
            "stupid hate you",
        ],
    }
    negatives = [
        "hello how are you",
        "see you tomorrow",
        "lunch at noon",
        "meeting notes attached",
        "happy birthday friend",
        "the report is ready",
        "call me later",
        "dinner tonight family",
    ]
    texts: list[str] = []
    labels: list[str] = []
    for category, category_texts in positives.items():
        texts.extend(category_texts)
        labels.extend([category] * len(category_texts))
    texts.extend(negatives)
    labels.extend(["ham"] * len(negatives))
    return texts, labels


def _load_test_set(test_db_path=None) -> tuple[list[str], list[str]]:
    """Read (text, label) pairs from the DB; fall back to a synthetic set."""

    path = _resolve_backend_path(test_db_path or settings.database_path)
    rows = []
    if path.is_file():
        try:
            with sqlite3.connect(path) as conn:
                rows = conn.execute("SELECT text, label FROM messages").fetchall()
        except sqlite3.Error:
            rows = []
    pairs = [
        (str(text), str(label))
        for text, label in rows
        if text is not None and label is not None
    ]
    if pairs:
        texts, labels = zip(*pairs)
        return list(texts), list(labels)
    return _synthetic_test_set()


def _not_found(side: str, path: Path, detail: str, other_path: Path) -> dict:
    return {
        "deploy": False,
        "reason": (
            f"{side} model not found: {path} ({detail}); refusing to deploy"
        ),
        "production": None if side == "production" else {"path": str(other_path)},
        "challenger": None if side == "challenger" else {"path": str(other_path)},
    }


def compare_models(
    challenger_path: str | Path | None = None,
    production_path: str | Path | None = None,
    test_db_path: str | Path | None = None,
) -> dict:
    """Compare challenger against production and decide whether to deploy.

    Returns ``{"deploy": bool, "production": {...}, "challenger": {...},
    "reason": str}``. A missing or unloadable model yields ``deploy=False`` with
    a descriptive reason.
    """

    production_path = _resolve_backend_path(
        production_path or DEFAULT_PRODUCTION_PATH
    )
    challenger_path = _resolve_backend_path(
        challenger_path or DEFAULT_CHALLENGER_PATH
    )

    try:
        production_artifact = _load_requested_model(production_path)
    except ModelNotFoundError as exc:
        return _not_found("production", production_path, str(exc), challenger_path)
    try:
        challenger_artifact = _load_requested_model(challenger_path)
    except ModelNotFoundError as exc:
        return _not_found("challenger", challenger_path, str(exc), production_path)

    texts, labels = _load_test_set(test_db_path)

    production_categories, production_macro = _evaluate_artifact(
        production_artifact, texts, labels
    )
    challenger_categories, challenger_macro = _evaluate_artifact(
        challenger_artifact, texts, labels
    )

    all_categories = sorted(
        set(production_categories) | set(challenger_categories)
    )
    drops = []
    for category in all_categories:
        production_f1 = production_categories.get(category, {}).get("f1", 0.0)
        challenger_f1 = challenger_categories.get(category, {}).get("f1", 0.0)
        if production_f1 - challenger_f1 > MAX_CATEGORY_F1_DROP:
            drops.append((category, production_f1, challenger_f1))

    macro_ok = challenger_macro >= production_macro + MIN_MACRO_F1_GAP
    deploy = macro_ok and not drops

    if deploy:
        reason = (
            f"challenger macro-F1 {challenger_macro:.4f} >= production "
            f"macro-F1 {production_macro:.4f} + {MIN_MACRO_F1_GAP}; "
            f"no category F1 drop > {MAX_CATEGORY_F1_DROP}"
        )
    else:
        parts = []
        if not macro_ok:
            parts.append(
                f"challenger macro-F1 {challenger_macro:.4f} < production "
                f"macro-F1 {production_macro:.4f} + {MIN_MACRO_F1_GAP}"
            )
        if drops:
            detail = ", ".join(
                f"{category} {production_f1:.4f} -> {challenger_f1:.4f}"
                for category, production_f1, challenger_f1 in drops
            )
            parts.append(f"category F1 drop > {MAX_CATEGORY_F1_DROP}: {detail}")
        reason = "; ".join(parts) or "challenger is not better than production"

    return {
        "deploy": deploy,
        "reason": reason,
        "production": {
            "path": str(production_path),
            "version": artifact_version(production_artifact),
            "test_size": len(texts),
            "macro_f1": production_macro,
            "categories": production_categories,
        },
        "challenger": {
            "path": str(challenger_path),
            "version": artifact_version(challenger_artifact),
            "test_size": len(texts),
            "macro_f1": challenger_macro,
            "categories": challenger_categories,
        },
    }


def main() -> None:
    """CLI entrypoint: compare challenger vs production and record the verdict."""

    logging.basicConfig(level=logging.INFO)
    result = compare_models(
        DEFAULT_CHALLENGER_PATH, DEFAULT_PRODUCTION_PATH, DEFAULT_DB_PATH
    )
    COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    COMPARISON_PATH.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    logger = logging.getLogger(__name__)
    logger.info(
        "model comparison: deploy=%s (%s)", result["deploy"], result["reason"]
    )


if __name__ == "__main__":
    main()
