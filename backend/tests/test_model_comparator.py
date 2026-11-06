"""Tests for the model comparison layer (challenger vs production)."""

import sqlite3
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml.model_comparator import compare_models
from app.ml.predict import CATEGORIES

SIGNAL_POSITIVES = {
    "spam": ["win free cash prize", "claim free prize now", "free cash win now"],
    "threat": ["i will hurt you", "you will be killed", "i will destroy you"],
    "manipulation": ["you owe me secret", "keep this secret", "you must trust me"],
    "abuse": ["stupid idiot hate you", "you are stupid", "hate you idiot"],
}
HAM_TEXTS = [
    "hello how are you",
    "see you tomorrow",
    "lunch at noon",
    "meeting notes attached",
    "the report is ready",
    "call me later",
]
#: Texts that look identical for positives and negatives: no learnable signal.
NEUTRAL_POSITIVES = [
    "hello friend today",
    "see you soon",
    "lunch plans",
    "meeting update",
    "report ready",
    "call later",
]


def _train_head(positives: list[str], negatives: list[str]) -> Pipeline:
    pipeline = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english")),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", random_state=42, max_iter=1000
                ),
            ),
        ]
    )
    pipeline.fit(
        positives + negatives,
        [1] * len(positives) + [0] * len(negatives),
    )
    return pipeline


def _write_bundle(
    tmp_path: Path,
    name: str,
    positives_per_category: dict[str, list[str]],
    negatives: list[str],
) -> Path:
    heads = {
        category: _train_head(positives, negatives)
        for category, positives in positives_per_category.items()
    }
    bundle = {
        "version": "v2",
        "heads": heads,
        "thresholds": {category: 0.5 for category in heads},
        "categories": list(heads),
    }
    path = tmp_path / f"model_{name}.joblib"
    joblib.dump(bundle, path)
    return path


def _write_messages_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE messages ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL, label TEXT NOT NULL, source TEXT)"
        )
        rows: list[tuple[str, str]] = []
        for category, texts in SIGNAL_POSITIVES.items():
            rows.extend((text, category) for text in texts)
        rows.extend((text, "ham") for text in HAM_TEXTS)
        conn.executemany(
            "INSERT INTO messages (text, label) VALUES (?, ?)", rows
        )
        conn.commit()


def test_challenger_better_deploys(tmp_path):
    production_path = _write_bundle(
        tmp_path, "production", {c: NEUTRAL_POSITIVES for c in CATEGORIES}, HAM_TEXTS
    )
    challenger_path = _write_bundle(
        tmp_path, "challenger", SIGNAL_POSITIVES, HAM_TEXTS
    )
    db_path = tmp_path / "messages.db"
    _write_messages_db(db_path)

    result = compare_models(
        challenger_path=challenger_path,
        production_path=production_path,
        test_db_path=db_path,
    )

    assert result["deploy"] is True
    assert result["challenger"]["macro_f1"] >= result["production"]["macro_f1"] + 0.01
    assert "macro-F1" in result["reason"]


def test_challenger_worse_rejected(tmp_path):
    production_path = _write_bundle(
        tmp_path, "production", SIGNAL_POSITIVES, HAM_TEXTS
    )
    challenger_path = _write_bundle(
        tmp_path, "challenger", {c: NEUTRAL_POSITIVES for c in CATEGORIES}, HAM_TEXTS
    )
    db_path = tmp_path / "messages.db"
    _write_messages_db(db_path)

    result = compare_models(
        challenger_path=challenger_path,
        production_path=production_path,
        test_db_path=db_path,
    )

    assert result["deploy"] is False
    assert result["challenger"]["macro_f1"] < result["production"]["macro_f1"]


def test_tie_rejected(tmp_path):
    bundle_path = _write_bundle(
        tmp_path, "bundle", SIGNAL_POSITIVES, HAM_TEXTS
    )
    # Same artifact on both sides: identical metrics, no improvement.
    db_path = tmp_path / "messages.db"
    _write_messages_db(db_path)

    result = compare_models(
        challenger_path=bundle_path,
        production_path=bundle_path,
        test_db_path=db_path,
    )

    assert result["deploy"] is False
    assert result["production"]["macro_f1"] == result["challenger"]["macro_f1"]
    assert result["challenger"]["macro_f1"] < (
        result["production"]["macro_f1"] + 0.01
    )


def test_missing_challenger_not_deployed(tmp_path):
    production_path = _write_bundle(
        tmp_path, "production", SIGNAL_POSITIVES, HAM_TEXTS
    )
    challenger_path = tmp_path / "does-not-exist.joblib"

    result = compare_models(
        challenger_path=challenger_path,
        production_path=production_path,
    )

    assert result["deploy"] is False
    assert result["challenger"] is None
    assert "challenger" in result["reason"].lower()
    assert "not found" in result["reason"].lower()


def test_uses_synthetic_test_set_when_db_missing(tmp_path):
    production_path = _write_bundle(
        tmp_path, "production", {c: NEUTRAL_POSITIVES for c in CATEGORIES}, HAM_TEXTS
    )
    challenger_path = _write_bundle(tmp_path, "challenger", SIGNAL_POSITIVES, HAM_TEXTS)

    result = compare_models(
        challenger_path=challenger_path,
        production_path=production_path,
    )

    assert set(result) == {"deploy", "production", "challenger", "reason"}
    assert isinstance(result["deploy"], bool)
    assert result["deploy"] is True
    assert result["challenger"]["macro_f1"] >= (
        result["production"]["macro_f1"] + 0.01
    )
    for side in ("production", "challenger"):
        result_side = result[side]
        assert set(result_side) == {
            "path",
            "version",
            "test_size",
            "macro_f1",
            "categories",
        }
        assert set(result_side["categories"]) == set(CATEGORIES)
        for category in CATEGORIES:
            metrics = result_side["categories"][category]
            assert set(metrics) == {
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "support",
                "threshold",
            }
            assert 0.0 <= metrics["precision"] <= 1.0
            assert 0.0 <= metrics["recall"] <= 1.0
            assert 0.0 <= metrics["f1"] <= 1.0
            assert metrics["roc_auc"] is None or 0.0 <= metrics["roc_auc"] <= 1.0
            assert metrics["support"] > 0
