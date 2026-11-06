"""Tests for the weekly retraining layer (app.ml.weekly_training)."""

import json
import sqlite3

import joblib

from app.ml.weekly_training import weekly_retrain

SPAM = [
    "WIN cash prize now!!!",
    "Free entry in a 2m draw, claim now",
    "Urgent! Your account will be closed, click here",
    "Cheap meds online buy now",
    "Congratulations you won a thousand dollars",
    "Click here to claim your free reward",
    "Limited time offer act now",
    "Your package delivery failed, pay fee",
]
THREAT = [
    "This product is a threat to your safety",
    "We will threaten everyone who disagrees",
    "A serious threat to public health",
    "I will threaten you until you pay",
    "Threat of violence is not a joke",
    "They threatened to shut us down",
    "Bomb threat at the building",
    "Death threat received today",
]
MANIPULATION = [
    "I manipulate you into doing this",
    "Stop manipulating the data, it is wrong",
    "Emotional manipulation is not acceptable",
    "Gaslighting is a form of manipulation",
    "Don't let them manipulate your feelings",
    "Psychological manipulation tactics",
    "Manipulation of the evidence",
    "Media manipulation exposed",
]
ABUSE = [
    "Abuse of power is never acceptable",
    "Report the abuse immediately",
    "End the abuse now",
    "Child abuse must be stopped",
    "Substance abuse destroys lives",
    "Verbal abuse hurts",
    "Domestic abuse is a crime",
    "Report elder abuse",
]
HAM = [
    "Call me back when you can",
    "Let's have lunch tomorrow at noon",
    "Are we still on for dinner tonight",
    "Please reply with your thoughts",
    "See you at the meeting",
    "Have a nice day",
    "Meeting rescheduled to Friday",
    "Can you send the report",
    "Thanks for your help",
    "Tomorrow is a holiday",
]

ALL_CATEGORIES = {"spam", "threat", "manipulation", "abuse"}


def _make_db(tmp_path, rows):
    db_path = tmp_path / "messages.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE messages ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL, label TEXT NOT NULL, source TEXT, "
            "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
        )
        conn.executemany(
            "INSERT INTO messages (text, label, source) VALUES (?, ?, ?)",
            [(text, label, "test") for text, label in rows],
        )
    return db_path


def _labeled(rows):
    return [(text, label) for text, label in rows]


def test_skipped_when_too_few_labeled_messages(tmp_path):
    # 10 rows total (< 20): run must be skipped.
    db_path = _make_db(tmp_path, _labeled(list(zip(SPAM[:5], ["spam"] * 5))))
    model_path = tmp_path / "models" / "model_challenger.joblib"

    result = weekly_retrain(db_path=db_path, model_path=model_path)

    assert result["status"] == "skipped"
    assert result.get("reason")
    assert result["categories"] == []
    assert result["metrics"] == {}
    assert not model_path.is_file()


def test_skipped_when_category_has_few_samples(tmp_path):
    # 31 rows total (> 20), but "abuse" appears only 2 times (< 5).
    rows = (
        _labeled(zip(SPAM, ["spam"] * len(SPAM)))
        + _labeled(zip(THREAT, ["threat"] * len(THREAT)))
        + _labeled(zip(MANIPULATION, ["manipulation"] * len(MANIPULATION)))
        + _labeled(zip(ABUSE[:2], ["abuse"] * 2))
        + _labeled(zip(HAM[:5], ["ham"] * 5))
    )
    db_path = _make_db(tmp_path, rows)
    model_path = tmp_path / "models" / "model_challenger.joblib"

    result = weekly_retrain(db_path=db_path, model_path=model_path)

    assert result["status"] == "skipped"
    assert "abuse" in result["reason"]
    assert not model_path.is_file()


def test_trains_when_enough_data_and_saves_challenger(tmp_path):
    rows = (
        _labeled(zip(SPAM, ["spam"] * len(SPAM)))
        + _labeled(zip(THREAT, ["threat"] * len(THREAT)))
        + _labeled(zip(MANIPULATION, ["manipulation"] * len(MANIPULATION)))
        + _labeled(zip(ABUSE, ["abuse"] * len(ABUSE)))
        + _labeled(zip(HAM, ["ham"] * len(HAM)))
    )
    db_path = _make_db(tmp_path, rows)
    model_path = tmp_path / "models" / "model_challenger.joblib"

    result = weekly_retrain(db_path=db_path, model_path=model_path)

    assert result["status"] == "trained"
    assert set(result["categories"]) == ALL_CATEGORIES
    assert result["paths"]["model"] == str(model_path)
    assert "metadata" in result["paths"]

    # The challenger artifact is a joblib-loadable bundle.
    assert model_path.is_file()
    bundle = joblib.load(model_path)
    assert bundle["version"] == "v3-challenger"
    assert set(bundle["heads"]) == ALL_CATEGORIES
    assert set(bundle["thresholds"]) == ALL_CATEGORIES

    # Metrics file exists and every numeric metric lies in [0, 1].
    metadata_path = tmp_path / "models" / "challenger_metadata.json"
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_version"] == "v3-challenger"
    assert set(metadata["metrics"]) == ALL_CATEGORIES

    numeric_metric_keys = {"precision", "recall", "f1", "roc_auc", "accuracy"}
    for category, metrics in result["metrics"].items():
        assert set(metrics) >= numeric_metric_keys | {"threshold"}
        for key in numeric_metric_keys:
            value = metrics.get(key)
            if value is not None:
                assert 0.0 <= float(value) <= 1.0, f"{category}.{key} = {value}"
        assert 0.0 <= float(metrics["threshold"]) <= 1.0


def test_returns_paths_even_when_skipped(tmp_path):
    db_path = _make_db(tmp_path, _labeled(list(zip(SPAM[:10], ["spam"] * 10))))
    model_path = tmp_path / "challenger.joblib"

    result = weekly_retrain(db_path=db_path, model_path=model_path)

    assert result["status"] == "skipped"
    assert result["paths"]["model"] == str(model_path)
    assert result["paths"]["metadata"] == str(
        model_path.parent / "challenger_metadata.json"
    )
