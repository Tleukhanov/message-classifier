"""API, inference, health, training, and grounded explanation tests."""

import csv
import sqlite3

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import app.llm.explain as explain_module
from app.config import settings
from app.db.store import init_db
from app.llm.provider import ProviderError
from app.llm.validator import ExplanationValidationError, validate_llm_payload
from app.main import app
from app.ml.predict import CATEGORIES, predict

client = TestClient(app)

CATEGORY_TEXTS = {
    "spam": [
        "win free prize cash",
        "free cash prize win",
        "claim your free prize",
        "win cash now",
        "free prize inside",
        "congratulations you win free cash",
        "claim prize win cash",
        "free entry win prize",
    ],
    "threat": [
        "i will hurt you",
        "hurt you badly",
        "i will kill you",
        "kill you tonight",
        "you will be hurt",
        "i will destroy you",
        "destroy you badly",
        "hurt destroy kill",
    ],
    "manipulation": [
        "you owe me secret",
        "guilt secret owe",
        "you must keep secret",
        "trust me secret guilt",
        "you owe me trust",
        "secret deal guilt",
        "manipulate secret owe",
        "keep this secret deal",
    ],
    "abuse": [
        "stupid idiot hate you",
        "idiot stupid hate",
        "you are stupid",
        "hate you idiot",
        "stupid hate",
        "you idiot",
        "hate stupid idiot",
        "stupid loser hate",
    ],
}

NEUTRAL_TEXTS = [
    "hello how are you",
    "see you tomorrow",
    "lunch at noon",
    "meeting notes attached",
    "happy birthday friend",
    "the report is ready",
    "call me later",
    "thanks for your help",
    "dinner tonight family",
    "project update monday",
    "weather looks nice",
    "see attached file",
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


def _write_bundle(tmp_path, thresholds: dict | None = None):
    heads = {
        category: _train_head(texts, NEUTRAL_TEXTS)
        for category, texts in CATEGORY_TEXTS.items()
    }
    bundle = {
        "version": "v2",
        "heads": heads,
        "thresholds": thresholds
        or {category: 0.6 for category in CATEGORY_TEXTS},
        "categories": list(CATEGORY_TEXTS),
    }
    joblib.dump(bundle, tmp_path / "model_v2.joblib")
    return bundle


def _write_legacy_pipeline(tmp_path):
    pipeline = _train_head(CATEGORY_TEXTS["spam"], NEUTRAL_TEXTS)
    joblib.dump(pipeline, tmp_path / "model_v1.joblib")
    return pipeline


def _assert_token_shape(tokens: list[dict]) -> None:
    assert isinstance(tokens, list)
    for token in tokens:
        assert {"token", "contribution", "direction"} <= set(token)
        assert isinstance(token["token"], str)
        assert isinstance(token["contribution"], float)
        assert isinstance(token["direction"], str)


def test_healthz_reports_model_and_metrics():
    response = client.get("/healthz")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_version"] == "v2"
    assert data["model_loaded"] is True
    assert data["model_artifact"] == "model_v2.joblib"
    assert set(data["categories"]) == set(CATEGORIES)
    assert 0.0 <= data["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= data["metrics"]["f1_macro"] <= 1.0
    assert data["metrics"]["train_size"] > 0
    assert data["metrics"]["test_size"] > 0
    assert set(data["metrics"]["per_category"]) == set(CATEGORIES)
    assert data["llm"]["provider"] == "openai_compatible"


def test_root_serves_frontend():
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "message-classifier" in response.text
    assert 'id="predict"' in response.text


def test_predict_returns_real_label_confidence_and_tokens():
    response = client.post("/predict", json={"text": "WIN a free prize now!!!"})
    assert response.status_code == 200
    data = response.json()
    assert data["label"] in {"ham", *CATEGORIES}
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["top_tokens"], list)
    assert data["top_tokens"]
    _assert_token_shape(data["top_tokens"])
    # Categories are only those actually trained by the loaded artifact.
    assert set(data["categories"]) <= set(CATEGORIES)
    assert data["categories"]


def test_predict_multilabel_response_shape(monkeypatch, tmp_path):
    _write_bundle(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    response = client.post("/predict", json={"text": "win free prize cash"})

    assert response.status_code == 200
    data = response.json()
    assert data["model_version"] == "v2"
    assert set(data["categories"]) == set(CATEGORY_TEXTS)
    assert set(data["top_tokens_by_category"]) == set(CATEGORY_TEXTS)
    assert data["top_tokens_category"] in data["categories"]
    assert data["label"] in {"ham", *CATEGORY_TEXTS}

    for info in data["categories"].values():
        assert 0.0 <= info["probability"] <= 1.0
        assert 0.0 <= info["threshold"] <= 1.0
        assert isinstance(info["detected"], bool)
        assert info["detected"] == (info["probability"] >= info["threshold"])

    detected = {
        category: info["probability"]
        for category, info in data["categories"].items()
        if info["detected"]
    }
    if detected:
        assert data["label"] == max(detected, key=detected.get)
        assert data["confidence"] == detected[data["label"]]
        assert data["top_tokens_category"] == data["label"]
    else:
        assert data["label"] == "ham"
        assert data["confidence"] == 1.0 - max(
            info["probability"] for info in data["categories"].values()
        )

    for tokens in data["top_tokens_by_category"].values():
        _assert_token_shape(tokens)
        assert len(tokens) <= 5
    _assert_token_shape(data["top_tokens"])
    assert data["top_tokens"] == data["top_tokens_by_category"][
        data["top_tokens_category"]
    ][: len(data["top_tokens"])]


def test_predict_selects_detected_category(monkeypatch, tmp_path):
    _write_bundle(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    data = predict("i will hurt you badly")

    assert data["label"] == "threat"
    assert data["categories"]["threat"]["detected"] is True
    assert data["top_tokens_category"] == "threat"
    assert any(token["direction"] == "threat" for token in data["top_tokens"])


def test_predict_ham_when_all_probabilities_below_threshold(monkeypatch, tmp_path):
    thresholds = {category: 0.99 for category in CATEGORY_TEXTS}
    _write_bundle(tmp_path, thresholds=thresholds)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    data = predict("win free prize cash")

    assert data["label"] == "ham"
    assert all(not info["detected"] for info in data["categories"].values())
    assert data["confidence"] == pytest.approx(
        1.0 - max(info["probability"] for info in data["categories"].values())
    )
    # Token evidence still comes from the highest-probability head.
    assert data["top_tokens_category"] == max(
        data["categories"],
        key=lambda category: data["categories"][category]["probability"],
    )


def test_predict_legacy_v1_pipeline_fallback(monkeypatch, tmp_path):
    _write_legacy_pipeline(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))
    monkeypatch.setattr(settings, "model_version", "v2")

    data = predict("win free prize cash")

    assert data["model_version"] == "v1"
    assert set(data["categories"]) == {"spam"}
    assert data["label"] in {"spam", "ham"}
    assert data["top_tokens_category"] == "spam"
    _assert_token_shape(data["top_tokens"])


def test_predict_falls_back_when_v2_bundle_is_absent(monkeypatch, tmp_path):
    joblib.dump({"unexpected": True}, tmp_path / "model_v2.joblib")
    _write_legacy_pipeline(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    data = predict("win free prize cash")

    assert data["model_version"] == "v1"
    assert set(data["categories"]) == {"spam"}


def test_predict_invalid_payload():
    response = client.post("/predict", json={})
    assert response.status_code == 422


def test_messages_endpoint_returns_200_and_stores_in_db(monkeypatch, tmp_path):
    database_path = tmp_path / "messages.sqlite3"
    monkeypatch.setattr(settings, "database_path", str(database_path))
    init_db(database_path)

    response = client.post(
        "/messages", json={"text": "hello friend", "label": "ham"}
    )
    assert response.status_code == 200
    assert response.json() == {"id": 1, "status": "stored"}

    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT text, label, source FROM messages WHERE id = 1"
        ).fetchone()
    assert row == ("hello friend", "ham", "api")


def test_predict_returns_503_when_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("app.config.settings.model_dir", str(tmp_path))

    response = client.post("/predict", json={"text": "hello"})

    assert response.status_code == 503
    assert response.json()["detail"] == "model not found"


def test_ml_prediction_direct_call():
    result = predict("WIN a free prize now!!!")
    assert result["label"] in {"ham", *CATEGORIES}
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["top_tokens"]


def test_explain_uses_deterministic_fallback_without_key():
    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert data["fallback_reason"] == "no_api_key"
    assert len(data["reasons"]) >= 2
    assert "не является доказательством" in data["summary"]


def test_explain_ham_fallback_when_no_category_detected(monkeypatch, tmp_path):
    thresholds = {category: 0.99 for category in CATEGORY_TEXTS}
    _write_bundle(tmp_path, thresholds=thresholds)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    response = client.post("/explain", json={"text": "hello how are you"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert "Ни одна категория" in data["summary"]
    assert "ham" in data["summary"]
    assert "не является доказательством" in data["summary"]


def test_explain_threat_fallback_mentions_category(monkeypatch, tmp_path):
    _write_bundle(tmp_path)
    monkeypatch.setattr(settings, "model_dir", str(tmp_path))

    response = client.post("/explain", json={"text": "i will hurt you badly"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert "threat" in data["summary"]
    assert "не является доказательством" in data["summary"]
    assert any("threat" in reason for reason in data["reasons"])


def test_explain_uses_llm_when_configured(monkeypatch):
    async def fake_chat(_messages):
        return {
            "summary": (
                "Модель считает сообщение spam из-за слов free и prize. "
                "Это статистический сигнал, он не является доказательством."
            ),
            "reasons": [
                "Слово free часто встречается в spam.",
                "Слово prize усиливает спам-признаки.",
                "Решение основано на совокупности признаков.",
            ],
        }

    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_provider", "test-provider")
    monkeypatch.setattr(settings, "llm_model", "test-model")
    monkeypatch.setattr(explain_module, "chat_json", fake_chat)

    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "llm"
    assert data["provider"] == "test-provider"
    assert data["model"] == "test-model"
    assert data["reasons"]


def test_explain_falls_back_on_accusation(monkeypatch):
    async def fake_chat(_messages):
        return {
            "summary": (
                "Этот отправитель — мошенник, и это не является доказательством."
            ),
            "reasons": ["Плохой текст.", "Плохие слова."],
        }

    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(explain_module, "chat_json", fake_chat)

    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert data["fallback_reason"] == "validation_failed"


def test_explain_reports_provider_error(monkeypatch):
    async def fake_chat(_messages):
        raise ProviderError("test outage")

    monkeypatch.setattr(settings, "llm_enabled", True)
    monkeypatch.setattr(settings, "llm_api_key", "test-key")
    monkeypatch.setattr(explain_module, "chat_json", fake_chat)

    response = client.post("/explain", json={"text": "WIN a free prize now!!!"})

    assert response.status_code == 200
    data = response.json()
    assert data["source"] == "deterministic"
    assert data["fallback_reason"] == "provider_error"


def test_validator_allows_numbers_from_top_tokens():
    facts = {
        "label": "ham",
        "confidence": 0.55,
        "top_tokens": [
            {"token": "0800", "contribution": 0.65, "direction": "spam"},
            {"token": "123", "contribution": 0.02, "direction": "spam"},
        ],
        "metrics": {},
    }
    payload = {
        "summary": (
            "Слова 0800 и 123 повысили спам-вклад. "
            "Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Токен 0800 дал положительный вклад.",
            "Токен 123 также дал положительный вклад.",
        ],
    }

    explanation = validate_llm_payload(payload, facts)

    assert "0800" in explanation.summary


def test_validator_allows_category_probabilities_and_thresholds():
    facts = {
        "label": "threat",
        "confidence": 0.8,
        "categories": {
            "threat": {"probability": 0.8, "detected": True, "threshold": 0.6},
            "spam": {"probability": 0.2, "detected": False, "threshold": 0.6},
        },
        "top_tokens": [
            {"token": "hurt", "contribution": 0.42, "direction": "threat"}
        ],
        "top_tokens_by_category": {
            "threat": [
                {"token": "hurt", "contribution": 0.42, "direction": "threat"}
            ]
        },
        "metrics": {},
    }
    payload = {
        "summary": (
            "Вероятность threat 80% при пороге 60%, spam — 20%. "
            "Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Токен hurt дал вклад +0.42 в сторону threat.",
            "Порог threat составляет 60%.",
        ],
    }

    explanation = validate_llm_payload(payload, facts)

    assert "threat" in explanation.summary


def test_validator_rejects_unverified_category_number():
    facts = {
        "label": "threat",
        "confidence": 0.8,
        "categories": {
            "threat": {"probability": 0.8, "detected": True, "threshold": 0.6}
        },
        "top_tokens": [],
        "metrics": {},
    }
    payload = {
        "summary": (
            "Вероятность threat 91% при пороге 60%. "
            "Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Модель уверена в категории threat.",
            "Решение основано на совокупности признаков.",
        ],
    }

    with pytest.raises(ValueError):
        validate_llm_payload(payload, facts)


def test_validator_does_not_flag_bank_or_negated_proof():
    facts = {
        "label": "spam",
        "confidence": 0.6,
        "top_tokens": [{"token": "bank", "contribution": 0.23, "direction": "spam"}],
        "metrics": {},
    }
    payload = {
        "summary": (
            "Слово bank и банковские данные повысили спам-вклад; это не доказано. "
            "Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Токен bank связан с банковскими запросами.",
            "Решение основано на совокупности признаков.",
        ],
    }

    explanation = validate_llm_payload(payload, facts)

    assert "банковские" in explanation.summary


@pytest.mark.parametrize(
    "accusation",
    [
        "Угроза доказана.",
        "Это преступление.",
        "Это мошенничество.",
        "Это обман.",
    ],
)
def test_validator_rejects_accusation_word_forms(accusation):
    facts = {
        "label": "threat",
        "confidence": 0.8,
        "categories": {},
        "top_tokens": [],
        "metrics": {},
    }
    payload = {
        "summary": (
            f"{accusation} Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Модель видит статистические признаки.",
            "Решение основано на совокупности признаков.",
        ],
    }

    with pytest.raises(ExplanationValidationError):
        validate_llm_payload(payload, facts)


def test_validator_allows_metrics_numbers_sent_to_llm():
    facts = {
        "label": "threat",
        "confidence": 0.8,
        "categories": {},
        "top_tokens": [],
        "metrics": {
            "per_category": {
                "threat": {
                    "support": 2484,
                    "test_size": 5232,
                    "holdout": {"rows": 3349},
                }
            }
        },
    }
    payload = {
        "summary": (
            "Support 2484, test size 5232, holdout rows 3349. "
            "Это статистический сигнал, он не является доказательством."
        ),
        "reasons": [
            "Метрика support равна 2484.",
            "Размер holdout — 3349 строк.",
        ],
    }

    explanation = validate_llm_payload(payload, facts)

    assert "2484" in explanation.summary


def _write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_train_v2_on_synthetic_data(monkeypatch, tmp_path):
    import app.ml.train as train_module

    raw_dir = tmp_path / "raw"
    external_dir = tmp_path / "external"
    raw_dir.mkdir()
    external_dir.mkdir()

    spam_rows = [
        ("ham", f"hello friend number {index}") for index in range(20)
    ]
    spam_rows += [
        ("spam", f"win free prize cash {index}") for index in range(20)
    ]
    _write_csv(raw_dir / "spam.csv", ["v1", "v2"], spam_rows)

    for category in ("threat", "manipulation", "abuse"):
        positives = [
            (f"{category} signal words {index}", 1, "synthetic")
            for index in range(10)
        ]
        negatives = [
            (f"neutral external note {category} {index}", 0, "synthetic")
            for index in range(10)
        ]
        _write_csv(
            external_dir / f"{category}.csv",
            ["text", "label", "source"],
            positives + negatives,
        )

    monkeypatch.setattr(train_module, "DATA_PATH", raw_dir / "spam.csv")
    monkeypatch.setattr(train_module, "EXTERNAL_DIR", external_dir)
    monkeypatch.setattr(
        train_module,
        "EXTERNAL_FILES",
        {category: external_dir / f"{category}.csv" for category in CATEGORIES},
    )
    monkeypatch.setattr(train_module, "MODEL_PATH", tmp_path / "model_v2.joblib")
    monkeypatch.setattr(train_module, "METADATA_PATH", tmp_path / "metadata.json")

    bundle, metadata = train_module.train()

    assert bundle["version"] == "v2"
    assert set(bundle["heads"]) == set(CATEGORIES)
    assert set(bundle["thresholds"]) == set(CATEGORIES)
    assert (tmp_path / "model_v2.joblib").is_file()
    assert (tmp_path / "metadata.json").is_file()

    assert metadata["model_version"] == "v2"
    assert set(metadata["categories"]) == set(CATEGORIES)
    assert set(metadata["thresholds"]) == set(CATEGORIES)
    assert metadata["train_size"] > 0
    assert metadata["test_size"] > 0
    for category in CATEGORIES:
        head = metadata["metrics"][category]
        assert 0.0 <= head["precision"] <= 1.0
        assert 0.0 <= head["recall"] <= 1.0
        assert 0.0 <= head["f1"] <= 1.0
        assert head["roc_auc"] is None or 0.0 <= head["roc_auc"] <= 1.0
        assert head["test_size"] > 0
        assert 0.0 <= metadata["thresholds"][category] <= 1.0
