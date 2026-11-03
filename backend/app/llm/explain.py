"""Grounded explanation service for the SMS classifier."""

from __future__ import annotations

import json
import logging

from app.config import settings
from app.ml.predict import metadata_path, predict

from .contracts import Explanation, LLMExplanation
from .policy import CLASS_MEANING, POLICY
from .provider import ProviderError, chat_json
from .validator import ExplanationValidationError, validate_llm_payload

logger = logging.getLogger(__name__)


def _load_metrics() -> dict:
    path = metadata_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _facts(text: str) -> tuple[dict, dict]:
    prediction = predict(text)
    metadata = _load_metrics()
    facts = {
        "label": prediction["label"],
        "confidence": prediction["confidence"],
        "top_tokens": prediction["top_tokens"],
        "model_version": prediction.get("model_version"),
        "metrics": {
            "accuracy": metadata.get("accuracy"),
            "f1_macro": metadata.get("f1_macro"),
        },
        "class_meaning": CLASS_MEANING,
    }
    return prediction, facts


_CAVEAT = " Это статистический сигнал, он не является доказательством."
_CAVEAT_MARKERS = (
    "не является доказательством",
    "не доказательство",
    "не доказательств",
)


def _ensure_caveat(summary: str) -> str:
    """Guarantee the non-proof caveat without inventing any new fact."""

    if any(marker in summary.casefold() for marker in _CAVEAT_MARKERS):
        return summary
    return summary.rstrip() + _CAVEAT


def _build_messages(facts: dict) -> list[dict]:
    user = (
        "Вот проверенные факты о решении классификатора. Объясни по-русски, "
        "почему модель выбрала этот класс. Не добавляй новых чисел или фактов.\n\n"
        + json.dumps(facts, ensure_ascii=False, indent=2)
        + "\n\nВерни только JSON с ключами summary и reasons."
    )
    return [
        {"role": "system", "content": POLICY},
        {"role": "user", "content": user},
    ]


def _fallback(prediction: dict, reason: str) -> Explanation:
    label = prediction["label"]
    confidence = float(prediction["confidence"])
    tokens = prediction.get("top_tokens") or []
    spam_tokens = [t for t in tokens if t.get("direction") == "spam"][:3]
    ham_tokens = [t for t in tokens if t.get("direction") == "ham"][:3]
    label_ru = "spam" if label == "spam" else "ham (обычное)"
    percent = f"{confidence * 100:.1f}%"

    if label == "spam":
        lead = ", ".join(t["token"] for t in spam_tokens) or "выраженные спам-признаки"
        summary = (
            f"Модель классифицировала сообщение как {label_ru} с уверенностью "
            f"{percent}. В сторону spam сработали: {lead}. Это статистический "
            "сигнал, он не является доказательством."
        )
    else:
        lead = ", ".join(t["token"] for t in ham_tokens) or "признаки обычного текста"
        summary = (
            f"Модель классифицировала сообщение как {label_ru} с уверенностью "
            f"{percent}. Признаки spam выражены слабо; в сторону ham сработали: "
            f"{lead}. Это статистический сигнал, он не является доказательством."
        )

    reasons = []
    for token in spam_tokens:
        reasons.append(
            f"Слово «{token['token']}» дало вклад "
            f"{float(token['contribution']):+.2f} в сторону spam."
        )
    for token in ham_tokens:
        reasons.append(
            f"Слово «{token['token']}» дало вклад "
            f"{float(token['contribution']):+.2f} в сторону ham."
        )
    if len(reasons) < 2:
        reasons.append(
            "Решение основано на совокупности TF-IDF признаков, а не на одном слове."
        )
    reasons.append(
        "Уверенность — вероятность класса, а не доказательство нарушения."
    )
    return Explanation(
        summary=summary,
        reasons=reasons[:6],
        source="deterministic",
        fallback_reason=reason,
    )


async def explain_text(text: str) -> Explanation:
    """Explain the classifier decision, with a deterministic fallback.

    The raw message is never sent to the provider: only the label, confidence,
    model's top token contributions, and aggregate metrics are sent.
    """

    prediction, facts = _facts(text)
    if not settings.llm_enabled or not settings.llm_api_key.strip():
        return _fallback(prediction, "no_api_key")

    try:
        payload = await chat_json(_build_messages(facts))
        if isinstance(payload.get("summary"), str):
            payload["summary"] = _ensure_caveat(payload["summary"])
        validated: LLMExplanation = validate_llm_payload(payload, facts)
    except ExplanationValidationError as exc:
        # The provider answered, but the answer invented a fact or broke policy.
        logger.warning("LLM explanation rejected by validator: %s", exc)
        return _fallback(prediction, "validation_failed")
    except ProviderError as exc:
        logger.warning("LLM provider error: %s", exc)
        return _fallback(prediction, "provider_error")
    except ValueError as exc:
        logger.warning("LLM explanation parse error: %s", exc)
        return _fallback(prediction, "validation_failed")

    return Explanation(
        summary=validated.summary,
        reasons=validated.reasons,
        source="llm",
        provider=settings.llm_provider,
        model=settings.llm_model,
    )
