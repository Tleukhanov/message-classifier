"""Grounded explanation service for the multi-label classifier."""

from __future__ import annotations

import json
import logging

from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.ml.predict import metadata_path, predict

from .contracts import Explanation, LLMExplanation
from .policy import CLASS_MEANING, POLICY
from .provider import ProviderError, chat_json
from .validator import ExplanationValidationError, validate_llm_payload

logger = logging.getLogger(__name__)

LABEL_RU = {
    "spam": "spam (нежелательное сообщение)",
    "threat": "threat (признаки угрозы)",
    "manipulation": "manipulation (признаки манипуляции)",
    "abuse": "abuse (оскорбления/агрессия)",
    "ham": "ham (обычное сообщение)",
}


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
    categories = prediction.get("categories") or {}
    thresholds = {
        category: info.get("threshold")
        for category, info in categories.items()
        if isinstance(info, dict)
    }
    metadata_metrics = metadata.get("metrics")
    if not isinstance(metadata_metrics, dict):
        metadata_metrics = {}
    detected_categories = [
        category
        for category, info in categories.items()
        if isinstance(info, dict) and info.get("detected")
    ]
    not_detected_categories = [
        category
        for category, info in categories.items()
        if isinstance(info, dict) and not info.get("detected")
    ]
    facts = {
        "label": prediction["label"],
        "confidence": prediction["confidence"],
        "categories": categories,
        "thresholds": thresholds,
        "detected_categories": detected_categories,
        "not_detected_categories": not_detected_categories,
        "label_rule": (
            "final label is the highest-probability category in "
            "detected_categories; ham only when detected_categories is empty"
        ),
        "top_tokens": prediction.get("top_tokens") or [],
        "top_tokens_category": prediction.get("top_tokens_category"),
        "top_tokens_by_category": prediction.get("top_tokens_by_category") or {},
        "model_version": prediction.get("model_version"),
        "metrics": {
            "accuracy": metadata.get("accuracy"),
            "f1_macro": metadata.get("f1_macro"),
            "per_category": {
                category: metrics
                for category, metrics in metadata_metrics.items()
                if category in categories
            },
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
        "Вот проверенные факты о multi-label решении классификатора. Объясни "
        "по-русски, почему модель выбрала итоговую метку и какие категории "
        "прошли свои пороги. Не добавляй новых чисел или фактов. "
        "detected_categories — это категории, которые прошли порог, даже если "
        "финальная метка только одна; не называй их непройденными. "
        "not_detected_categories — категории ниже порога; не называй их "
        "обнаруженными. Финальная метка — самая вероятная среди "
        "detected_categories; ham только если detected_categories пуст.\n\n"
        + json.dumps(facts, ensure_ascii=False, indent=2)
        + "\n\nВерни только JSON с ключами summary и reasons."
    )
    return [
        {"role": "system", "content": POLICY},
        {"role": "user", "content": user},
    ]


def _percent(value) -> str:
    return f"{float(value) * 100:.1f}%"


def _category_tokens(prediction: dict, category: str | None) -> list[dict]:
    by_category = prediction.get("top_tokens_by_category") or {}
    if category and isinstance(by_category.get(category), list):
        return by_category[category]
    return prediction.get("top_tokens") or []


def _highest_category(categories: dict) -> str | None:
    if not categories:
        return None
    return max(
        categories,
        key=lambda category: float(
            (categories[category] or {}).get("probability", 0.0)
        ),
    )


def _fallback(prediction: dict, reason: str) -> Explanation:
    label = prediction["label"]
    categories = prediction.get("categories") or {}
    token_category = prediction.get("top_tokens_category") or _highest_category(
        categories
    )

    if label == "ham":
        summary, reasons = _ham_explanation(prediction, categories, token_category)
    else:
        summary, reasons = _label_explanation(
            prediction, categories, label, token_category
        )

    if len(reasons) < 2:
        reasons.append(
            "Решение основано на совокупности TF-IDF признаков, а не на одном слове."
        )
    reasons.append(
        "Уверенность — вероятность категории, а не доказательство нарушения."
    )
    return Explanation(
        summary=summary,
        reasons=reasons[:6],
        source="deterministic",
        fallback_reason=reason,
    )


def _label_explanation(
    prediction: dict, categories: dict, label: str, token_category: str | None
) -> tuple[str, list[str]]:
    info = categories.get(label) or {}
    probability = float(info.get("probability", prediction["confidence"]))
    threshold = float(info.get("threshold", 0.5))
    tokens = _category_tokens(prediction, token_category or label)
    positive = [t for t in tokens if t.get("direction") == label][:3]
    negative = [t for t in tokens if t.get("direction") == "ham"][:2]

    if positive:
        lead = ", ".join(t["token"] for t in positive)
    else:
        lead = "совокупность признаков категории"

    summary = (
        f"Модель отнесла сообщение к категории {LABEL_RU.get(label, label)} "
        f"с вероятностью {_percent(probability)} при пороге "
        f"{_percent(threshold)}. В сторону этой категории сработали: {lead}. "
        "Это статистический сигнал, он не является доказательством."
    )

    reasons = [
        (
            f"Вероятность {label} — {_percent(probability)}, порог — "
            f"{_percent(threshold)}."
        )
    ]
    for token in positive:
        reasons.append(
            f"Слово «{token['token']}» дало вклад "
            f"{float(token['contribution']):+.2f} в сторону {label}."
        )
    for token in negative:
        reasons.append(
            f"Слово «{token['token']}» дало вклад "
            f"{float(token['contribution']):+.2f} в сторону ham."
        )
    reasons.append(
        "Итоговая метка — категория с наибольшей вероятностью среди прошедших порог."
    )
    return summary, reasons


def _ham_explanation(
    prediction: dict, categories: dict, token_category: str | None
) -> tuple[str, list[str]]:
    if not categories:
        summary = (
            "Обученные категории не обнаружили признаков нежелательного или "
            "опасного текста, поэтому итоговая метка — ham (обычное сообщение). "
            "Это статистический сигнал, он не является доказательством."
        )
        return summary, [
            "Ни одна обученная категория не вернула вероятность выше порога.",
            "Решение основано на совокупности TF-IDF признаков.",
        ]

    highest = token_category or _highest_category(categories)
    info = categories.get(highest) or {}
    probability = float(info.get("probability", 0.0))
    threshold = float(info.get("threshold", 0.5))

    summary = (
        "Ни одна категория не пересекла свой порог: максимальная вероятность — "
        f"{LABEL_RU.get(highest, highest)} {_percent(probability)} при пороге "
        f"{_percent(threshold)}, поэтому итоговая метка — ham (обычное "
        "сообщение). Это статистический сигнал, он не является доказательством."
    )

    reasons = [
        (
            f"Вероятность {highest} — {_percent(probability)}, это ниже порога "
            f"{_percent(threshold)}."
        )
    ]
    below = [
        category
        for category, category_info in categories.items()
        if isinstance(category_info, dict) and not category_info.get("detected")
    ]
    if below:
        reasons.append(
            "Ниже порога остались категории: " + ", ".join(below) + "."
        )

    tokens = _category_tokens(prediction, highest)
    for token in tokens[:3]:
        direction = token.get("direction") or "ham"
        reasons.append(
            f"Слово «{token['token']}» дало вклад "
            f"{float(token['contribution']):+.2f} в сторону {direction}."
        )
    return summary, reasons


async def explain_text(text: str) -> Explanation:
    """Explain the classifier decision, with a deterministic fallback.

    The raw message is never sent to the provider: only the label, category
    probabilities/thresholds, the model's top token contributions, and aggregate
    metrics are sent.
    """

    prediction, facts = await run_in_threadpool(_facts, text)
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
