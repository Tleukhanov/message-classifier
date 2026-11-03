"""Safety/factuality gate for LLM explanations."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from .contracts import LLMExplanation

FORBIDDEN_STEMS: tuple[str, ...] = (
    "мошенн",
    "преступ",
    "винов",
    "гарантированно",
    "обман",
)

# Whole-word checks: "банк"/"банковский" are legitimate words, and
# "не доказано"/"не доказана" are valid caveats. Substring checks would reject
# both. The stem covers "доказано", "доказана", "доказаны".
FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!не )\bдоказан\w*"),
    re.compile(r"\bбан\b"),
    re.compile(r"\bзабан\w*"),
)

REQUIRED_NEGATIONS: tuple[str, ...] = (
    "не является доказательством",
    "не доказательство",
    "не доказательств",
)

_NUMBER_RE = re.compile(r"(?<![\w])(\d+(?:[.,]\d+)?)")
_FORMATTING_NUMBERS = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 95.0, 100.0)


class ExplanationValidationError(ValueError):
    """Raised when an LLM answer invents facts or accuses the sender."""


def validate_llm_payload(payload: dict, facts: dict) -> LLMExplanation:
    """Validate a provider JSON object against the classifier facts."""

    try:
        explanation = LLMExplanation.model_validate(payload)
    except ValueError as exc:
        raise ExplanationValidationError(f"invalid explanation schema: {exc}") from exc

    for reason in explanation.reasons:
        if not 3 <= len(reason.strip()) <= 300:
            raise ExplanationValidationError("reason length is outside 3..300")

    combined = " ".join([explanation.summary, *explanation.reasons]).casefold()
    for stem in FORBIDDEN_STEMS:
        if stem in combined:
            raise ExplanationValidationError(f"forbidden accusation stem: {stem}")
    for pattern in FORBIDDEN_PATTERNS:
        match = pattern.search(combined)
        if match:
            raise ExplanationValidationError(
                f"forbidden accusation term: {match.group(0)}"
            )

    summary = explanation.summary.casefold()
    if not any(phrase in summary for phrase in REQUIRED_NEGATIONS):
        raise ExplanationValidationError(
            "summary must say that the signal is not proof"
        )

    allowed = _allowed_numbers(facts)
    for text in [explanation.summary, *explanation.reasons]:
        for raw in _NUMBER_RE.findall(text):
            number = float(raw.replace(",", "."))
            if not _number_allowed(number, allowed, raw=raw):
                raise ExplanationValidationError(
                    f"unverified number in explanation: {raw}"
                )

    return explanation


def _add_token_numbers(values: list[float], tokens) -> None:
    for token in tokens or []:
        if not isinstance(token, dict):
            continue
        contribution = token.get("contribution")
        if isinstance(contribution, (int, float)):
            values.extend((abs(float(contribution)), abs(float(contribution)) * 100))
        # Tokens such as "0800", "123", "1000" are real model features.
        # The LLM is allowed to quote them; do not treat them as invented.
        token_text = token.get("token")
        if isinstance(token_text, str):
            for raw in _NUMBER_RE.findall(token_text):
                values.append(float(raw.replace(",", ".")))


def _walk_numbers(value, values: list[float]) -> None:
    """Whitelist every numeric fact that is actually sent to the provider."""

    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        values.extend((float(value), float(value) * 100))
        return
    if isinstance(value, dict):
        for nested in value.values():
            _walk_numbers(nested, values)
        return
    if isinstance(value, (list, tuple)):
        for nested in value:
            _walk_numbers(nested, values)


def _allowed_numbers(facts: dict) -> list[float]:
    values: list[float] = [*_FORMATTING_NUMBERS]
    confidence = facts.get("confidence")
    if isinstance(confidence, (int, float)):
        values.extend((float(confidence), float(confidence) * 100))

    metrics = facts.get("metrics") or {}
    for key in ("accuracy", "f1_macro"):
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            values.extend((float(value), float(value) * 100))
    per_category = metrics.get("per_category") or metrics.get("metrics")
    if isinstance(per_category, dict):
        for category_metrics in per_category.values():
            if not isinstance(category_metrics, dict):
                continue
            for key in ("precision", "recall", "f1", "roc_auc", "accuracy"):
                value = category_metrics.get(key)
                if isinstance(value, (int, float)):
                    values.extend((float(value), float(value) * 100))

    categories = facts.get("categories") or {}
    if isinstance(categories, dict):
        for category_facts in categories.values():
            if not isinstance(category_facts, dict):
                continue
            for key in ("probability", "threshold"):
                value = category_facts.get(key)
                if isinstance(value, (int, float)):
                    values.extend((float(value), float(value) * 100))

    _add_token_numbers(values, facts.get("top_tokens"))
    by_category = facts.get("top_tokens_by_category") or {}
    if isinstance(by_category, dict):
        for tokens in by_category.values():
            _add_token_numbers(values, tokens)

    # Metrics include support/negatives/train sizes/holdout rows. They are
    # sent to the provider, so a grounded answer must be allowed to quote them.
    _walk_numbers(facts, values)
    return values


def _number_allowed(candidate: float, allowed: Iterable[float], *, raw: str) -> bool:
    decimals = len(raw.replace(",", ".").partition(".")[2])
    for value in allowed:
        if math.isclose(candidate, value, rel_tol=1e-3, abs_tol=5e-3):
            return True
        if math.isclose(candidate / 100.0, value, rel_tol=1e-3, abs_tol=5e-3):
            return True
        if 0 < decimals <= 3 and round(candidate, decimals) == round(value, decimals):
            return True
    return False
