"""Safety/factuality gate for LLM explanations."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

from .contracts import LLMExplanation

FORBIDDEN_STEMS: tuple[str, ...] = (
    "мошенник",
    "преступник",
    "винов",
    "гарантированно",
    "обманщик",
)

# Whole-word checks: "банк"/"банковский" are legitimate words, and
# "не доказано" is a valid caveat. Substring checks would reject both.
FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<!не )\bдоказано\b"),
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
    for token in facts.get("top_tokens") or []:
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
