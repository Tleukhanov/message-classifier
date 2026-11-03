"""Grounded LLM explanations for multi-label predictions."""

from .contracts import Explanation, LLMExplanation
from .explain import explain_text
from .provider import ProviderError, ProviderTimeout, chat_json
from .validator import ExplanationValidationError, validate_llm_payload

__all__ = [
    "Explanation",
    "ExplanationValidationError",
    "LLMExplanation",
    "ProviderError",
    "ProviderTimeout",
    "chat_json",
    "explain_text",
    "validate_llm_payload",
]
