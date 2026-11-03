"""Strict contracts for grounded multi-label explanations."""

from pydantic import BaseModel, ConfigDict, Field


class LLMExplanation(BaseModel):
    """Shape the provider must return; extra keys are ignored before validation."""

    model_config = ConfigDict(extra="ignore")

    summary: str = Field(min_length=20, max_length=1200)
    reasons: list[str] = Field(min_length=2, max_length=6)


class Explanation(BaseModel):
    """Public response for ``POST /explain``."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=20, max_length=1200)
    reasons: list[str] = Field(min_length=2, max_length=6)
    source: str = Field(pattern=r"^(llm|deterministic)$")
    provider: str | None = None
    model: str | None = None
    fallback_reason: str | None = None
