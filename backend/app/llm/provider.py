"""Async OpenAI-compatible provider for the explanation layer."""

from __future__ import annotations

import asyncio
import json
import re

import httpx

from app.config import settings

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ProviderError(RuntimeError):
    """Raised when the LLM provider cannot return a usable JSON object."""


class ProviderTimeout(ProviderError):
    """Raised when the provider exceeds the configured timeout."""


def _parse_content(content: str) -> dict:
    text = _FENCE_RE.sub("", content.strip())
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise ProviderError("provider returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise ProviderError("provider returned a non-object JSON value")
    return payload


async def chat_json(messages: list[dict]) -> dict:
    """Call ``/chat/completions`` and return the parsed JSON object."""

    if not settings.llm_api_key.strip():
        raise ProviderError("LLM_API_KEY is not configured")

    url = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.llm_api_key}",
        "Content-Type": "application/json",
        "User-Agent": "message-classifier/1.0",
        "X-Title": "message-classifier",
    }
    base_body = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_output_tokens,
        "stream": False,
    }
    attempts = max(1, settings.llm_max_retries + 1)

    async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
        for attempt in range(attempts):
            body = dict(base_body)
            if attempt == 0:
                body["response_format"] = {"type": "json_object"}
            try:
                response = await client.post(url, headers=headers, json=body)
            except httpx.TimeoutException as exc:
                if attempt + 1 >= attempts:
                    raise ProviderTimeout("provider timeout") from exc
                await asyncio.sleep(1 + attempt)
                continue
            except httpx.HTTPError as exc:
                if attempt + 1 >= attempts:
                    raise ProviderError("provider network error") from exc
                await asyncio.sleep(1 + attempt)
                continue

            if response.status_code == 400 and "response_format" in body:
                # Some compatible endpoints reject JSON mode; retry once
                # without it and parse the fenced JSON ourselves.
                continue
            if response.status_code == 429 or response.status_code >= 500:
                if attempt + 1 >= attempts:
                    raise ProviderError(
                        f"provider HTTP {response.status_code}"
                    )
                await asyncio.sleep(1 + attempt)
                continue
            if response.status_code >= 400:
                raise ProviderError(f"provider HTTP {response.status_code}")

            data = response.json()
            choices = data.get("choices") if isinstance(data, dict) else None
            if not choices:
                raise ProviderError("provider returned no choices")
            message = choices[0].get("message", {})
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ProviderError("provider returned empty content")
            return _parse_content(content)

    raise ProviderError("provider retry budget exhausted")
