"""Provider-agnostic LLM client for extraction and query rewriting.

Supports Anthropic and OpenAI chat completions over HTTP. Callers ask for a
JSON object back; this module handles the provider-specific request shape and
robust JSON parsing (models occasionally wrap JSON in prose or code fences).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

import httpx

from .config import settings

log = logging.getLogger("memory.llm")

_JSON_BLOCK = re.compile(r"\{.*\}|\[.*\]", re.DOTALL)


def available() -> bool:
    return settings.llm_extraction_enabled


def complete_json(system: str, user: str, max_tokens: int = 1500) -> Optional[Any]:
    """Call the configured LLM and parse a JSON object/array from the reply."""
    if not available():
        return None
    try:
        if settings.extraction_provider == "anthropic":
            text = _anthropic(system, user, max_tokens)
        else:
            text = _openai(system, user, max_tokens)
    except Exception as exc:
        log.warning("LLM call failed (%s); falling back to rule-based path", exc)
        return None
    return _parse_json(text)


def _parse_json(text: Optional[str]) -> Optional[Any]:
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = re.sub(r"^json\s*", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(text)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _anthropic(system: str, user: str, max_tokens: int) -> str:
    resp = httpx.post(
        f"{settings.anthropic_base}/v1/messages",
        headers={
            "x-api-key": settings.anthropic_api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": settings.extraction_model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        },
        timeout=settings.llm_timeout,
    )
    resp.raise_for_status()
    parts = resp.json().get("content", [])
    return "".join(p.get("text", "") for p in parts if p.get("type") == "text")


def _openai(system: str, user: str, max_tokens: int) -> str:
    resp = httpx.post(
        f"{settings.openai_base}/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.extraction_model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
        },
        timeout=settings.llm_timeout,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]
