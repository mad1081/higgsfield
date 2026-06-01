"""Turn -> structured memory extraction.

Primary path is an LLM with a strict JSON schema. The model is asked to emit
canonical topic *keys* (e.g. ``employment``, ``location``, ``pet.name``) so the
store can detect when a new statement supersedes an old one. A rule-based
fallback runs when no LLM is configured (or the call fails) so the endpoint
always returns *something* structured rather than raw message text.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from . import llm

log = logging.getLogger("memory.extraction")

VALID_TYPES = {"fact", "preference", "opinion", "event"}

_SYSTEM = """You extract durable, structured memories about a user from a \
conversation turn. Return ONLY JSON: {"memories": [ ... ]}.

Each memory object has:
- "subject": WHO the memory is about. Use "user" for the user themselves.
    For a fact the user states about ANOTHER person, use that person's name or
    relationship as the subject (e.g. "sister Maya", "friend Dave", "wife Elena").
    CRITICAL: never attribute a third party's facts to the user. "My sister Maya
    lives in Toronto" -> {subject:"sister Maya", key:"location", value:"Lives in Toronto"},
    NOT subject "user". Only the user's own facts get subject "user".
- "type": one of "fact", "preference", "opinion", "event".
    fact        = stable personal fact (job, location, family, pets, name).
    preference  = a like/dislike or working style ("prefers concise answers").
    opinion     = a stance that may evolve ("thinks TypeScript generics are annoying").
    event       = something that happened at a point in time ("debugged a React perf issue").
- "key": a short canonical snake_case topic id, STABLE across phrasings, so a
    later statement on the same topic maps to the same key. Examples:
    employment, location, name, diet, pet_name, family_spouse,
    pref_response_style, opinion_typescript, language_python.
    Use the same key for the same real-world topic even if wording differs.
- "value": a concise third-person statement of the current truth
    (e.g. "Works at Notion as a PM", "Lives in Berlin", "Has a dog named Biscuit").
- "confidence": 0.0-1.0. Explicit first-person statements ~0.9; implicit/inferred ~0.6.

Rules:
- Capture IMPLICIT facts: "walking Biscuit this morning" -> pet_name = dog named Biscuit.
- Handle CORRECTIONS: "actually I meant X" / "sorry, not X - Y" -> emit the corrected value only.
- Prefer the user's MOST RECENT stated value when the turn contradicts itself.
- Do NOT invent facts. Only extract what is supported by the text.
- Skip pure pleasantries and the assistant's own statements unless they confirm a user fact.
- Events keep their own moment; do not collapse two different events into one key."""

_USER_TMPL = """Conversation turn (most recent user intent matters most):
{conversation}

Return the JSON now."""


def extract(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    convo = _render(messages)
    if not convo.strip():
        return []
    if llm.available():
        result = llm.complete_json(_SYSTEM, _USER_TMPL.format(conversation=convo))
        mems = _normalize(result)
        if mems is not None:
            return mems
        log.info("LLM extraction empty/failed; using rule-based fallback")
    return _rule_based(messages)


def _render(messages: list[dict[str, str]]) -> str:
    lines = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        name = m.get("name")
        label = f"{role}({name})" if name else role
        lines.append(f"{label}: {content}")
    return "\n".join(lines)


def _normalize(result: Any) -> list[dict[str, Any]] | None:
    if result is None:
        return None
    items = result.get("memories") if isinstance(result, dict) else result
    if not isinstance(items, list):
        return None
    out: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        value = str(it.get("value", "")).strip()
        key = str(it.get("key", "")).strip().lower().replace(" ", "_")
        if not value or not key:
            continue
        mtype = str(it.get("type", "fact")).strip().lower()
        if mtype not in VALID_TYPES:
            mtype = "fact"
        try:
            conf = float(it.get("confidence", 0.7))
        except (TypeError, ValueError):
            conf = 0.7
        subject = str(it.get("subject", "user")).strip().lower() or "user"
        out.append(
            {
                "subject": subject[:60],
                "type": mtype,
                "key": key[:80],
                "value": value[:500],
                "confidence": max(0.0, min(1.0, conf)),
            }
        )
    return out


# --- Rule-based fallback ---------------------------------------------------
# Deliberately small but high-precision: catches the most common personal
# facts so the service is useful even with no LLM key. Documented as a fallback.

# Capitalized proper-noun sequence (company, city, pet, person).
_PROPER = r"([A-Z][\w&.']*(?:\s+[A-Z][\w&.']*)*)"

_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    ("fact", "employment", re.compile(r"(?i:\bi\s+(?:just\s+|recently\s+|now\s+)?(?:(?:work|working|am working)\s+(?:at|for|with)|(?:started|joined)(?:\s+(?:at|for|with))?)\s+)" + _PROPER)),
    ("fact", "location", re.compile(r"(?i:\b(?:i\s+|i'm\s+|i am\s+|we\s+)(?:just\s+|recently\s+|now\s+|currently\s+)?(?:live|living|moved|relocated|based)\s+(?:in|to)\s+)" + _PROPER)),
    ("fact", "pet_name", re.compile(r"\b(?:my\s+(?:dog|cat|pet)\s+(?:is\s+)?(?:named\s+|called\s+)?|walking\s+|feeding\s+|walked\s+)([A-Z][a-z]{1,20})\b")),
    ("fact", "name", re.compile(r"\b(?:my name is|call me|name's)\s+([A-Z][a-z]{1,20})\b")),
    ("preference", "diet", re.compile(r"\b(?:i'?m|i am)\s+(?:a\s+)?(vegetarian|vegan|pescatarian)\b", re.I)),
    ("fact", "allergy", re.compile(r"\b(?:allergic to|allergy to)\s+([a-z][\w ,]{1,40})", re.I)),
    ("preference", "pref_response_style", re.compile(r"\bi\s+(?:prefer|like|want)\s+([\w ,]{2,40}?\s+(?:answers|responses|replies))", re.I)),
]


def _rule_based(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for m in messages:
        if m.get("role") != "user":
            continue
        text = (m.get("content") or "").strip()
        if not text:
            continue
        for mtype, key, pat in _PATTERNS:
            match = pat.search(text)
            if not match:
                continue
            captured = match.group(1).strip().rstrip(".,!? ")
            if not captured:
                continue
            value = _phrase(key, captured)
            if (key, value.lower()) in seen:
                continue
            seen.add((key, value.lower()))
            out.append({"subject": "user", "type": mtype, "key": key,
                        "value": value, "confidence": 0.6})
    return out


def _phrase(key: str, captured: str) -> str:
    templates = {
        "employment": f"Works at {captured}",
        "location": f"Lives in {captured}",
        "pet_name": f"Has a pet named {captured}",
        "name": f"Name is {captured}",
        "diet": f"Is {captured.lower()}",
        "allergy": f"Allergic to {captured}",
        "pref_response_style": f"Prefers {captured}",
    }
    return templates.get(key, captured)
