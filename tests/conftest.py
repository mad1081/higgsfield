"""Shared test fixtures.

Tests run in degraded mode (no API keys): rule-based extraction + BM25-only
retrieval. That keeps the suite hermetic and fast while still exercising the
full write/recall/supersession path.
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Ensure no provider keys leak in from the host environment.
for _k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "VOYAGE_API_KEY",
           "EXTRACTION_PROVIDER", "EMBEDDING_PROVIDER", "MEMORY_AUTH_TOKEN"):
    os.environ.pop(_k, None)


@pytest.fixture
def db_path(tmp_path) -> str:
    return str(tmp_path / f"test-{uuid.uuid4().hex}.db")


@pytest.fixture
def client(db_path):
    from fastapi.testclient import TestClient

    from memory_service import config, main

    config.settings.db_path = db_path
    with TestClient(main.app) as c:
        yield c


def make_turn(session_id="s1", user_id="u1", messages=None, ts="2025-03-15T10:30:00Z"):
    if messages is None:
        messages = [
            {"role": "user", "content": "I just moved to Berlin from NYC last month."},
            {"role": "assistant", "content": "Berlin is great! How are you settling in?"},
        ]
    return {
        "session_id": session_id,
        "user_id": user_id,
        "messages": messages,
        "timestamp": ts,
        "metadata": {},
    }
