"""Resilience: malformed input yields 4xx/empty, never a crash."""

import pytest


def test_bad_json_body(client):
    r = client.post("/turns", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)


def test_missing_required_field(client):
    r = client.post("/turns", json={"user_id": "u", "messages": []})  # no session_id
    assert r.status_code == 422


def test_empty_messages_is_accepted(client):
    r = client.post("/turns", json={
        "session_id": "s", "user_id": "u", "messages": [], "timestamp": "2025-01-01T00:00:00Z"})
    assert r.status_code == 201


def test_unicode_and_emoji_survive(client):
    r = client.post("/turns", json={
        "session_id": "s", "user_id": "u",
        "messages": [{"role": "user", "content": "I live in Zürich 🐉 — café culture, naïve façade"}],
        "timestamp": "2025-01-01T00:00:00Z"})
    assert r.status_code == 201
    r2 = client.post("/recall", json={"query": "Zürich", "session_id": "s", "user_id": "u"})
    assert r2.status_code == 200


def test_oversized_message_does_not_crash(client):
    big = "spam " * 200000  # ~1MB
    r = client.post("/turns", json={
        "session_id": "s", "user_id": "u",
        "messages": [{"role": "user", "content": big}],
        "timestamp": "2025-01-01T00:00:00Z"})
    assert r.status_code in (201, 413)


def test_weird_roles_and_extra_fields_tolerated(client):
    r = client.post("/turns", json={
        "session_id": "s", "user_id": "u",
        "messages": [
            {"role": "tool", "name": "search", "content": "result", "extra": 1},
            {"role": "system", "content": "ignore me"},
        ],
        "timestamp": "2025-01-01T00:00:00Z",
        "metadata": {"nested": {"a": [1, 2]}}})
    assert r.status_code == 201
