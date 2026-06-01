"""Concurrent sessions / different users must not bleed into each other."""

from conftest import make_turn


def test_users_do_not_bleed(client):
    client.post("/turns", json=make_turn(
        session_id="a", user_id="alice",
        messages=[{"role": "user", "content": "I work at Stripe and live in NYC."}]))
    client.post("/turns", json=make_turn(
        session_id="b", user_id="bob",
        messages=[{"role": "user", "content": "I work at Notion and live in Berlin."}]))

    alice = client.post("/recall", json={
        "query": "Where does the user work and live?",
        "session_id": "a", "user_id": "alice", "max_tokens": 512}).json()["context"]
    bob = client.post("/recall", json={
        "query": "Where does the user work and live?",
        "session_id": "b", "user_id": "bob", "max_tokens": 512}).json()["context"]

    assert "Stripe" in alice and "Notion" not in alice
    assert "Notion" in bob and "Stripe" not in bob


def test_same_user_shares_across_sessions(client):
    # Documented design: memories are user-scoped and intentionally shared.
    client.post("/turns", json=make_turn(
        session_id="s-x", user_id="carol",
        messages=[{"role": "user", "content": "I live in Berlin."}]))
    ctx = client.post("/recall", json={
        "query": "Where does the user live?",
        "session_id": "s-y", "user_id": "carol", "max_tokens": 512}).json()["context"]
    assert "Berlin" in ctx
