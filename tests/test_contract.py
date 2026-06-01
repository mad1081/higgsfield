"""Contract roundtrip: shapes and status codes for every endpoint."""

from conftest import make_turn


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_turn_then_recall_roundtrip(client):
    r = client.post("/turns", json=make_turn())
    assert r.status_code == 201
    assert isinstance(r.json()["id"], str)

    r = client.post("/recall", json={
        "query": "Where does this user live?",
        "session_id": "s2",
        "user_id": "u1",
        "max_tokens": 512,
    })
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    assert "Berlin" in body["context"]
    for c in body["citations"]:
        assert set(c) == {"turn_id", "score", "snippet"}


def test_search_shape(client):
    client.post("/turns", json=make_turn())
    r = client.post("/search", json={"query": "Berlin", "user_id": "u1", "limit": 5})
    assert r.status_code == 200
    results = r.json()["results"]
    assert isinstance(results, list)
    if results:
        assert set(results[0]) >= {"content", "score", "session_id", "timestamp", "metadata"}


def test_user_memories_structured(client):
    client.post("/turns", json=make_turn())
    r = client.get("/users/u1/memories")
    assert r.status_code == 200
    mems = r.json()["memories"]
    assert mems, "expected at least one extracted memory"
    m = mems[0]
    assert set(m) >= {"id", "type", "key", "value", "confidence", "active", "supersedes"}
    assert m["type"] in {"fact", "preference", "opinion", "event"}


def test_delete_session_and_user(client):
    client.post("/turns", json=make_turn(session_id="del-s", user_id="del-u"))
    assert client.delete("/sessions/del-s").status_code == 204
    assert client.delete("/users/del-u").status_code == 204
    assert client.get("/users/del-u/memories").json()["memories"] == []


def test_cold_recall_is_empty_not_error(client):
    r = client.post("/recall", json={"query": "anything", "session_id": "cold", "user_id": "nobody"})
    assert r.status_code == 200
    assert r.json() == {"context": "", "citations": []}
