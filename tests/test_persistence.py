"""Data must survive a service restart (simulated by tearing down the app and
re-opening the same DB file)."""

from conftest import make_turn


def _boot(db_path):
    from fastapi.testclient import TestClient

    from memory_service import config, main

    config.settings.db_path = db_path
    return TestClient(main.app)


def test_data_survives_restart(db_path):
    with _boot(db_path) as c1:
        c1.post("/turns", json=make_turn(session_id="p1", user_id="pu"))

    # Fresh app instance, same volume/file.
    with _boot(db_path) as c2:
        r = c2.post("/recall", json={
            "query": "Where does the user live?",
            "session_id": "p1",
            "user_id": "pu",
            "max_tokens": 512,
        })
        assert "Berlin" in r.json()["context"]
        assert c2.get("/users/pu/memories").json()["memories"]
