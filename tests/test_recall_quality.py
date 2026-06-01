"""Recall-quality self-eval driven by fixtures/.

Ingests the scripted conversations, runs each probe through /recall, and reports
'X of Y probes passed'. A probe passes when at least one expected substring
appears in the context and no forbidden (stale/fabricated) substring does.
"""

import json
from pathlib import Path

import pytest

FIX = Path(__file__).resolve().parent.parent / "fixtures"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _ingest(client, convos):
    uid = convos["user_id"]
    client.delete(f"/users/{uid}")
    for turn in convos["turns"]:
        r = client.post("/turns", json={
            "session_id": turn["session_id"],
            "user_id": uid,
            "messages": turn["messages"],
            "timestamp": turn["timestamp"],
            "metadata": {},
        })
        assert r.status_code == 201
    return uid


def _probe(client, uid, probe):
    ctx = client.post("/recall", json={
        "query": probe["query"],
        "session_id": "probe-session",
        "user_id": uid,
        "max_tokens": 512,
    }).json()["context"].lower()

    expect = [e.lower() for e in probe.get("expect_any", [])]
    forbidden = [f.lower() for f in probe.get("forbidden", [])]

    hit_expected = (not expect) or any(e in ctx for e in expect)
    no_forbidden = all(f not in ctx for f in forbidden)
    return hit_expected and no_forbidden


def test_recall_quality_fixture(client):
    convos = _load("conversations.json")
    probes = _load("probes.json")["probes"]
    uid = _ingest(client, convos)

    passed, report = 0, []
    for p in probes:
        ok = _probe(client, uid, p)
        passed += ok
        report.append(f"  [{'PASS' if ok else 'FAIL'}] {p['id']}: {p['note']}")

    total = len(probes)
    print(f"\n=== Recall self-eval: {passed}/{total} probes passed ===")
    print("\n".join(report))

    # Degraded mode (rule-based + BM25) baseline. LLM mode scores higher.
    assert passed >= round(total * 0.6), f"recall quality regressed: {passed}/{total}"


def test_supersession_chain_inspectable(client):
    convos = _load("conversations.json")
    uid = _ingest(client, convos)
    mems = client.get(f"/users/{uid}/memories").json()["memories"]

    employment = [m for m in mems if m["key"] == "employment"]
    assert len(employment) >= 2, "expected Stripe + Notion in history"
    active = [m for m in employment if m["active"]]
    assert len(active) == 1, "exactly one active employment fact"
    assert "Notion" in active[0]["value"]
    assert any(m["supersedes"] for m in employment), "supersession chain recorded"
