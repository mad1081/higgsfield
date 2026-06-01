"""Write path: persist turns, extract memories, and evolve facts.

Supersession model
------------------
Memories are keyed by ``(scope, key)`` where scope is the user_id (or the
session_id when no user is given). When a new statement arrives on an existing
key:

* near-identical value  -> reinforce the existing row (bump confidence, refresh
  wording/timestamp). No new row.
* different value        -> the old row is marked ``active = 0`` and a new active
  row is inserted with ``supersedes`` pointing at it. History is preserved and
  inspectable; ``/recall`` only ever surfaces the active row.

Events are append-only — they describe a moment, so they never supersede.
"""

from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone

from .db import Database
from .embeddings import embedder, pack
from .extraction import extract
from .models import TurnRequest

log = logging.getLogger("memory.store")

_SIMILARITY_REINFORCE = 0.93


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class MemoryStore:
    def __init__(self, db: Database) -> None:
        self.db = db

    def add_turn(self, req: TurnRequest) -> str:
        turn_id = str(uuid.uuid4())
        ts = req.timestamp or _now()
        messages = [m.model_dump() for m in req.messages]
        turn_text = self._turn_text(messages)

        candidates = extract(messages)

        # One embedding round-trip for the turn plus every candidate memory.
        to_embed = [turn_text] + [c["value"] for c in candidates]
        vectors = embedder.embed(to_embed)
        turn_vec, mem_vecs = vectors[0], vectors[1:]

        scope = req.user_id or f"session:{req.session_id}"
        with self.db.write() as conn:
            conn.execute(
                "INSERT INTO turns (id, session_id, user_id, timestamp, text, "
                "raw_json, metadata_json, embedding, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    turn_id,
                    req.session_id,
                    req.user_id,
                    ts,
                    turn_text,
                    json.dumps(messages, ensure_ascii=False),
                    json.dumps(req.metadata, ensure_ascii=False),
                    pack(turn_vec) if turn_vec else None,
                    _now(),
                ),
            )
            conn.execute(
                "INSERT INTO turns_fts (turn_id, text) VALUES (?, ?)",
                (turn_id, turn_text),
            )
            for cand, vec in zip(candidates, mem_vecs):
                self._upsert_memory(conn, req, scope, turn_id, ts, cand, vec)
        return turn_id

    def _upsert_memory(self, conn, req, scope, turn_id, ts, cand, vec) -> None:
        key = cand["key"]
        value = cand["value"]
        mtype = cand["type"]
        confidence = cand["confidence"]
        subject = cand.get("subject", "user")

        # Events accumulate; everything else evolves by (subject, key) so a fact
        # about one person never supersedes the same-topic fact about another.
        if mtype != "event":
            existing = conn.execute(
                "SELECT * FROM memories WHERE active=1 AND key=? AND subject=? AND "
                "((user_id IS NOT NULL AND user_id=?) OR (user_id IS NULL AND session_id=?))",
                (key, subject, req.user_id, req.session_id),
            ).fetchall()
            for row in existing:
                if self._same_value(row, value, vec):
                    self._reinforce(conn, row, value, confidence, vec)
                    return
            if existing:
                newest = existing[-1]["id"]
                for row in existing:
                    self._supersede(conn, row["id"])
                new_id = self._insert(conn, req, scope, turn_id, ts, cand, vec, supersedes=newest)
                log.info("superseded %s -> %s (key=%s)", newest, new_id, key)
                return

        self._insert(conn, req, scope, turn_id, ts, cand, vec)

    def _same_value(self, row, value: str, vec) -> bool:
        if row["value"].strip().lower() == value.strip().lower():
            return True
        if vec and row["embedding"] is not None:
            from .embeddings import unpack

            if _cosine(vec, unpack(row["embedding"])) >= _SIMILARITY_REINFORCE:
                return True
        return False

    def _reinforce(self, conn, row, value, confidence, vec) -> None:
        new_conf = min(1.0, max(row["confidence"], confidence) + 0.05)
        conn.execute(
            "UPDATE memories SET value=?, confidence=?, updated_at=?, embedding=? WHERE id=?",
            (value, new_conf, _now(), pack(vec) if vec else row["embedding"], row["id"]),
        )
        conn.execute("DELETE FROM memories_fts WHERE mem_id=?", (row["id"],))
        prefix = "" if row["subject"] == "user" else f"{row['subject']} "
        conn.execute(
            "INSERT INTO memories_fts (mem_id, text) VALUES (?, ?)",
            (row["id"], f"{prefix}{row['key']} {value}"),
        )

    def _supersede(self, conn, mem_id: str) -> None:
        conn.execute(
            "UPDATE memories SET active=0, updated_at=? WHERE id=?", (_now(), mem_id)
        )
        conn.execute("DELETE FROM memories_fts WHERE mem_id=?", (mem_id,))

    def _insert(self, conn, req, scope, turn_id, ts, cand, vec, supersedes=None) -> str:
        mem_id = str(uuid.uuid4())
        subject = cand.get("subject", "user")
        # Third-party subjects are indexed too, so "where does my sister live"
        # can retrieve her facts by name.
        prefix = "" if subject == "user" else f"{subject} "
        text = f"{prefix}{cand['key']} {cand['value']}"
        conn.execute(
            "INSERT INTO memories (id, user_id, session_id, subject, type, key, value, "
            "confidence, source_session, source_turn, created_at, updated_at, "
            "supersedes, active, text, embedding) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                mem_id,
                req.user_id,
                req.session_id,
                subject,
                cand["type"],
                cand["key"],
                cand["value"],
                cand["confidence"],
                req.session_id,
                turn_id,
                _now(),
                _now(),
                supersedes,
                1,
                text,
                pack(vec) if vec else None,
            ),
        )
        conn.execute(
            "INSERT INTO memories_fts (mem_id, text) VALUES (?, ?)", (mem_id, text)
        )
        return mem_id

    @staticmethod
    def _turn_text(messages: list[dict]) -> str:
        parts = []
        for m in messages:
            content = (m.get("content") or "").strip()
            if content:
                parts.append(f"{m.get('role', 'user')}: {content}")
        return "\n".join(parts)

    # --- inspection / cleanup ---------------------------------------------
    def get_user_memories(self, user_id: str) -> list[dict]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self.db.write() as conn:
            self._purge(conn, "turns", "turns_fts", "turn_id", "session_id", session_id)
            self._purge(conn, "memories", "memories_fts", "mem_id", "session_id", session_id)

    def delete_user(self, user_id: str) -> None:
        with self.db.write() as conn:
            self._purge(conn, "turns", "turns_fts", "turn_id", "user_id", user_id)
            self._purge(conn, "memories", "memories_fts", "mem_id", "user_id", user_id)

    @staticmethod
    def _purge(conn, table, fts, fts_id, column, value) -> None:
        ids = [
            r["id"]
            for r in conn.execute(
                f"SELECT id FROM {table} WHERE {column}=?", (value,)
            ).fetchall()
        ]
        for row_id in ids:
            conn.execute(f"DELETE FROM {fts} WHERE {fts_id}=?", (row_id,))
        conn.execute(f"DELETE FROM {table} WHERE {column}=?", (value,))
