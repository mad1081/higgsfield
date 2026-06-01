"""SQLite storage layer.

One file on a Docker volume holds everything: raw turns, extracted memories,
and two FTS5 virtual tables that provide BM25 lexical ranking. Embeddings are
stored as float32 blobs alongside each row and scored with numpy at query time
(brute force is more than fast enough at single-user scale; see README for the
sqlite-vec scaling path).

Concurrency: a single connection shared across the FastAPI threadpool, guarded
by a re-entrant lock, with WAL enabled so readers never block the writer.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id            TEXT PRIMARY KEY,
    session_id    TEXT NOT NULL,
    user_id       TEXT,
    timestamp     TEXT,
    text          TEXT NOT NULL,
    raw_json      TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    embedding     BLOB,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_user ON turns(user_id);

CREATE TABLE IF NOT EXISTS memories (
    id             TEXT PRIMARY KEY,
    user_id        TEXT,
    session_id     TEXT,
    subject        TEXT NOT NULL DEFAULT 'user',
    type           TEXT NOT NULL,
    key            TEXT NOT NULL,
    value          TEXT NOT NULL,
    confidence     REAL NOT NULL DEFAULT 0.7,
    source_session TEXT,
    source_turn    TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    supersedes     TEXT,
    active         INTEGER NOT NULL DEFAULT 1,
    text           TEXT NOT NULL,
    embedding      BLOB
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_mem_session ON memories(session_id);
CREATE INDEX IF NOT EXISTS idx_mem_active ON memories(active);
CREATE INDEX IF NOT EXISTS idx_mem_key ON memories(user_id, subject, key, active);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    mem_id UNINDEXED, text, tokenize = 'porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    turn_id UNINDEXED, text, tokenize = 'porter unicode61'
);
"""


class Database:
    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Additive migrations for volumes created by an earlier schema."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)")}
        if "subject" not in cols:
            self._conn.execute(
                "ALTER TABLE memories ADD COLUMN subject TEXT NOT NULL DEFAULT 'user'"
            )

    @contextmanager
    def write(self) -> Iterator[sqlite3.Connection]:
        """Exclusive transaction; commits on success, rolls back on error."""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._conn.close()
