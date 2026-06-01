"""Read path: hybrid retrieval, fusion, and budget-aware context assembly.

Pipeline
--------
1. Query expansion — add light synonyms/entity terms so multi-hop questions
   ("city of the user with the dog named Biscuit") hit the right rows.
2. Retrieve memories and turns through two independent rankers:
   BM25 (FTS5) for exact/keyword matches and cosine over embeddings for
   semantics. Each returns a ranked list.
3. Fuse with Reciprocal Rank Fusion (RRF) — robust to the rankers being on
   different score scales, and it lets BM25 rescue keyword queries that pure
   vector search misses.
4. Assemble context under ``max_tokens`` with explicit priority:
   stable user facts first, then query-relevant memories, then recent episodes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Optional

from .db import Database
from .embeddings import embedder, unpack

_RRF_K = 60
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "is", "are", "was", "were", "what",
    "who", "where", "when", "which", "does", "do", "did", "this", "that", "user",
    "their", "they", "with", "and", "for", "about", "tell", "me", "has", "have",
}
# Cheap query expansion so lexical search bridges phrasing gaps.
_SYNONYMS = {
    "live": ["location", "lives", "city", "based"],
    "lives": ["location", "live", "city"],
    "city": ["location", "live", "lives"],
    "job": ["employment", "work", "works", "company"],
    "work": ["employment", "job", "company"],
    "works": ["employment", "job", "company"],
    "dog": ["pet", "pet_name"],
    "cat": ["pet", "pet_name"],
    "pet": ["pet_name", "dog", "cat"],
    "eat": ["diet", "food", "vegetarian"],
    "allergic": ["allergy"],
    "name": ["called"],
}

_FACT_TYPES = {"fact", "preference"}


@dataclass
class Item:
    id: str
    turn_id: str
    text: str
    mtype: str
    subject: str = "user"
    score: float = 0.0
    confidence: float = 0.7
    timestamp: str = ""
    session_id: Optional[str] = None
    extra: dict = field(default_factory=dict)


def _tokens(query: str) -> list[str]:
    words = re.findall(r"[\w']+", query.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _expand(query: str) -> list[str]:
    toks = _tokens(query)
    expanded = list(toks)
    for t in toks:
        expanded.extend(_SYNONYMS.get(t, []))
    # de-dupe, keep order
    seen, out = set(), []
    for t in expanded:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _fts_match(terms: list[str]) -> str:
    quoted = [f'"{t}"' for t in terms if t]
    return " OR ".join(quoted)


class Recall:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- low level rankers -------------------------------------------------
    def _scope_clause(self, user_id, session_id, table_alias=""):
        p = f"{table_alias}." if table_alias else ""
        if user_id:
            return f"{p}user_id = ?", [user_id]
        return f"{p}session_id = ?", [session_id]

    def _bm25_memories(self, conn, terms, user_id, session_id, k):
        match = _fts_match(terms)
        if not match:
            return []
        scope, params = self._scope_clause(user_id, session_id, "m")
        rows = conn.execute(
            "SELECT m.id FROM memories_fts f JOIN memories m ON m.id = f.mem_id "
            f"WHERE memories_fts MATCH ? AND m.active = 1 AND {scope} "
            "ORDER BY bm25(memories_fts) LIMIT ?",
            [match, *params, k],
        ).fetchall()
        return [r["id"] for r in rows]

    def _bm25_turns(self, conn, terms, user_id, session_id, k):
        match = _fts_match(terms)
        if not match:
            return []
        scope, params = self._scope_clause(user_id, session_id, "t")
        rows = conn.execute(
            "SELECT t.id FROM turns_fts f JOIN turns t ON t.id = f.turn_id "
            f"WHERE turns_fts MATCH ? AND {scope} "
            "ORDER BY bm25(turns_fts) LIMIT ?",
            [match, *params, k],
        ).fetchall()
        return [r["id"] for r in rows]

    def _vector_rank(self, rows, qvec, k):
        if not qvec:
            return []
        scored = []
        for r in rows:
            if r["embedding"] is None:
                continue
            scored.append((r["id"], _cosine(qvec, unpack(r["embedding"]))))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [i for i, _ in scored[:k]]

    # --- fusion ------------------------------------------------------------
    @staticmethod
    def _rrf(*ranked_lists) -> dict[str, float]:
        scores: dict[str, float] = {}
        for ranked in ranked_lists:
            for rank, item_id in enumerate(ranked):
                scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
        return scores

    def _fetch_memories(self, conn, user_id, session_id):
        scope, params = self._scope_clause(user_id, session_id)
        return conn.execute(
            f"SELECT * FROM memories WHERE active = 1 AND {scope}", params
        ).fetchall()

    def _fetch_turns(self, conn, user_id, session_id):
        scope, params = self._scope_clause(user_id, session_id)
        return conn.execute(
            f"SELECT * FROM turns WHERE {scope} ORDER BY created_at DESC LIMIT 200",
            params,
        ).fetchall()

    # --- public API --------------------------------------------------------
    def retrieve(self, query, user_id, session_id, k=20):
        """Return fused, ranked Items across memories and turns."""
        terms = _expand(query)
        qvec = embedder.embed_one(query) if query.strip() else None

        with self.db.read() as conn:
            mem_rows = {r["id"]: r for r in self._fetch_memories(conn, user_id, session_id)}
            turn_rows = {r["id"]: r for r in self._fetch_turns(conn, user_id, session_id)}

            mem_bm25 = self._bm25_memories(conn, terms, user_id, session_id, k)
            turn_bm25 = self._bm25_turns(conn, terms, user_id, session_id, k)

        mem_vec = self._vector_rank(list(mem_rows.values()), qvec, k)
        turn_vec = self._vector_rank(list(turn_rows.values()), qvec, k)

        mem_scores = self._rrf(mem_bm25, mem_vec)
        turn_scores = self._rrf(turn_bm25, turn_vec)

        items: list[Item] = []
        for mem_id, row in mem_rows.items():
            items.append(
                Item(
                    id=mem_id,
                    turn_id=row["source_turn"] or "",
                    text=row["value"],
                    mtype=row["type"],
                    subject=row["subject"],
                    score=mem_scores.get(mem_id, 0.0),
                    confidence=row["confidence"],
                    timestamp=row["created_at"],
                    session_id=row["session_id"],
                    extra={"key": row["key"]},
                )
            )
        for turn_id, row in turn_rows.items():
            score = turn_scores.get(turn_id, 0.0)
            if score <= 0:
                continue  # episodic content must earn its place (noise resistance)
            items.append(
                Item(
                    id=turn_id,
                    turn_id=turn_id,
                    text=_summarize_turn(row["text"]),
                    mtype="turn",
                    score=score,
                    timestamp=row["timestamp"] or row["created_at"],
                    session_id=row["session_id"],
                )
            )
        items.sort(key=lambda i: i.score, reverse=True)
        return items

    def recall(self, query, user_id, session_id, max_tokens=1024):
        items = self.retrieve(query, user_id, session_id, k=30)
        if not items:
            return {"context": "", "citations": []}

        is_self = lambda i: i.subject == "user"
        self_facts = [i for i in items if i.mtype in _FACT_TYPES and is_self(i)]
        opinions = [i for i in items if i.mtype == "opinion" and is_self(i)]
        other_facts = [i for i in items if i.mtype != "event" and not is_self(i)]
        episodes = [i for i in items if i.mtype in ("event", "turn")]

        # Priority: the user's own stable facts (relevance, then confidence) ->
        # their opinions -> facts about people they know (kept separate so they
        # never masquerade as the user's facts) -> query-relevant episodes.
        self_facts.sort(key=lambda i: (i.score, i.confidence), reverse=True)
        opinions.sort(key=lambda i: (i.score, i.confidence), reverse=True)
        other_facts.sort(key=lambda i: (i.score, i.confidence), reverse=True)
        episodes.sort(key=lambda i: (i.score, i.timestamp), reverse=True)

        budget = max(64, max_tokens)
        used = 0
        citations = []
        fact_lines, opinion_lines, other_lines, episode_lines = [], [], [], []

        def take(item, bucket, prefix=""):
            nonlocal used
            line = f"- {prefix}{item.text}"
            cost = _est_tokens(line)
            if used + cost > budget:
                return False
            bucket.append(line)
            used += cost
            citations.append(
                {"turn_id": item.turn_id, "score": round(item.score, 4),
                 "snippet": item.text[:200]}
            )
            return True

        # User facts/opinions/known-people share ~70% of the budget; episodes fill the rest.
        fact_budget = int(budget * 0.7)
        for it in self_facts:
            if used >= fact_budget:
                break
            take(it, fact_lines)
        for it in opinions:
            if used >= fact_budget:
                break
            take(it, opinion_lines)
        for it in other_facts:
            if used >= fact_budget:
                break
            take(it, other_lines, prefix=f"{it.subject}: ")
        for it in episodes:
            date = (it.timestamp or "")[:10]
            prefix = f"[{date}] " if date else ""
            if not take(it, episode_lines, prefix):
                break

        context = _format(fact_lines, opinion_lines, other_lines, episode_lines)
        return {"context": context, "citations": citations}

    def search(self, query, user_id, session_id, limit=10):
        items = self.retrieve(query, user_id, session_id, k=max(limit * 2, 20))
        results = []
        for it in items[:limit]:
            results.append(
                {
                    "content": it.text,
                    "score": round(it.score, 4),
                    "session_id": it.session_id,
                    "timestamp": it.timestamp,
                    "metadata": {"type": it.mtype, "subject": it.subject, **it.extra},
                }
            )
        return results


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _est_tokens(text: str) -> int:
    return max(1, math.ceil(len(text) / 4))


def _summarize_turn(text: str, limit: int = 240) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _format(fact_lines, opinion_lines, other_lines, episode_lines) -> str:
    blocks = []
    if fact_lines:
        blocks.append("## Known facts about this user\n" + "\n".join(fact_lines))
    if opinion_lines:
        blocks.append("## Stated opinions\n" + "\n".join(opinion_lines))
    if other_lines:
        blocks.append("## About people they know\n" + "\n".join(other_lines))
    if episode_lines:
        blocks.append("## Relevant from recent conversations\n" + "\n".join(episode_lines))
    return "\n\n".join(blocks)
