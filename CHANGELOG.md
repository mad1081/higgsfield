# Changelog

Iteration history for the memory service. Each entry records *what changed*,
*why*, *what I observed* (with metrics from the `fixtures/` self-eval), and
*what was still broken* going into the next iteration.

Two self-eval surfaces are referenced below:
- the hermetic unit fixture `tests/test_recall_quality.py` (no API keys; rule-based
  + BM25), reported as *probes passed / total*; and
- from v1.0 on, an **adversarial harness** (`eval/run_eval.py` against the live
  full LLM + embedding pipeline, graded by **deterministic checks + an
  LLM-as-judge**), reported as `det / judge / hallucinations`. Numbers are logged
  to `eval/results.jsonl`.

---

## v1.1 — Subject-aware extraction & recall

**What changed**
- Added a **`subject`** dimension to every memory: `"user"` for the user, or the
  named third party (`"friend dave"`, `"sister maya"`) for facts the user states
  about other people.
- Extraction now attributes each memory to its subject. Supersession is scoped by
  `(subject, key)`, so a fact about one person can't overwrite the same-topic fact
  about another.
- `/recall` separates the user's own facts ("## Known facts about this user") from
  third-party facts ("## About people they know"), instead of dumping everything
  under the user's header.

**Why**
Building an **adversarial eval** (8 scenarios that try to break the *full* LLM
pipeline, not the fallback) surfaced two failures that the easy fixture hid:
- *Attribution:* a friend's job/city leaked into the user's "known facts."
- *Mis-attribution:* facts about a sister ("Maya is a pediatrician in Toronto")
  were stored as the **user's** facts (user "lives in Toronto"), which then
  produced a multi-hop hallucination.

Both traced to one missing concept — the system had no idea *who a fact was about*.

**Result** (`eval/scenarios_hard.json`, full OpenAI pipeline, LLM-judge):

| | deterministic | judge correct | hallucinations |
|---|---|---|---|
| v1.0 | 7/9 | 8/9 | 1 |
| **v1.1** | **9/9** | **9/9** | **0** |

Verified at the storage layer: Maya's facts now carry `subject="sister maya"` and
never appear as the user's; the attribution probes pass; the multi-hop trip
question resolves to Toronto with no hallucination. Unit suite stays 17/17.

**Next**
- Subject strings aren't canonicalized yet (`"sister"` vs `"sister maya"` are
  distinct). v1.2: entity resolution + explicit multi-hop linking
  ("my sister" → Maya → Maya.location) so chaining is robust under tight budgets
  rather than relying on the reader to connect surfaced facts.

---

## v1.0 — Adversarial eval harness + honest baseline

**What changed:** built `eval/run_eval.py` with LLM-as-judge (deterministic
substring checks + an independent model grading correctness and hallucination).
The easy unit fixture saturated at **12/12** on the full LLM pipeline — useless
for iteration. Built a harder 9-probe adversarial set (`eval/scenarios_hard.json`)
→ honest baseline **7/9 det, 8/9 judge, 1 halluc**.

**Why:** a CHANGELOG of "12/12 → 12/12" proves nothing; genuine iteration needs
probes that break the *real* pipeline, not the fallback.

**Result:** the baseline exposed two failures — both subject attribution (a
friend's facts leaking into the user's profile; a sister's city mis-stored as the
user's). → v1.1.

---

## v0.5 — Budget-aware context assembly, robustness, degraded-mode self-eval

**What changed**
- `/recall` now assembles context under an explicit token budget with priority
  ordering: **stable user facts → opinions → query-relevant episodes**. Facts get
  up to 70% of the budget; episodes fill the remainder. Token cost is estimated
  at ~4 chars/token and lines are added greedily until the budget is hit.
- Episodic (raw-turn) content is **gated by retrieval score** — it must earn its
  place via BM25/vector, otherwise it's dropped. This is the noise-resistance
  lever: unrelated queries get only stable facts (or nothing), never fabricated
  episodes.
- Hardened input handling: 413 on oversized bodies, lenient message parsing
  (unknown roles, extra fields, non-string content coerced), unicode-safe storage,
  global exception handler so a bad row returns 500 rather than crashing the worker.

**Why**
The contract requires respecting `max_tokens` and prioritizing under pressure.
A flat "dump everything" recall blows the budget and drowns the signal; the eval
explicitly scores triage logic.

**Observed**
- Degraded-mode self-eval: **6/6 probes**.
- While wiring the fixture I caught a real bug: the `employment`/`location`
  regexes had lost their case-insensitivity flag, so `\bi` never matched the
  capitalized "I" in real sentences. Extraction silently returned nothing for
  those topics. Fixing it (scoped `(?i:...)` prefix + case-sensitive proper-noun
  capture) moved the fixture from **3/6 → 6/6**. Lesson: the fixture is the only
  reason this didn't ship broken.
- Live container (LLM extraction, BM25-only): smoke test returns correctly typed
  memories and the right current fact.

**Next**
- A cross-encoder reranker would likely lift precision on longer histories.
- Opinion-arc summarization is still only partial (see Fact evolution in README).
- Easy fixture saturated at 12/12 on the full LLM pipeline → needed an
  adversarial harness. → v1.0 eval work.

---

## v0.4 — Hybrid retrieval with reciprocal rank fusion + multi-hop expansion

**What changed**
- Added **BM25** (SQLite FTS5, `porter unicode61`) alongside cosine vector search
  and fused the two ranked lists with **Reciprocal Rank Fusion** (`k=60`).
- Added cheap **query expansion**: stopword stripping + a small synonym map
  (`live→location/city`, `dog→pet/pet_name`, `job→employment/work`, …) so lexical
  search bridges the gap between question phrasing and stored memory keys.
- Made vector search **optional**: if no embedding key is configured, retrieval
  runs BM25-only instead of failing.

**Why**
Pure cosine top-k missed keyword-heavy probes like *"what's the dog's name?"*
where exact token overlap matters more than semantic similarity. The spec calls
this out directly ("vanilla cosine-top-k will not score"). RRF is scale-free, so
I don't have to normalize BM25 scores against cosine — it fuses on rank.

**Observed**
- The multi-hop probe (*"city of the user with the dog named Biscuit"*) passes:
  because memories are user-scoped, surfacing **all** active facts for the user
  plus query-relevant ranking connects "pet=Biscuit" and "location=Berlin"
  without an explicit graph walk.
- BM25-only mode (no embeddings) still passes the fixture, which de-risks the
  no-embedding-key eval scenario.

**Next**
- Context assembly was still naive (concatenate until cut off) — needed real
  priority logic under budget. → v0.5.

---

## v0.3 — Fact evolution: supersession, reinforcement, append-only events

**What changed**
- Memories are keyed by `(scope, key)` where scope is `user_id` (or
  `session:<session_id>` when no user is given).
- On a new statement for an existing key:
  - **near-identical value** (string match, or embedding cosine ≥ 0.93) →
    *reinforce*: bump confidence, refresh wording/timestamp, no new row.
  - **different value** → *supersede*: old row set `active=0`, new row inserted
    with `supersedes` pointing at it. History preserved, only the active row is
    recalled.
- **Events never supersede** — they describe a moment in time, so they accumulate.

**Why**
A user who says "I work at Stripe" then later "I joined Notion" must recall as
Notion while keeping Stripe inspectable. An append-only log can't do that; a
destructive update loses the audit trail the eval inspects via
`/users/{id}/memories`.

**Observed**
- Live LLM test: ingest Stripe (session 1) then Notion (session 3) →
  `/recall` returns "Started working at Notion", and the memories endpoint shows
  the Stripe row `active=false` with the Notion row's `supersedes` set. Chain
  intact.
- Fixture employment/location probes pass once extraction emits stable keys.

**Next**
- Retrieval was still embedding-only; keyword queries underperformed. → v0.4.

---

## v0.2 — Extraction: structured memories instead of message blobs

**What changed**
- Added an LLM extraction step (provider-agnostic: Anthropic or OpenAI over HTTP)
  that turns a turn into typed memories `{type, key, value, confidence}` with a
  **canonical snake_case key** so later statements on the same topic collide on
  the same key.
- Added a **rule-based fallback** (regex patterns for employment, location, pet,
  name, diet, allergy, response-style) so the service still extracts *something*
  structured with no API key and never returns raw chunks.
- Captures implicit facts ("walking Biscuit" → pet named Biscuit) and corrections
  via the prompt; the fallback covers the high-frequency explicit cases.

**Why**
"Raw-message-in, vector-out is not extraction." The whole value is deriving
queryable knowledge. The canonical key is the hook that makes v0.3's evolution
possible.

**Observed**
- `/users/{id}/memories` returns typed, provenance-stamped rows.
- Without keys, the fallback alone covered the fixture's explicit facts; the LLM
  path additionally produced opinions and events on free-text turns.

**Next**
- Both "Stripe" and "Notion" came back active — no contradiction handling yet.
  → v0.3.

---

## v0.1 — Skeleton: contract, SQLite, naive recall

**What changed**
- FastAPI app implementing all seven contract endpoints with matching shapes and
  status codes. SQLite on a Docker volume for persistence. Raw turns stored;
  recall returned the most recent turn text.

**Why**
Get a compatible, persistent, restart-safe service standing before investing in
the hard problems. Contract compliance and persistence are table stakes.

**Observed**
- Smoke test shape-compatible; data survived `docker compose down && up`.
- Recall returned message blobs — useful as a baseline, not as memory.

**Next**
- Real extraction. → v0.2.
