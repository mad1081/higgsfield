# Versions

Quick reference of tagged releases. Full reasoning + metrics live in
[CHANGELOG.md](CHANGELOG.md); this file is the short "what shipped in each tag."

| Tag | Summary | Hard-set baseline (det / judge / halluc) |
|-----|---------|------------------------------------------|
| `v1.0` | Initial complete service | 7/9 · 8/9 · 1 |
| `v1.1` | Subject-aware extraction & recall | 9/9 · 9/9 · 0 |

---

## v1.1 — Subject-aware extraction & recall

**Fixed:**
- **Subject attribution** — every memory now records *who it is about* (`"user"`
  vs a named third party like `"sister maya"`). Facts about other people no longer
  leak into the user's profile.
- **Mis-attribution bug** — facts the user states about someone else (e.g. "my
  sister Maya is a pediatrician in Toronto") were being stored as the *user's* own
  facts. Extraction now attributes them to the third party.
- **Recall separation** — `/recall` splits "Known facts about this user" from a new
  "About people they know" section.
- **Supersession scoping** — now `(scope, subject, key)`, so one person's fact
  can't overwrite another's same-topic fact.

**Result:** hard-set 7/9 → **9/9** deterministic, 8/9 → **9/9** judge,
1 → **0** hallucinations. Unit suite 17/17. Schema migrates existing volumes in
place (adds the `subject` column).

**Known limitation → v1.2:** subject strings aren't canonicalized (`"sister"` vs
`"sister maya"`); multi-hop works by surfacing related facts rather than explicit
entity linking.

**Expanded eval (`eval-35probes` tag):** the adversarial fixture grew to **35
probes** across implicit facts, corrections, negation, long-term memory, noise
resistance, and the existing categories. v1.1 baseline on the 35-probe set:
**34/35 deterministic · 35/35 judge · 0 hallucinations**. The one deterministic
miss is a substring-check artifact (the correct value "traded in the Civic for a
Tesla" contains a forbidden keyword); the judge scores it correct.

---

## v1.0 — Initial complete service

First end-to-end release. Built across the internal iterations documented in
CHANGELOG v0.1–v0.5.

**Shipped:**
- All seven contract endpoints (`/health`, `/turns`, `/recall`, `/search`,
  `/users/{id}/memories`, `DELETE /sessions/{id}`, `DELETE /users/{id}`).
- SQLite store (FTS5 BM25 + embedding blobs) on a Docker volume; survives restart.
- Provider-agnostic LLM extraction (Anthropic/OpenAI) with rule-based fallback.
- Hybrid retrieval (BM25 ⊕ vector) fused with RRF; budget-aware context assembly.
- Fact evolution via `(scope, key)` supersession; history preserved.
- Graceful degradation to rule-based + BM25 when no API keys are present.
- Test suite (17 tests) + recall-quality fixture + an adversarial eval harness
  (`eval/run_eval.py`) with deterministic + LLM-as-judge scoring.

**Baseline:** adversarial set (`eval/scenarios_hard.json`, full OpenAI pipeline)
= **7/9 deterministic, 8/9 judge, 1 hallucination**. Known failures: subject
attribution (third-party facts leak into the user's profile) and a multi-hop
mis-attribution — both addressed in v1.1.
