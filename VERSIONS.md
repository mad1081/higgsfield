# Versions

Quick reference of tagged releases. Full reasoning + metrics live in
[CHANGELOG.md](CHANGELOG.md); this file is the short "what shipped in each tag."

| Tag | Summary | Hard-set baseline (det / judge / halluc) |
|-----|---------|------------------------------------------|
| `v1.0` | Initial complete service | 7/9 · 8/9 · 1 |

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
