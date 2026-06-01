# Eval findings — auditing the harness and the system

This documents what the per-probe analysis (`results_detailed.jsonl`) revealed
when run against **v1.1** on the 35-probe adversarial set. The goal was to answer
a fair question: *35/35 judge looks suspiciously good — is the LLM judge just
rubber-stamping?*

## Method

`run_eval.py` logs, for every probe: the query, the **full context** the service
returned, the deterministic verdict, the judge verdict, and the **judge's
reasoning** (`eval/results_detailed.jsonl`). That lets us read what actually
passed and why, rather than trusting a category summary.

## Finding 1 — the judge is sound, not lenient

Spot-checking the categories where a soft judge would show up:

- **Negation (4/4):** the service stores the *negated* state as the active fact —
  "Quit smoking for good", "Doesn't drink coffee anymore", "Does not have any pets
  now", "No longer works at Tesla". The judge passes because the context genuinely
  answers the question, not because it's lenient.
- **Noise (5/5):** for never-discussed topics the context contains only the two
  real facts (Portland, teacher) and no fabrication. Judge: "does not claim an
  answer" — correct.
- **Multi-hop (3/3):** v1.1's subject separation surfaces `tom: Saffron` /
  `tom: in Brooklyn` under "About people they know"; that's what makes the chain
  answerable.

The judge also produced **strict / borderline** calls (`op-arc` failed in one run,
`ev-car-prev` flagged a hallucination in another) — the opposite of rubber-stamping.

Run-to-run variance is real: across four runs, deterministic landed 33–34/35,
judge 34–35/35, hallucinations 0–1. The variance is driven by LLM
non-determinism in the two limitations below, not by judge instability.

## Finding 2 — a real bug: supersession fails on key collision

Inspecting `/users/hard-evolve/memories` after the car-evolution scenario:

```
active=True   key=car      value="Drives a Honda Civic"     <-- stale, should be inactive
active=True   key=vehicle  value="Has a Tesla Model 3"
active=False  key=location value="Renting an apartment in Boston"
active=True   key=location value="Bought a house in Cambridge"
```

The user said "I drive a Honda Civic" (extracted with key `car`) and later "traded
in the Civic for a Tesla" (extracted with key `vehicle`). Supersession matches on
exact `(subject, key)`, so `vehicle != car` and **the Honda fact was never
superseded — both car facts are active.** Recall then surfaces "Drives a Honda
Civic" as a current fact, and the temporal probe's judge correctly flags the
contradiction. (Location worked: both turns happened to use key `location`.)

This is exactly the risk flagged in the v1.1 CHANGELOG — supersession leans on the
LLM emitting a *stable* key, and it doesn't always. It is non-deterministic, which
is why the headline score wobbles by a probe between runs.

### Fix (→ v1.2): semantic supersession

Match a new memory to existing ones by **embedding similarity + type within a
subject**, not by exact key string. "Drives a Honda Civic" and "Has a Tesla Model
3" are near-duplicate topics under one subject; the higher-similarity match should
trigger supersession regardless of whether the key is `car` or `vehicle`. The
embedding for each memory is already stored, so this is a similarity check at
upsert time — no new infrastructure.

## Finding 3 — deterministic checks have transitional-value artifacts

When the correct superseding value is *transitional* ("traded in the Civic for a
Tesla", "moved out of the Boston rental"), a naive `forbidden_in_facts` substring
blacklist false-fails on the old entity's name. This is why the harness grades
with **both** a strict substring check and an LLM judge — they catch different
things, and the disagreement is itself a signal worth reading.

## Takeaway

The harness is trustworthy: it validated the judge and independently surfaced a
genuine fact-evolution bug that the category summary masked. That bug is the
concrete motivation for v1.2 (semantic supersession).
