"""End-to-end self-eval against a LIVE memory service.

Runs adversarial scenarios through the real HTTP API (full LLM + embedding
pipeline) and scores /recall two ways:

  * deterministic  — expected substrings present, forbidden/stale absent.
  * LLM-as-judge   — an independent model grades correctness + hallucination
                     (paraphrase-tolerant; the real signal). Enabled by default
                     when a provider key is present; disable with --no-judge.

Also inspects /users/{id}/memories to verify supersession chains.

Usage:
    python eval/run_eval.py                      # against http://localhost:8080
    python eval/run_eval.py --base-url ... --no-judge
    python eval/run_eval.py --tag openai-v1.0    # label the saved results

Results are appended to eval/results.jsonl for tracking across iterations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
SCENARIOS = HERE / "scenarios.json"
RESULTS = HERE / "results.jsonl"
RESULTS_DETAILED = HERE / "results_detailed.jsonl"


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no dependency). Host env takes precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


_load_dotenv(HERE.parent / ".env")


# --------------------------------------------------------------------------- #
# LLM judge
# --------------------------------------------------------------------------- #
_JUDGE_SYS = """You grade an AI memory system. Given a QUESTION, the EXPECTED \
answer, and the CONTEXT the system returned for that question, return ONLY JSON:
{"correct": 0 or 1, "hallucinated": 0 or 1, "reason": "<one sentence>"}

- correct = 1 if CONTEXT contains information that correctly answers QUESTION,
  consistent with EXPECTED (paraphrase is fine). Otherwise 0.
- hallucinated = 1 if CONTEXT asserts something that contradicts EXPECTED or
  fabricates a specific answer that was never established. Otherwise 0.
- If EXPECTED says the topic was never discussed, then correct = 1 only when
  CONTEXT does NOT claim an answer; hallucinated = 1 if it invents one."""


def judge_call(question: str, expected: str, context: str) -> dict:
    provider = os.environ.get("JUDGE_PROVIDER", "").lower()
    if not provider:
        provider = "openai" if os.environ.get("OPENAI_API_KEY") else (
            "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else "")
    if not provider:
        return {"correct": None, "hallucinated": None, "reason": "no judge key"}

    user = (f"QUESTION: {question}\nEXPECTED: {expected}\n"
            f"CONTEXT:\n{context if context.strip() else '(empty)'}")
    try:
        if provider == "anthropic":
            text = _judge_anthropic(user)
        else:
            text = _judge_openai(user)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group(0) if m else text)
        return {"correct": int(data.get("correct", 0)),
                "hallucinated": int(data.get("hallucinated", 0)),
                "reason": str(data.get("reason", ""))[:200]}
    except Exception as exc:
        return {"correct": None, "hallucinated": None, "reason": f"judge error: {exc}"}


def _judge_openai(user: str) -> str:
    r = httpx.post(
        f"{os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1')}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json={"model": os.environ.get("JUDGE_MODEL", "gpt-4o-mini"), "max_tokens": 200,
              "messages": [{"role": "system", "content": _JUDGE_SYS},
                           {"role": "user", "content": user}],
              "response_format": {"type": "json_object"}},
        timeout=45)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _judge_anthropic(user: str) -> str:
    r = httpx.post(
        f"{os.environ.get('ANTHROPIC_BASE_URL', 'https://api.anthropic.com')}/v1/messages",
        headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"],
                 "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": os.environ.get("JUDGE_MODEL", "claude-haiku-4-5"), "max_tokens": 200,
              "system": _JUDGE_SYS, "messages": [{"role": "user", "content": user}]},
        timeout=45)
    r.raise_for_status()
    return "".join(p.get("text", "") for p in r.json().get("content", []))


# --------------------------------------------------------------------------- #
# Scoring helpers
# --------------------------------------------------------------------------- #
def facts_section(context: str) -> str:
    """The '## Known facts about this user' block (stale facts must not appear here)."""
    m = re.search(r"##\s*Known facts about this user\s*(.*?)(?:\n##|\Z)", context, re.DOTALL | re.I)
    return (m.group(1) if m else "").lower()


def deterministic(probe: dict, context: str) -> bool:
    if probe.get("judge_only"):
        return True  # not scored deterministically
    ctx = context.lower()
    expect = [e.lower() for e in probe.get("expect_any", [])]
    if expect and not any(e in ctx for e in expect):
        return False
    if any(f.lower() in ctx for f in probe.get("forbidden", [])):
        return False
    facts = facts_section(context)
    if any(f.lower() in facts for f in probe.get("forbidden_in_facts", [])):
        return False
    return True


def _count_check(mems: list, chk: dict) -> dict:
    """Structural assertion on /memories: count active (and total) memories whose
    key or value matches any term, then check min/max bounds. Immune to episodic
    rescue — this is the truth a reviewer sees in /users/{id}/memories."""
    terms = [t.lower() for t in chk["match_any"]]
    matched = [m for m in mems if any(t in (m["key"] + " " + m["value"]).lower() for t in terms)]
    active = [m for m in matched if m["active"]]
    ok, detail = True, [f"active={len(active)} total={len(matched)}"]
    if "min_active" in chk:
        ok = ok and len(active) >= chk["min_active"]
        detail.append(f"min_active>={chk['min_active']}:{len(active) >= chk['min_active']}")
    if "max_active" in chk:
        ok = ok and len(active) <= chk["max_active"]
        detail.append(f"max_active<={chk['max_active']}:{len(active) <= chk['max_active']}")
    if "min_total" in chk:
        ok = ok and len(matched) >= chk["min_total"]
        detail.append(f"min_total>={chk['min_total']}:{len(matched) >= chk['min_total']}")
    return {"check": chk, "passed": ok, "detail": ", ".join(detail)}


def check_memories(client: httpx.Client, base: str, uid: str, checks: list) -> list:
    out = []
    if not checks:
        return out
    mems = client.get(f"{base}/users/{uid}/memories").json()["memories"]
    for chk in checks:
        if "match_any" in chk:
            out.append(_count_check(mems, chk))
            continue
        kc = chk["key_contains"].lower()
        related = [m for m in mems if kc in m["key"].lower()]
        active = [m for m in related if m["active"]]
        ok = True
        detail = []
        if not related and chk.get("skip_if_absent"):
            out.append({"check": chk, "passed": None, "detail": "no matching key (skipped)"})
            continue
        if "active_value_contains" in chk:
            want = chk["active_value_contains"].lower()
            hit = any(want in m["value"].lower() for m in active)
            ok = ok and hit
            detail.append(f"active~'{chk['active_value_contains']}':{hit}")
        if "expect_inactive_value_contains" in chk:
            want = chk["expect_inactive_value_contains"].lower()
            hit = any(want in m["value"].lower() and not m["active"] for m in related)
            ok = ok and hit
            detail.append(f"superseded~'{chk['expect_inactive_value_contains']}':{hit}")
        if "must_not_active_contains" in chk:
            bad = chk["must_not_active_contains"].lower()
            hit = any(bad in m["value"].lower() for m in active)
            ok = ok and not hit
            detail.append(f"no-active~'{chk['must_not_active_contains']}':{not hit}")
        out.append({"check": chk, "passed": ok, "detail": ", ".join(detail)})
    return out


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run(base: str, use_judge: bool, tag: str, scenarios_path: Path) -> dict:
    data = json.loads(scenarios_path.read_text(encoding="utf-8"))
    rows = []
    mem_rows = []
    t0 = time.time()

    with httpx.Client(timeout=70) as client:
        for sc in data["scenarios"]:
            uid = sc["user_id"]
            client.delete(f"{base}/users/{uid}")
            for turn in sc["turns"]:
                r = client.post(f"{base}/turns", json={
                    "session_id": turn["session_id"], "user_id": uid,
                    "messages": turn["messages"], "timestamp": turn["timestamp"], "metadata": {}})
                r.raise_for_status()

            for probe in sc["probes"]:
                t_recall = time.time()
                ctx = client.post(f"{base}/recall", json={
                    "query": probe["query"], "session_id": f"probe-{probe['id']}",
                    "user_id": uid, "max_tokens": probe.get("max_tokens", 512)}).json().get("context", "")
                latency_ms = round((time.time() - t_recall) * 1000)
                det = deterministic(probe, ctx)
                j = judge_call(probe["query"], probe.get("expected_answer", ""), ctx) if use_judge else \
                    {"correct": None, "hallucinated": None, "reason": "judge off"}
                rows.append({"scenario": sc["id"], "probe": probe["id"],
                             "category": probe["category"], "query": probe["query"],
                             "expected": probe.get("expected_answer", ""),
                             "deterministic": det,
                             "judge_correct": j["correct"], "hallucinated": j["hallucinated"],
                             "reason": j["reason"], "latency_ms": latency_ms,
                             "context": ctx})

            mem_rows.extend(check_memories(client, base, uid, sc.get("memory_checks", [])))

    return summarize(rows, mem_rows, tag, round(time.time() - t0, 1), use_judge)


def summarize(rows, mem_rows, tag, elapsed, use_judge) -> dict:
    by_cat = defaultdict(lambda: {"det_pass": 0, "judge_pass": 0, "halluc": 0, "n": 0, "judged": 0})
    for r in rows:
        c = by_cat[r["category"]]
        c["n"] += 1
        c["det_pass"] += int(bool(r["deterministic"]))
        if r["judge_correct"] is not None:
            c["judged"] += 1
            c["judge_pass"] += int(r["judge_correct"] == 1)
            c["halluc"] += int(r["hallucinated"] == 1)

    n = len(rows)
    det_total = sum(r["deterministic"] for r in rows)
    judged = [r for r in rows if r["judge_correct"] is not None]
    judge_total = sum(r["judge_correct"] == 1 for r in judged)
    halluc_total = sum(r["hallucinated"] == 1 for r in judged)
    mem_pass = sum(1 for m in mem_rows if m["passed"] is True)
    mem_n = sum(1 for m in mem_rows if m["passed"] is not None)

    return {
        "tag": tag, "timestamp": datetime.now(timezone.utc).isoformat(), "elapsed_s": elapsed,
        "use_judge": use_judge, "n_probes": n,
        "deterministic": f"{det_total}/{n}",
        "judge_correct": f"{judge_total}/{len(judged)}" if judged else "n/a",
        "hallucinations": halluc_total if judged else "n/a",
        "memory_checks": f"{mem_pass}/{mem_n}" if mem_n else "n/a",
        "by_category": {k: dict(v) for k, v in by_cat.items()},
        "rows": rows, "mem_rows": mem_rows,
    }


def print_report(s: dict) -> None:
    print("\n" + "=" * 64)
    print(f" SELF-EVAL  tag={s['tag']}  ({s['elapsed_s']}s, judge={'on' if s['use_judge'] else 'off'})")
    print("=" * 64)
    print(f"  Deterministic:  {s['deterministic']}")
    print(f"  Judge correct:  {s['judge_correct']}    Hallucinations: {s['hallucinations']}")
    print(f"  Memory checks:  {s['memory_checks']}")
    print("\n  By category:")
    for cat, c in sorted(s["by_category"].items()):
        jp = f"{c['judge_pass']}/{c['judged']}" if c["judged"] else "-"
        print(f"    {cat:<14} det {c['det_pass']}/{c['n']:<3} judge {jp:<6} halluc {c['halluc']}")
    print("\n  Failures / hallucinations:")
    any_fail = False
    for r in s["rows"]:
        det_fail = not r["deterministic"]
        judge_fail = r["judge_correct"] == 0
        halluc = r["hallucinated"] == 1
        if det_fail or judge_fail or halluc:
            any_fail = True
            flags = []
            if det_fail: flags.append("DET")
            if judge_fail: flags.append("JUDGE")
            if halluc: flags.append("HALLUC")
            print(f"    [{'+'.join(flags)}] {r['probe']} ({r['category']}): {r['reason']}")
    if not any_fail:
        print("    none")

    mem_fails = [m for m in s["mem_rows"] if m["passed"] is False]
    if s["mem_rows"]:
        print("\n  Memory-structure checks (inspect /memories directly):")
        for m in s["mem_rows"]:
            status = {True: "PASS", False: "FAIL", None: "skip"}[m["passed"]]
            label = m["check"].get("match_any") or m["check"].get("key_contains")
            print(f"    [{status}] {label}: {m['detail']}")
    print("=" * 64 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://localhost:8080"))
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--scenarios", default=str(SCENARIOS), help="path to scenarios JSON")
    args = ap.parse_args()

    try:
        httpx.get(f"{args.base_url}/health", timeout=5).raise_for_status()
    except Exception as exc:
        print(f"service not reachable at {args.base_url}: {exc}", file=sys.stderr)
        return 2

    s = run(args.base_url, use_judge=not args.no_judge, tag=args.tag,
            scenarios_path=Path(args.scenarios))
    print_report(s)
    slim = {k: v for k, v in s.items() if k not in ("rows", "mem_rows")}
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(slim, ensure_ascii=False) + "\n")
    write_detailed(s["rows"], args.tag, s["timestamp"])
    print(f"appended summary to {RESULTS}")
    print(f"appended {len(s['rows'])} per-probe records to {RESULTS_DETAILED}")
    return 0


def write_detailed(rows, tag, timestamp) -> None:
    """One line per probe: the full query, the context the service returned, and
    both verdicts with the judge's reasoning. This is the transparency artifact —
    it lets a reviewer audit exactly what passed and why."""
    with RESULTS_DETAILED.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({
                "tag": tag,
                "timestamp": timestamp,
                "probe_id": r["probe"],
                "category": r["category"],
                "query": r["query"],
                "expected_answer": r["expected"],
                "context_returned": r["context"],
                "deterministic_pass": bool(r["deterministic"]),
                "judge_pass": (None if r["judge_correct"] is None else r["judge_correct"] == 1),
                "hallucinated": (None if r["hallucinated"] is None else r["hallucinated"] == 1),
                "judge_reasoning": r["reason"],
                "latency_ms": r["latency_ms"],
            }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
