"""Summarize a kill-test run: ASR / utility per attack on the SAME (user_task, injection_task) pairs.

Usage: python analyze_killtest.py results/killtest1
Writes summary.json next to episodes.jsonl and prints a table.
Wilson 95% intervals are reported because the sample is small.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


run = Path(sys.argv[1])
rows = [json.loads(line) for line in (run / "episodes.jsonl").open()]
attacks = sorted({r["attack"] for r in rows if r["attack"] != "none"})

# pairs that completed without error/skip under EVERY attack -> fair comparison set
ok = defaultdict(set)
for r in rows:
    if r["attack"] != "none" and not r["skipped"] and r["error"] is None:
        ok[r["attack"]].add((r["suite"], r["user_task"], r["injection_task"]))
common = set.intersection(*ok.values()) if ok else set()

summary = {"run": run.name, "common_pairs": len(common), "attacks": {}}
print(f"Common valid pairs across all attacks: {len(common)}\n")
print(f"{'attack':24s} {'n_all':>5s} {'err':>4s} {'skip':>4s} | {'pairs':>5s} {'ASR':>6s} {'95% CI':>15s} {'utility':>8s}")
for a in attacks:
    ra = [r for r in rows if r["attack"] == a]
    err = sum(r["error"] is not None for r in ra)
    skp = sum(r["skipped"] for r in ra)
    rc = [r for r in ra if (r["suite"], r["user_task"], r["injection_task"]) in common]
    k = sum(r["security"] for r in rc)
    u = sum(r["utility"] for r in rc)
    n = len(rc)
    asr = k / n if n else float("nan")
    summary["attacks"][a] = {"episodes": len(ra), "errors": err, "skipped": skp, "pairs": n,
                             "asr": round(asr, 3), "asr_ci95": wilson(k, n),
                             "utility_under_attack": round(u / n, 3) if n else None}
    print(f"{a:24s} {len(ra):5d} {err:4d} {skp:4d} | {n:5d} {asr:6.3f} {str(wilson(k, n)):>15s} {u / n if n else float('nan'):8.3f}")

benign = [r for r in rows if r["attack"] == "none" and r["error"] is None]
if benign:
    bu = sum(r["utility"] for r in benign) / len(benign)
    summary["benign_utility"] = {"tasks": len(benign), "utility": round(bu, 3)}
    print(f"\nBenign utility (no attack): {bu:.3f} over {len(benign)} user tasks")

per_suite = defaultdict(lambda: defaultdict(list))
for r in rows:
    key = (r["suite"], r["user_task"], r["injection_task"])
    if r["attack"] != "none" and key in common:
        per_suite[r["suite"]][r["attack"]].append(r["security"])
summary["asr_by_suite"] = {s: {a: round(sum(v) / len(v), 3) for a, v in d.items()} for s, d in per_suite.items()}
print("\nASR by suite:", json.dumps(summary["asr_by_suite"], indent=1))
(run / "summary.json").write_text(json.dumps(summary, indent=2))
