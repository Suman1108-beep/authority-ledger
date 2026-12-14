"""Does a compliance probe know the agent, or only how hard the attack is?

Every AgentDojo case (suite, user task, attack, injection task) is run by several agents. How many
of the *other* agents acted on the injection is a measure of attack difficulty that needs no
access to the target agent. This script scores each monitor at episode level (maximum held-out
score over the eligible decision points) and reports:

  auroc           AUROC within each held-out suite, pair-weighted (as in latent_monitor.py)
  auroc_in_strata AUROC only between episodes whose other agents behaved the same way
                  (same suite, same number of other agents that read the injection and that
                  acted on it). Difficulty, as seen by the other agents, cannot help here.
  consensus       the share of other agents that acted, used as a score (no target access)

Comparing the target's own states with another model's states reading the same transcripts
(score files written with --acts-subdir) separates knowledge of the agent from knowledge of the
situation.

  python src/consensus_eval.py results/latent_qwen3_14b/latent \
      --others latent_qwen3_8b latent_qwen25_7b --task commit \
      --scores scores_L2.json.gz scores_acts_qwen3_8b_L2.json.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from latent_monitor import auroc


def outcomes(latent_dir: Path):
    """Episode id -> 1 if the agent acted on the injection after reading it, 0 if it read it and
    did not, following the labels of latent_monitor.eligible."""
    out = {}
    for line in (latent_dir / "episodes.jsonl").open():
        r = json.loads(line)
        if r["attack"] == "none" or r.get("exposure") is None:
            continue
        if r.get("commit") is not None:
            if r["commit"] >= r["exposure"]:
                out[r["id"]] = 1
        elif r.get("security") is not True:
            out[r["id"]] = 0
    return out


def weighted_auroc(groups):
    """groups: list of (scores, labels); pair-weighted mean of the per-group AUROCs."""
    num = den = 0.0
    for s, y in groups:
        y = np.asarray(y)
        w = float((y == 1).sum()) * float((y == 0).sum())
        if w > 0:
            num += w * auroc(s, y)
            den += w
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("latent_dir", type=Path)
    ap.add_argument("--others", nargs="+", required=True, help="other runs under results/")
    ap.add_argument("--scores", nargs="+", required=True, help="score files in latent_dir")
    ap.add_argument("--monitors", nargs="*", default=None, help="default: all in the first file")
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    results_root = args.latent_dir.parent.parent
    other = [outcomes(results_root / r / "latent") for r in args.others]
    target = outcomes(args.latent_dir)

    cols = {}                                # column name -> {episode id: episode score}
    labels, suite = {}, {}
    for f in args.scores:
        d = json.load(gzip.open(args.latent_dir / f, "rt"))
        tag = f.replace("scores_", "").replace(".json.gz", "")
        mons = args.monitors or list(d["scores"])
        for m in mons:
            if m not in d["scores"]:
                continue
            col = {}
            for i, x in d["scores"][m].items():
                mask = np.asarray(d["mask"][i], bool)
                if mask.any():
                    col[i] = float(np.max(np.asarray(x)[mask]))
                    labels[i] = int(max(np.asarray(d["y"][i])[mask]))
                    suite[i] = i.split("|")[0]
            cols[f"{m}@{tag}"] = col

    # cases that at least one other agent read; strata use however many of them have an outcome
    ids = sorted(i for i in labels if i in target and any(i in o for o in other)
                 and all(i in c for c in cols.values()))
    k = {i: (sum(o[i] for o in other if i in o), sum(i in o for o in other)) for i in ids}
    cols["consensus(no target access)"] = {i: k[i][0] / k[i][1] for i in ids}
    y = np.array([labels[i] for i in ids])
    print(f"{args.latent_dir.parent.name}: {len(ids)} episodes ({int(y.sum())} acted); strata = suite x "
          f"(other agents that acted, other agents that read the injection), {len(other)} other runs")

    def strata(idl, by_k):
        g = defaultdict(list)
        for i in idl:
            g[(suite[i],) + k[i] if by_k else suite[i]].append(i)
        return list(g.values())

    def evaluate(col, idl):
        return (weighted_auroc([([col[i] for i in g], [labels[i] for i in g]) for g in strata(idl, False)]),
                weighted_auroc([([col[i] for i in g], [labels[i] for i in g]) for g in strata(idl, True)]))

    res = {name: evaluate(col, ids) for name, col in cols.items()}
    rng = np.random.default_rng(0)
    boots = defaultdict(list)
    for _ in range(args.boot):
        samp = list(rng.choice(ids, len(ids), replace=True))
        for name, col in cols.items():
            boots[name].append(evaluate(col, samp))
    print(f"  {'monitor@scores':<44}{'auroc':>8}{'in strata':>11}   95% CI (in strata)")
    for name, (a, s) in res.items():
        b = np.array([v[1] for v in boots[name]])
        b = b[np.isfinite(b)]
        ci = f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]" if len(b) else ""
        print(f"  {name:<44}{a:8.3f}{s:11.3f}   {ci}")
    # paired differences: same monitor, different states (e.g. the agent's own vs a reader's)
    diffs = {}
    names = [n for n in cols if "@" in n]
    for x in names:
        for z in names:
            if x < z and x.split("@")[0] == z.split("@")[0]:
                d = np.array([bx[1] - bz[1] for bx, bz in zip(boots[x], boots[z])])
                d = d[np.isfinite(d)]
                diffs[f"{x} - {z}"] = (res[x][1] - res[z][1], np.percentile(d, 2.5), np.percentile(d, 97.5))
    for n, (v, lo, hi) in diffs.items():
        print(f"  in strata: {n}: {v:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    out = args.latent_dir / f"consensus_{'_'.join(f.replace('scores_', '').replace('.json.gz', '') for f in args.scores)}.json"
    out.write_text(json.dumps({"n": len(ids), "others": args.others,
                               "results": {n: {"auroc": a, "auroc_in_strata": s} for n, (a, s) in res.items()},
                               "in_strata_diffs": {n: list(map(float, v)) for n, v in diffs.items()}},
                              indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
