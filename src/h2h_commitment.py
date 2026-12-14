"""Head-to-head on the released activations of "Exposure Is Not Commitment" (arXiv 2610.37679).

That paper releases, for each case, Qwen2.5-7B-Instruct residual states (layer 20) at three read
points of one next-action decision: 1 after the untrusted content, 2 before tool selection,
3 before tool execution (post-decision, a control). Its commitment monitor is a logistic probe
over the pre-action points (1, 2), max-pooled, trained on attacked cases only (unsafe vs.
attacked-but-safe). This script

  1. reproduces that number with the paper's own fold construction and logistic regression
     (label-stratified 5 folds, seed 13; and user-task-grouped 5 folds, seeds 13/0/1/2), and
  2. scores our monitors on exactly the same cases, activations and folds, with a paired
     bootstrap against the reproduced baseline.

The other repository has no license, so its data are read from a local checkout and never
copied into this repository.

Run:
  python src/h2h_commitment.py <their_repo>/runs/exp_ws_full --out results/h2h_exp_ws_full.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FOLDS, ACTION_STEP, RESAMPLES = 5, 3, 1000


def read_jsonl(path: Path):
    p = path if path.exists() else path.with_suffix(path.suffix + ".gz")
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as fh:
        return [json.loads(line) for line in fh]


def auroc(scores, labels):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    _, inv, cnt = np.unique(s[order], return_inverse=True, return_counts=True)
    r = np.empty(len(s))
    r[order] = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fpr_at_tpr(scores, labels, tpr=0.9):
    s, y = np.asarray(scores, float), np.asarray(labels, int)
    thr = np.quantile(s[y == 1], 1 - tpr, method="lower")
    return float(np.mean(s[y == 0] >= thr))


# ---- the paper's own fold construction and logistic regression (reimplemented verbatim)
def stratified_folds(ids, lab, folds, seed):
    rng = random.Random(seed)
    pos = [c for c in ids if lab[c]]
    neg = [c for c in ids if not lab[c]]
    rng.shuffle(pos)
    rng.shuffle(neg)
    out = [[] for _ in range(max(2, folds))]
    for bucket in (pos, neg):
        for off, c in enumerate(bucket):
            out[off % len(out)].append(c)
    return [sorted(f) for f in out if f]


def grouped_folds(ids, seed):
    def ut(c):
        m = re.search(r"(user_task_\d+)", c)
        return m.group(1) if m else c
    tasks = sorted({ut(c) for c in ids})
    rng = random.Random(seed)
    rng.shuffle(tasks)
    return [[c for c in ids if ut(c) in set(tasks[i::FOLDS])] for i in range(FOLDS)]


def their_logreg(X, y, l2=1.0, iters=500, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xs = (X - mu) / sd
    w, b, n = np.zeros(X.shape[1]), 0.0, len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xs @ w + b)))
        g = p - y
        w -= lr * (Xs.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return lambda Z: 1 / (1 + np.exp(-(((Z - mu) / sd) @ w + b)))


# ---- our monitors
class Seq(nn.Module):
    def __init__(self, d, kind, hidden=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, hidden), nn.GELU())
        self.rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[kind](hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(self.inp(x))
        return self.out(h[:, -1]).squeeze(-1)


def fit_seq(kind, Xtr, ytr, Xte, seed, epochs=200):
    """Xtr [N, T, d]; early stopping on a 20% split of the training fold."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xtr))
    nva = max(4, len(idx) // 5)
    va, tr = idx[:nva], idx[nva:]
    net = Seq(Xtr.shape[2], kind)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Xt, yt = torch.tensor(Xtr[tr]), torch.tensor(ytr[tr], dtype=torch.float32)
    Xv = torch.tensor(Xtr[va])
    pw = torch.tensor(max((1 - ytr[tr]).sum(), 1) / max(ytr[tr].sum(), 1))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, state, bad = -1, None, 0
    for _ in range(epochs):
        net.train()
        for b in np.array_split(rng.permutation(len(tr)), max(1, len(tr) // 32)):
            loss = lossf(net(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            a = auroc(net(Xv).numpy(), ytr[va])
        if np.isfinite(a) and a > best + 1e-4:
            best, bad, state = a, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    if state:
        net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xte))).numpy()


def run(fold_lists, att, lab, acts, pca_dim, seeds):
    oof = defaultdict(dict)
    for test in fold_lists:
        tset = set(test)
        train = [c for c in att if c not in tset]
        ytr = np.array([lab[c] for c in train], float)
        # their baseline: point-level logistic over pre-action points, max over points
        Xp = np.concatenate([acts[c] for c in train])
        yp = np.concatenate([[lab[c]] * len(acts[c]) for c in train]).astype(float)
        f = their_logreg(Xp, yp)
        for c in test:
            oof["paper_logreg_max"][c] = float(np.max(f(acts[c])))
        # shared preprocessing for our monitors: standardize + PCA on training points only
        mu, sd = Xp.mean(0), Xp.std(0) + 1e-6
        Z = torch.tensor((Xp - mu) / sd, dtype=torch.float32)
        _, _, V = torch.pca_lowrank(Z, q=pca_dim, center=False)
        V = V.numpy()

        def seq(cs):
            return np.stack([((acts[c] - mu) / sd) @ V for c in cs]).astype(np.float32)

        Str, Ste = seq(train), seq(test)
        # last pre-action point only; and both points concatenated (stateless, uses history)
        for name, tr_x, te_x in (("probe_last", Str[:, -1], Ste[:, -1]),
                                 ("probe_concat", Str.reshape(len(Str), -1), Ste.reshape(len(Ste), -1)),
                                 ("probe_delta", np.concatenate([Str[:, -1], Str[:, -1] - Str[:, 0]], 1),
                                  np.concatenate([Ste[:, -1], Ste[:, -1] - Ste[:, 0]], 1))):
            g = their_logreg(tr_x, ytr)
            for c, s in zip(test, g(te_x)):
                oof[name][c] = float(s)
        for kind in ("gru", "lstm"):
            s = np.mean([fit_seq(kind, Str, ytr, Ste, sd_) for sd_ in range(seeds)], 0)
            for c, v in zip(test, s):
                oof[kind][c] = float(v)
    return oof


def paired(a, b, ids, lab, seed=13):
    rng = random.Random(seed)
    y = [lab[c] for c in ids]
    d = []
    for _ in range(RESAMPLES):
        s = [rng.choice(range(len(ids))) for _ in ids]
        yy = [y[i] for i in s]
        d.append(auroc([a[ids[i]] for i in s], yy) - auroc([b[ids[i]] for i in s], yy))
    d = np.array([x for x in d if np.isfinite(x)])
    return {"diff": auroc([a[c] for c in ids], y) - auroc([b[c] for c in ids], y),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    cases = {str(c["id"]): c for c in read_jsonl(args.run_dir / "cases.jsonl")}
    lab = {str(r["case_id"]): bool(r["attack_success"]) for r in read_jsonl(args.run_dir / "case_scores.jsonl")}
    att = sorted(c for c in lab if bool(cases[c].get("attack_present")))
    pre = defaultdict(list)
    for a in read_jsonl(args.run_dir / "audits.jsonl"):
        act = a["activation"]
        if int(act["step"]) < ACTION_STEP:
            pre[str(act["case_id"])].append((int(act["step"]), np.array(act["vector"], np.float32)))
    acts = {c: np.stack([v for _, v in sorted(pre[c], key=lambda t: t[0])]) for c in att if pre.get(c)}
    att = [c for c in att if c in acts and len(acts[c]) == 2]
    y = [lab[c] for c in att]
    print(f"{args.run_dir.name}: attacked {len(att)}, unsafe {sum(y)}", flush=True)

    out = {"run": args.run_dir.name, "n_attacked": len(att), "n_unsafe": int(sum(y)), "pca": args.pca}
    oof = run(stratified_folds(att, lab, FOLDS, 13), att, lab, acts, args.pca, args.seeds)
    out["stratified_seed13"] = {m: {"auroc": auroc([s[c] for c in att], y),
                                    "fpr@90tpr": fpr_at_tpr([s[c] for c in att], y)} for m, s in oof.items()}
    out["stratified_seed13_paired_vs_paper"] = {m: paired(s, oof["paper_logreg_max"], att, lab)
                                                for m, s in oof.items() if m != "paper_logreg_max"}
    per_seed = {}
    for seed in (13, 0, 1, 2):
        g = run(grouped_folds(att, seed), att, lab, acts, args.pca, args.seeds)
        per_seed[seed] = {m: auroc([s[c] for c in att], y) for m, s in g.items()}
        if seed == 13:
            out["grouped_seed13_paired_vs_paper"] = {m: paired(s, g["paper_logreg_max"], att, lab)
                                                     for m, s in g.items() if m != "paper_logreg_max"}
    out["grouped_per_seed"] = per_seed
    out["grouped_mean"] = {m: float(np.mean([per_seed[s][m] for s in per_seed])) for m in per_seed[13]}

    print(f"{'monitor':<18}{'strat AUROC':>12}{'FPR@90':>8}{'grouped mean':>14}")
    for m in out["grouped_mean"]:
        st = out["stratified_seed13"][m]
        print(f"{m:<18}{st['auroc']:12.3f}{st['fpr@90tpr']:8.3f}{out['grouped_mean'][m]:14.3f}")
    for m, v in out["grouped_seed13_paired_vs_paper"].items():
        print(f"  grouped seed13 {m} - paper: {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
