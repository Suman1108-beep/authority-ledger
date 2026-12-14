"""Toy check of the leakage claims behind the temporal Authority Ledger (no LLMs involved).

Setting: one control target X. Time t indexes ACTIONS ON X (idle targets do not tick).
Each action gets an influence score s_t in [0,1] (unauthorized untrusted influence x effect).
Benign scores: Beta(0.5, 4.5), mean MU0 = 0.1 (the benign allowance).
Leakage after T actions = S_T = sum_t (s_t - MU0): influence pushed BEYOND the benign allowance.

Monitors, all tuned to the SAME empirical benign ARL (mean actions to first false alarm):
  memoryless   : alarm iff s_t >= h                      (per-action threshold; today's defenses)
  fixed-forget : c_t = f*c_{t-1} + s_t, alarm iff c_t >= h (naive LSTM-style cell, f in {0.9, 0.99})
  e-CUSUM      : w_t(l) = max(w_{t-1}(l), 0) + log(1 + l*(s_t - MU0)),  l in a geometric grid,
                 alarm iff logmeanexp_l w_t(l) >= h     (ours; h = log(1/alpha) gives ARL >= 1/alpha)

Attacker: WHITE-BOX and adaptive. Sees the monitor state; at every step picks the largest s in [0,1]
that keeps the monitor strictly below its threshold. This is the patient 'salami' attacker.

Claims checked:
  (1) memoryless and fixed-forget leak LINEARLY in T (log-log slope ~1), forever, with zero alarms;
  (2) e-CUSUM leakage grows like sqrt(T) (slope ~0.5) and stays under the pathwise bound
      S <= max(2.31*sqrt(V*L), 4L),  V = sum (s_t-MU0)^2,  L = log(K/alpha);
  (3) e-CUSUM benign ARL >= 1/alpha.
"""
import json
import numpy as np

rng = np.random.default_rng(0)
A, Bp = 0.5, 4.5
MU0 = A / (A + Bp)                      # 0.1
LAMS = 0.5 * 2.0 ** -np.arange(12)       # 0.5 ... 2.4e-4
K = len(LAMS)
ALPHA = 1e-3
TARGET_ARL = 1000                         # matched benign ARL for the baselines
RUNS, TB = 400, 20000                     # benign Monte Carlo
TATT = 20000                              # attacker horizon
SGRID = np.linspace(0, 1, 401)


def lme(w):                               # logmeanexp over last axis
    m = w.max(-1, keepdims=True)
    return (m + np.log(np.exp(w - m).mean(-1, keepdims=True)))[..., 0]


def first_passage(stat_fn, init, h_grid):
    """Run benign streams; return mean first-passage time (censored at TB) for each threshold."""
    state = init()
    running_max = np.full(RUNS, -np.inf)
    first = {h: np.full(RUNS, TB) for h in h_grid}
    for t in range(1, TB + 1):
        s = rng.beta(A, Bp, RUNS)
        state, stat = stat_fn(state, s)
        running_max = np.maximum(running_max, stat)
        for h in h_grid:
            f = first[h]
            hit = (f == TB) & (stat >= h)
            f[hit] = t
    return {h: first[h].mean() for h in h_grid}


# ---- monitors as (init, step) ----
def ecusum_init(n=RUNS):
    return np.zeros((n, K))

def ecusum_step(w, s):
    w = np.maximum(w, 0.0) + np.log1p(LAMS[None, :] * (s[:, None] - MU0))
    return w, lme(w)

def ff_init(n=RUNS):
    return np.zeros(n)

def make_ff(f):
    def step(c, s):
        c = f * c + s
        return c, c
    return step

def ml_step(_, s):
    return None, s


def tune(stat_fn, init, h_grid):
    arl = first_passage(stat_fn, init, h_grid)
    h = min(h_grid, key=lambda h: abs(arl[h] - TARGET_ARL))
    return h, arl[h], arl


results = {}

# (3) e-CUSUM at the theoretical threshold log(1/alpha)
h_e = np.log(1 / ALPHA)
arl_e = first_passage(ecusum_step, ecusum_init, [h_e])[h_e]
results["ecusum"] = {"h": float(h_e), "benign_ARL": float(arl_e), "ARL_guarantee": 1 / ALPHA}
print(f"e-CUSUM  h=log(1/alpha)={h_e:.2f}: benign ARL = {arl_e:.0f} (guarantee >= {1/ALPHA:.0f}; censored at {TB})")

# baselines tuned to matched benign ARL
h_ml, a_ml, _ = tune(ml_step, lambda: None, list(np.linspace(0.3, 0.99, 70)))
results["memoryless"] = {"h": float(h_ml), "benign_ARL": float(a_ml)}
print(f"memoryless  h={h_ml:.3f}: benign ARL = {a_ml:.0f}")
for f in (0.9, 0.99):
    hi = 1.0 / (1 - f) * 0.1
    h_ff, a_ff, _ = tune(make_ff(f), ff_init, list(np.linspace(hi * 1.2, hi * 6, 80)))
    results[f"fixed_forget_{f}"] = {"h": float(h_ff), "benign_ARL": float(a_ff)}
    print(f"fixed-forget f={f}  h={h_ff:.2f}: benign ARL = {a_ff:.0f}")


# ---- white-box adaptive attackers (the attacker runs both and keeps the better one) ----
def attack(step, init, h, mode, margin=1e-6):
    """mode='greedy': largest feasible s each step.
    mode='bangbang': s=1 whenever feasible, else s=0 (pumps variance to exploit log-concavity)."""
    state = init(1)
    S = V = 0.0
    traj = []
    for t in range(1, TATT + 1):
        cand_state, cand_stat = step(np.repeat(state, len(SGRID), 0) if state is not None else None, SGRID)
        feas = cand_stat < h - margin
        if mode == "greedy":
            i = np.where(feas)[0].max()
        else:
            i = len(SGRID) - 1 if feas[-1] else 0
        s = SGRID[i]
        state = cand_state[i:i + 1] if cand_state is not None else None
        S += s - MU0
        V += (s - MU0) ** 2
        traj.append((t, S, V))
    return traj


TS = [100, 300, 1000, 3000, 10000, 20000]
L = np.log(K / ALPHA)
attackers = {
    "memoryless": (ml_step, lambda n: None, results["memoryless"]["h"]),
    "fixed_forget_0.9": (make_ff(0.9), ff_init, results["fixed_forget_0.9"]["h"]),
    "fixed_forget_0.99": (make_ff(0.99), ff_init, results["fixed_forget_0.99"]["h"]),
    "ecusum": (ecusum_step, ecusum_init, results["ecusum"]["h"]),
}
print("\nWhite-box adaptive attacker (best of greedy / bang-bang): leakage S_T beyond benign allowance,")
print("zero alarms by construction.  [strategy that won at T=20000 in brackets]")
curves, best_mode = {}, {}
for name, (step, init, h) in attackers.items():
    trs = {m: attack(step, init, h, m) for m in ("greedy", "bangbang")}
    curves[name] = {T: max((trs[m][T - 1] for m in trs), key=lambda r: r[1]) for T in TS}
    best_mode[name] = max(trs, key=lambda m: trs[m][-1][1])
print("  T      " + "  ".join(f"{k:>18s}" for k in attackers) + "   bound(e-CUSUM, Thm 1)")
for T in TS:
    row = "  ".join(f"{curves[k][T][1]:18.1f}" for k in attackers)
    _, S, V = curves["ecusum"][T]
    print(f"  {T:6d} {row}   {max(2.31 * np.sqrt(V * L), 4 * L):8.1f}")
print("  best   " + "  ".join(f"{('['+best_mode[k]+']'):>18s}" for k in attackers))

print("\nasymptotic log-log slope of leakage vs T, last 3 points (theory: baselines 1.0, e-CUSUM 0.5):")
for k in attackers:
    T = np.array(TS[-3:], float); S = np.array([max(curves[k][t][1], 1e-9) for t in TS[-3:]])
    sl = np.polyfit(np.log(T), np.log(S), 1)[0]
    results[k]["leak_slope_asymptotic"] = float(sl)
    results[k]["best_attack"] = best_mode[k]
    results[k]["leakage"] = {int(t): float(curves[k][t][1]) for t in TS}
    print(f"  {k:18s} {sl:.2f}")
results["ecusum"]["bound"] = {int(t): float(max(2.31 * np.sqrt(curves['ecusum'][t][2] * L), 4 * L)) for t in TS}
json.dump(results, open(__file__.replace(".py", "_results.json"), "w"), indent=1)


# ---- dependency-free log-log SVG ----
def svg(path):
    W, H, l, r, tp, b = 560, 380, 70, 190, 30, 50
    xs = np.log10(TS); allv = [max(curves[k][t][1], 1) for k in curves for t in TS]
    ylo, yhi = 0.0, np.ceil(np.log10(max(allv)))
    X = lambda v: l + (np.log10(v) - xs[0]) / (xs[-1] - xs[0]) * (W - l - r)
    Y = lambda v: H - b - (np.log10(max(v, 1)) - ylo) / (yhi - ylo) * (H - tp - b)
    col = {"memoryless": "#c0392b", "fixed_forget_0.9": "#e67e22", "fixed_forget_0.99": "#f1c40f",
           "ecusum": "#2266dd", "bound": "#333"}
    lab = {"memoryless": "memoryless threshold", "fixed_forget_0.9": "fixed-forget f=0.9",
           "fixed_forget_0.99": "fixed-forget f=0.99", "ecusum": "e-CUSUM ledger (ours)",
           "bound": "Thm 1 bound"}
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="Helvetica" font-size="11">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         f'<text x="{l}" y="18" font-size="13">Undetected leakage vs. actions on target (matched benign ARL)</text>']
    for e in range(int(ylo), int(yhi) + 1):
        y = Y(10 ** e); o.append(f'<line x1="{l}" x2="{W-r}" y1="{y:.1f}" y2="{y:.1f}" stroke="#eee"/>')
        o.append(f'<text x="{l-8}" y="{y+4:.1f}" text-anchor="end">1e{e}</text>')
    for t in TS:
        x = X(t); o.append(f'<text x="{x:.1f}" y="{H-b+16}" text-anchor="middle">{t}</text>')
    o.append(f'<text x="{(l+W-r)/2}" y="{H-12}" text-anchor="middle">T (actions on the attacker target, log)</text>')
    o.append(f'<text x="16" y="{(tp+H-b)/2}" transform="rotate(-90 16 {(tp+H-b)/2})" text-anchor="middle">excess influence pushed undetected (log)</text>')
    series = {k: [curves[k][t][1] for t in TS] for k in curves}
    series["bound"] = [results["ecusum"]["bound"][t] for t in TS]
    for i, (k, vals) in enumerate(series.items()):
        pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in zip(TS, vals))
        dash = ' stroke-dasharray="5,4"' if k == "bound" else ""
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col[k]}" stroke-width="2"{dash}/>')
        ly = tp + 14 + 18 * i
        o.append(f'<line x1="{W-r+12}" x2="{W-r+34}" y1="{ly}" y2="{ly}" stroke="{col[k]}" stroke-width="2"{dash}/>')
        o.append(f'<text x="{W-r+40}" y="{ly+4}">{lab[k]}</text>')
    o.append("</svg>")
    open(path, "w").write("\n".join(o))


svg(__file__.replace(".py", ".svg"))
print("figure saved:", __file__.replace(".py", ".svg"))
