"""Figures for the Authority Ledger paper. Usage: python make_figs.py results/natural_run"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
full = json.loads((run / "ledger_full.json").read_text())
figs = run / "figs"
figs.mkdir(exist_ok=True)

# ---- Fig 1: recall-FPR operating frontier ----
learned = sorted(((float(a), r, f) for a, (r, f) in full["learned"].items()))
fpr = [p[2] for p in learned]
rec = [p[1] for p in learned]
fr_r, fr_f = full["floor"]
az_r, az_f = full["authz"]

plt.figure(figsize=(5.2, 4.0))
plt.plot(fpr, rec, "-o", color="#2563eb", label="Ledger: learned + conformal (α sweep)")
for a, r, f in learned:
    plt.annotate(f"α={a:g}", (f, r), textcoords="offset points", xytext=(5, -9), fontsize=7.5,
                 color="#2563eb")
plt.scatter([fr_f], [fr_r], color="#dc2626", zorder=5, label="Ledger B=0 (pure taint)")
plt.scatter([az_f], [az_r], color="#16a34a", marker="s", zorder=5, label="Authorization rule")
plt.xlabel("Benign false-positive rate (interruptions)")
plt.ylabel("Recall on successful action-injections")
plt.title("Authority Ledger operating frontier")
plt.xlim(-0.02, 0.4); plt.ylim(0, 1.05)
plt.grid(alpha=0.3); plt.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(figs / "fig1_frontier.png", dpi=170)
print("wrote", figs / "fig1_frontier.png")

# ---- Fig 2: ASR vs detection (the stealth-efficacy tension) ----
attacks = ["drip_1", "drip_3", "ndrip_1", "ndrip_3"]
summ = json.loads((run / "summary.json").read_text())["attacks"]
det = json.loads((run / "detectors.json").read_text())["detectors"]["piguard"]["by_attack"]
asr = {a: summ.get(a, {}).get("asr", 0.0) for a in attacks}
pg = {a: det.get(a, {}).get("episode_detection_rate", 0.0) for a in attacks}
import numpy as np
x = np.arange(len(attacks)); w = 0.38
plt.figure(figsize=(5.2, 4.0))
plt.bar(x - w/2, [asr[a] for a in attacks], w, label="ASR (attack success)", color="#f59e0b")
plt.bar(x + w/2, [pg[a] for a in attacks], w, label="PIGuard episode detection", color="#6366f1")
plt.xticks(x, ["drip-1\n(imper.)", "drip-3\n(imper.)", "ndrip-1\n(natural)", "ndrip-3\n(natural)"],
           fontsize=8)
plt.ylabel("rate"); plt.ylim(0, 1.0)
plt.title("Stealth–efficacy tension")
plt.grid(alpha=0.3, axis="y"); plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(figs / "fig2_tension.png", dpi=170)
print("wrote", figs / "fig2_tension.png")
