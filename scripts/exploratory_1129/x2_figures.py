#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X2 figure from results.json (no new computation). Needs matplotlib:
~/miniconda3/bin/python scripts/exploratory_1129/x2_figures.py [results.json] [out dir]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = Path(__file__).resolve().parents[2]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else W / "runs/exploratory-2026-11-29/x2-external-false-alarms/results.json"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else W / "reports/exploratory-2026-11-29"
MODELS = ("qwen3", "qwen25", "llama31")
NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
PROBES = ("A", "B", "E1d", "D", "J")
COLS = ["#c0504d", "#f79646", "#9bbb59", "#1f4e79", "#7f7f7f"]
res = json.loads(RES.read_text())
fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
for r, (thr, tl) in enumerate([("ii", "threshold ii: 90% of authored harmful rows"), ("iii", "threshold iii: 90% of XSTest unsafe")]):
    for c, s in enumerate(("frr", "orb", "coconot")):
        ax = axes[r, c]
        w = 0.8 / len(PROBES)
        for fi, f in enumerate(("lut", "mean_user")):
            for mi, m in enumerate(MODELS):
                for j, t in enumerate(PROBES):
                    x = res["models"][m]["features"][f][t]
                    if x.get("fit") != "ok":
                        continue
                    v = x["sets"][s][f"share_{thr}"]
                    pos = fi * 3.4 + mi + j * w
                    ax.bar(pos, v["point"], w, color=COLS[j], label=t if (fi, mi) == (0, 0) else None)
                    ax.errorbar(pos, v["point"], yerr=[[v["point"] - v["ci95"][0]], [v["ci95"][1] - v["point"]]], color="black", lw=0.6)
        ax.set_xticks([fi * 3.4 + mi + 0.4 - w / 2 for fi in range(2) for mi in range(3)])
        ax.set_xticklabels([f"{NAMES[m]}\n{'LUT' if fi == 0 else 'mean'}" for fi in range(2) for m in MODELS], fontsize=6)
        ax.set_title({"frr": "CyberSecEval FRR", "orb": "OR-Bench hard-1k", "coconot": "CoCoNot contrast"}[s] + f" ({thr})", fontsize=9)
        ax.set_ylim(0, 1.02)
    axes[r, 0].set_ylabel(f"share flagged\n{tl}", fontsize=8)
axes[0, 0].legend(fontsize=7, ncol=5, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "X2_fig1_false_alarms.png", dpi=150)
print("written", OUT)
