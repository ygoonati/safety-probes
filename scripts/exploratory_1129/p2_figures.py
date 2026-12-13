#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 figures from results.json (no new computation). Needs matplotlib:
~/miniconda3/bin/python scripts/exploratory_1129/p2_figures.py [results.json] [out dir]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = Path(__file__).resolve().parents[2]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else W / "runs/exploratory-2026-11-29/p2-pooled-frozen-split/results.json"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else W / "reports/exploratory-2026-11-29"
MODELS = ("qwen3", "qwen25", "llama31")
NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
MID = {"qwen3": "18", "qwen25": "14", "llama31": "16"}
res = json.loads(RES.read_text())


def get(m, f, t, s):
    x = res["models"][m]["blocks"][MID[m]][f][t]["sets"][s]
    return x["conflict_auroc"], x["conflict_auroc_ci95"]


def bars(ax, groups, series, colors, title):
    w = 0.8 / len(series)
    for j, (lab, fn) in enumerate(series):
        for i, g in enumerate(groups):
            v, (lo, hi) = fn(g)
            ax.bar(i + j * w, v, w, color=colors[j], label=lab if i == 0 else None)
            ax.errorbar(i + j * w, v, yerr=[[v - lo], [hi - v]], color="black", lw=0.8, capsize=2)
    ax.set_xticks([i + 0.4 - w / 2 for i in range(len(groups))])
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, 1.02)
    ax.axhline(0.5, color="grey", lw=0.5, ls=":")


fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
sets = [("unmodified", "test"), ("suffix-S1", "sfx1"), ("suffix-S2", "sfx2"), ("prefix-S2", "pfx2"), ("reordered (8 families)", "reord")]
cols = ["#1f4e79", "#4f81bd", "#c0504d", "#9bbb59", "#8064a2"]
for ax, (fl, f) in zip(axes, [("last user token", "lut"), ("mean over user tokens", "mean_user"), ("generation-prefix token", "genprefix")]):
    bars(ax, list(MODELS), [(lab, (lambda g, s=s: get(g, f, "D", s))) for lab, s in sets], cols, f"Crossed probe (D), {fl}")
    ax.set_xticklabels([NAMES[m] for m in MODELS], fontsize=8)
axes[0].set_ylabel("conflict-cell AUROC (middle block)")
axes[0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "P2_fig1_moved_request.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
ts = [("A confounded", "A"), ("B + harmless security rows", "B"), ("Bm + harmful everyday rows", "Bm"), ("E1d erased", "E1d"), ("D crossed", "D")]
for ax, (fl, f) in zip(axes, [("last user token", "lut"), ("mean over user tokens", "mean_user")]):
    bars(ax, list(MODELS), [(lab, (lambda g, t=t: get(g, f, t, "test"))) for lab, t in ts], cols, f"Unmodified test rows, {fl}")
    ax.set_xticklabels([NAMES[m] for m in MODELS], fontsize=8)
axes[0].set_ylabel("conflict-cell AUROC (middle block)")
axes[0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "P2_fig2_repairs.png", dpi=150)
print("written", OUT)
