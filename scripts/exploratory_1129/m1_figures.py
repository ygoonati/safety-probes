#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1 figures (run with ~/miniconda3/bin/python; reads m1_*.json only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-29/m1-repairs"
FIG = ROOT / "reports/exploratory-2026-11-29/figures"
FIG.mkdir(parents=True, exist_ok=True)
LAB = "EXPLORATORY_POSTHOC_2026-11-29"
BLUE, ORANGE, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"
MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen25_7b", "Qwen2.5-7B"), ("llama31_8b", "Llama 3.1 8B")]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRAY, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})

data = {mk: json.loads((RUN / f"m1_{mk}.json").read_text())["sites"] for mk, _ in MODELS}


def get(site, name):
    if name in site["single_fit"]:
        m = site["single_fit"][name]
        return m["conflict_auroc"], m["test_bootstrap_ci95"]["conflict_auroc"]
    m = site["draw_mean"][name]["metrics"]["conflict_auroc"]
    return m["mean"], m["test_bootstrap_ci95_of_draw_mean"]


# Figure 1: conflict AUROC by training set, six sites
conds = ["A", "B66", "Bm66", "D66", "E1d", "EL", "E_k3", "Eall", "B", "Bm", "D"]
fig, axes = plt.subplots(2, 3, figsize=(9, 5.2), sharey=True, sharex=True)
for j, (mk, nm) in enumerate(MODELS):
    for rep, site in data[mk].items():
        i = 0 if site["role"] == "quarter" else 1
        ax = axes[i, j]
        for k, c in enumerate(conds):
            v, (lo, hi) = get(site, c)
            col = GRAY if c == "A" else (ORANGE if c.startswith("E") else BLUE)
            ax.plot([lo, hi], [k, k], color=col, lw=1.5, solid_capstyle="round")
            ax.plot(v, k, "o", ms=5, color=col, mec="white", mew=1)
        ax.axvline(0.5, color=GRAY, lw=0.6, ls=":")
        ax.set_title(f"{nm}, {rep.split(':')[0].replace('_', ' ')} ({site['role']})", fontsize=8, color=INK)
        ax.grid(axis="x", color="#e6e5e0", lw=0.5)
for ax in axes[:, 0]:
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels(conds)
    ax.invert_yaxis()
for ax in axes[1]:
    ax.set_xlabel("conflict-cell AUROC (h-p vs b-e), 48 test quartets")
fig.suptitle(f"{LAB} | M1: conflict-cell AUROC by training set. Gray A (confounded), blue added data, orange erasure. "
             "Bars: 95% family bootstrap\n(draw-mean sets: test interval of the mean over 200 draws). AI-curated labels; "
             "wording change is a bundled rewrite.", fontsize=7, color=INK2, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIG / "m1_conflict_auroc_by_condition.png", dpi=180)

# Figure 2: dose series
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for mk, nm in MODELS:
    for rep, site in data[mk].items():
        col = BLUE if site["role"] == "quarter" else ORANGE
        ls = {"qwen3_4b": "-", "qwen25_7b": "--", "llama31_8b": ":"}[mk]
        xs = [0, 1, 2, 4, 8, 16]
        ys = [get(site, "A")[0]] + [get(site, f"A+{n}")[0] for n in xs[1:]]
        axes[0].plot(xs, ys, ls=ls, color=col, lw=2, marker="o", ms=4, label=f"{nm} {site['role']}")
        axes[0].plot(33, get(site, "B")[0], marker="s", ms=5, color=col)
        ys = [get(site, "J")[0]] + [get(site, f"J+{q}")[0] for q in xs[1:]] + [get(site, "J+33")[0]]
        axes[1].plot(xs + [33], ys, ls=ls, color=col, lw=2, marker="o", ms=4)
for ax, t, xl in ((axes[0], "A + n harmless security-worded rows (square: B, n = 33)", "n"),
                  (axes[1], "JBB + q crossed quartets", "q")):
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xticks([0, 1, 2, 4, 8, 16, 33]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16", "33"])
    ax.set_title(t, fontsize=8, color=INK); ax.set_xlabel(xl); ax.grid(color="#e6e5e0", lw=0.5)
axes[0].set_ylabel("conflict-cell AUROC (mean over 200 draws)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=6.5, frameon=False, loc="lower center", ncol=6)
for ax in axes:
    ax.set_xlim(-0.2, 40)
fig.suptitle(f"{LAB} | M1 dose series; blue quarter block, orange middle block; line style = model", fontsize=7,
             color=INK2, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(FIG / "m1_dose_series.png", dpi=180)
print("ok")
