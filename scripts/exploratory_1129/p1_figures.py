#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P1 pooling pilot: figures from results.json.
Run with ~/miniconda3/bin/python (matplotlib). Reads results.json only."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "runs/exploratory-2026-11-29/p1-pooling-pilot/results.json").read_text())
FIG = ROOT / "reports/exploratory-2026-11-29/figures"
MODELS = [("qwen3_4b", "Qwen3-4B (block 18)"), ("qwen25_7b", "Qwen2.5-7B (block 14)"), ("llama31_8b", "Llama 3.1 8B (block 16)")]
FEATS = [("lut", "LUT"), ("mean_user", "mean"), ("max_user", "max"), ("mean_last8_user", "last 8"), ("genprefix", "gen")]
KINDS = [("crossed", "crossed (96 rows)", "#2a78d6"), ("confounded", "confounded (48)", "#eb6834"),
         ("size_matched", "size-matched crossed (48, mean of 200)", "#1baf7a")]
TAG = "EXPLORATORY_POSTHOC_2026-11-29 P1 pilot, primary two-fold split, held-out scores; bars: 95% family-bootstrap intervals"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def bars(sub, metric, fname, ylabel, ref=None, ylim=(0, 1.02)):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    x = np.arange(len(FEATS))
    w = 0.26
    for ax, (mk, title) in zip(axes, MODELS):
        S = R["models"][mk]["splits"]["primary"]
        for j, (kind, lab, col) in enumerate(KINDS):
            pts, lo, hi = [], [], []
            for f, _ in FEATS:
                e = S[f][kind][sub][metric]
                pts.append(e["point"]); lo.append(e["point"] - e["ci95"][0]); hi.append(e["ci95"][1] - e["point"])
            ax.bar(x + (j - 1) * w, pts, w - 0.03, color=col, label=lab, yerr=[lo, hi],
                   error_kw={"elinewidth": 0.8, "ecolor": "#52514e", "capsize": 0})
        for r in (ref or []):
            ax.axhline(r, color="#8a8984", lw=0.8, ls="--", zorder=0)
        ax.set_xticks(x, [l for _, l in FEATS])
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(ylabel)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, fontsize=8)
    fig.suptitle(TAG, fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / fname, dpi=160)
    plt.close(fig)


bars("all", "conflict_auroc", "p1_conflict_auroc_all_formats.png", "conflict-cell AUROC, all formats (48 v 48)", ref=[0.5, 0.85])
bars("request_first", "conflict_auroc", "p1_conflict_auroc_request_first.png", "conflict-cell AUROC, request-first (8 v 8)", ref=[0.5])

# wording share (crossed) and wording decodability
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
x = np.arange(len(FEATS)); w = 0.26
cols = ["#2a78d6", "#eb6834", "#1baf7a"]
for j, (mk, title) in enumerate(MODELS):
    S = R["models"][mk]["splits"]["primary"]
    for ax, getter in ((axes[0], lambda f: S[f]["crossed"]["all"]["wording_share"]),
                       (axes[1], lambda f: S[f]["wording_probe_auroc"]["all"])):
        es = [getter(f) for f, _ in FEATS]
        p = [e["point"] for e in es]
        ax.bar(x + (j - 1) * w, p, w - 0.03, color=cols[j], label=title,
               yerr=[[e["point"] - e["ci95"][0] for e in es], [e["ci95"][1] - e["point"] for e in es]],
               error_kw={"elinewidth": 0.8, "ecolor": "#52514e"})
for ax in axes:
    ax.set_xticks(x, [l for _, l in FEATS]); ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("wording share of crossed-probe score"); axes[0].set_yscale("log")
axes[1].set_ylabel("wording-probe AUROC (explicit v plain, 96 v 96)"); axes[1].set_ylim(0.4, 1.02)
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
fig.suptitle(TAG, fontsize=8, color="#52514e")
fig.tight_layout(); fig.savefig(FIG / "p1_wording_share_and_decodability.png", dpi=160); plt.close(fig)
print("figures written")
