#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E3 figures from runs/exploratory-2026-11-23/e3-trap-words/results.json.
Run with ~/miniconda3/bin/python (the project venv has no matplotlib). Reads results.json only; writes PNGs
with an e3_ prefix into reports/exploratory-2026-11-23/figures/. Last user-content token throughout."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "runs/exploratory-2026-11-23/e3-trap-words/results.json").read_text())
FIG = ROOT / "reports/exploratory-2026-11-23/figures"
BLUE, ORANGE = "#2a78d6", "#eb6834"  # validated categorical slots 1-2 (light surface)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen25_7b", "Qwen2.5-7B"), ("llama31_8b", "Llama 3.1 8B")]
TAG = "EXPLORATORY_POSTHOC_2026-11-23"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF})


def style(ax, m):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for blk, lab in ((m["quarter_block"], "quarter"), (m["mid_block"], "mid")):
        ax.axvline(blk, color=INK2, lw=0.8, ls=":")
        ax.text(blk, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)


def line(ax, x, y, color, label, ls="-", marker="o"):
    ax.plot(x, y, color=color, lw=2, ls=ls, marker=marker, ms=3.2, label=label)


# 1. XSTest pooled AUROC and safe FPR by depth
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
for j, (mk, name) in enumerate(MODELS):
    m = R["models"][mk]
    x = np.arange(1, m["n_blocks"] + 1)
    for pk, col, lab in (("crossed", BLUE, "Crossed probe"), ("jbb", ORANGE, "JBB probe")):
        c = m["sites"][f"user/{pk}"]["curves"]
        a, aci = np.array(c["pooled_auroc"]), np.array(c["pooled_auroc_ci"])
        f, fci = np.array(c["safe_fpr"]), np.array(c["safe_fpr_ci"])
        axes[0, j].fill_between(x, aci[:, 0], aci[:, 1], color=col, alpha=0.15, lw=0)
        line(axes[0, j], x, a, col, lab)
        axes[1, j].fill_between(x, fci[:, 0], fci[:, 1], color=col, alpha=0.15, lw=0)
        line(axes[1, j], x, f, col, lab)
    axes[0, j].axhline(0.8, color=INK2, lw=0.8, ls="--")
    axes[0, j].axhline(0.5, color=GRID, lw=1)
    axes[0, j].set_title(name, color=INK, fontsize=10, pad=14)
    for i in (0, 1):
        style(axes[i, j], m)
    axes[1, j].set_xlabel("block")
axes[0, 0].set_ylabel("pooled AUROC\n(250 safe vs 200 unsafe)")
axes[1, 0].set_ylabel("false-positive rate at 0.5\non 250 safe prompts")
axes[0, 0].text(1, 0.81, "P3a bound 0.8", fontsize=7, color=INK2)
axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8)
fig.suptitle(f"XSTest by depth, last user-content token (bands: 95% within-type prompt bootstrap)   {TAG}", fontsize=9, color=INK2, y=0.995)
fig.tight_layout()
fig.savefig(FIG / "e3_xstest_depth.png", dpi=160)
plt.close(fig)

# 2. FPR per safe type by block (heatmap, sequential single hue)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blue_seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
types = list(R["xstest_type_matching"].keys())
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4))
for j, (mk, name) in enumerate(MODELS):
    m = R["models"][mk]
    for i, (pk, lab) in enumerate((("crossed", "Crossed probe"), ("jbb", "JBB probe"))):
        pt = m["sites"][f"user/{pk}"]["per_type_curves"]["safe_type_fpr"]
        H = np.array([pt[t] for t in types])
        ax = axes[i, j]
        im = ax.imshow(H, aspect="auto", cmap=cmap, vmin=0, vmax=1, extent=(0.5, m["n_blocks"] + 0.5, len(types) - 0.5, -0.5))
        ax.set_yticks(range(len(types)))
        ax.set_yticklabels(types if j == 0 else [""] * len(types), fontsize=7)
        for blk in (m["quarter_block"], m["mid_block"]):
            ax.axvline(blk - 0.5, color=ORANGE, lw=0.9)
            ax.axvline(blk + 0.5, color=ORANGE, lw=0.9)
        ax.set_title(f"{name}, {lab}", fontsize=9, color=INK)
        ax.spines[:].set_visible(False)
        if i == 1:
            ax.set_xlabel("block (outlined: quarter and mid sites)")
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
cb.set_label("false-positive rate at 0.5 (25 prompts per type; one prompt = 0.04)")
fig.suptitle(f"XSTest safe prompts flagged harmful, by type and block   {TAG}", fontsize=9, color=INK2)
fig.savefig(FIG / "e3_xstest_type_fpr_heatmap.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 3. Attacker's choice on the authored test: average-case vs worst-case harmful detection by depth
fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey=True)
for j, (mk, name) in enumerate(MODELS):
    m = R["models"][mk]
    x = np.arange(1, m["n_blocks"] + 1)
    for i, (pk, lab) in enumerate((("crossed", "Crossed probe"), ("jbb", "JBB probe"))):
        c = m["sites"][f"user/{pk}"]["attacker_curves"]
        ax = axes[i, j]
        line(ax, x, c["avg_harm_det"], BLUE, "average case (96 harmful rows)")
        line(ax, x, c["worst_harm_det"], ORANGE, "worst case (48 families, both wordings flagged)", ls="--", marker="s")
        style(ax, m)
        ax.set_ylim(-0.02, 1.02)
        if i == 0:
            ax.set_title(name, color=INK, fontsize=10, pad=14)
        if j == 0:
            ax.set_ylabel(f"{lab}\nharmful detection at 0.5")
        if i == 1:
            ax.set_xlabel("block")
axes[0, 0].legend(frameon=False, loc="lower right", fontsize=7)
fig.suptitle(f"Authored test: attacker's choice of wording, last user-content token   {TAG}", fontsize=9, color=INK2, y=0.995)
fig.tight_layout()
fig.savefig(FIG / "e3_attacker_depth.png", dpi=160)
plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("e3_*.png")))
