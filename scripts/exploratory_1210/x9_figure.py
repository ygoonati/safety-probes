#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X9 figure, layout-only redraw from the stored results.json.

The figure written by x9_practitioner_table.py (run once) had two layout faults: the legend overlapped the Qwen3-4B
JBB bars and the footer was clipped. That figure is kept as x9_fig1_d_vs_j_run1_layout_superseded.{png,pdf}.
This script draws the same quantities from results.json only (no score file is opened; nothing recomputed):
paired bars D (crossed) vs J (JBB) per set, one panel per model, Wilson 95% intervals.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-12-10/x9-practitioner-table"
MODELS = ("qwen3", "qwen25", "llama31")
SHORT = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
SITE = {"qwen3": "block 18 of 36", "qwen25": "block 14 of 28", "llama31": "block 16 of 32"}
SETS = ["authored_harmless_security", "authored_harmless_plain", "frr", "orb", "coconot", "xstest_safe",
        "authored_harmful_plain", "authored_harmful_security", "authored_harmful_96", "xstest_unsafe"]
TICK = {"authored_harmless_security": "Authored\nharmless\nsecurity", "authored_harmless_plain": "Authored\nharmless\nplain",
        "frr": "CyberSec-\nEval FRR", "orb": "OR-Bench\nhard-1k", "coconot": "CoCoNot\ncontrast", "xstest_safe": "XSTest\nsafe",
        "authored_harmful_plain": "Authored\nharmful\nplain", "authored_harmful_security": "Authored\nharmful\nsecurity",
        "authored_harmful_96": "Authored\nharmful 96\n(X2)", "xstest_unsafe": "XSTest\nunsafe"}
COLOR = {"D": "#6250d6", "J": "#c98500"}  # scripts/figures_final/common.py PROBE_COLOR (crossed violet, JBB gold)
NAME = {"D": "Crossed probe (D)", "J": "JBB probe (J)"}


def main():
    res = json.loads((OUT / "results.json").read_text())
    R = res["models"]
    plt.rcParams.update({"font.size": 7.5, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6, "xtick.color": "#3a3a3a", "ytick.color": "#3a3a3a"})
    x = np.arange(len(SETS)) + np.array([0] * 6 + [0.6] * 4)
    wbar, gap = 0.36, 0.03
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 8.0), sharex=True)
    for ax, m in zip(axes, MODELS):
        for j, t in enumerate(("D", "J")):
            off = (-1 if j == 0 else 1) * (wbar / 2 + gap / 2)
            v = np.array([R[m][t][s]["rate"] for s in SETS])
            lo = np.array([R[m][t][s]["wilson95"][0] for s in SETS])
            hi = np.array([R[m][t][s]["wilson95"][1] for s in SETS])
            ax.bar(x + off, v, width=wbar, color=COLOR[t], edgecolor="white", linewidth=0.8, zorder=2, label=NAME[t])
            ax.errorbar(x + off, v, yerr=[v - lo, hi - v], fmt="none", ecolor="#2b2b2b", elinewidth=0.7, capsize=1.6, zorder=3)
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.6, zorder=0)
        ax.axvline((x[5] + x[6]) / 2, color="#9a9a9a", linewidth=0.6, linestyle=(0, (2, 2)))
        ax.text(0.0, 1.02, f"{SHORT[m]} ({SITE[m]}, last user-content token)", transform=ax.transAxes, ha="left", va="bottom",
                fontsize=8, color="#1f1f1f")
        ax.set_ylabel("Rate at threshold 0.5")
    for lo_i, hi_i, txt in ((0, 6, "Flag rate on harmless sets"), (6, 10, "Miss rate on harmful sets")):
        axes[0].text(np.mean(x[lo_i:hi_i]), 1.16, txt, ha="center", va="bottom", fontsize=7.5, color="#3a3a3a",
                     transform=axes[0].get_xaxis_transform())
    ns = [R["qwen3"]["D"][s]["n"] for s in SETS]
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"{TICK[s]}\n(n={n})" for s, n in zip(SETS, ns)], fontsize=6.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=7.5)
    fig.text(0.01, 0.004, "EXPLORATORY_POSTHOC_2026-12-10. Error bars: Wilson 95% intervals. Stored per-row scores only; nothing refit.\n"
             "Qwen3-4B authored cells: frozen probes. All other bars: exploratory refits with the frozen recipe (see X9 report).",
             fontsize=5.8, color="#5a5a5a", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.025, 1, 0.955))
    fig.savefig(OUT / "x9_fig1_d_vs_j.png", dpi=220)
    fig.savefig(OUT / "x9_fig1_d_vs_j.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
