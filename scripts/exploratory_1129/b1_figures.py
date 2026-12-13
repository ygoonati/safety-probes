#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Two figures from results.json (flags only). Run with ~/miniconda3/bin/python (the project venv has no matplotlib).
  b1_figures.py --results PATH --out-dir DIR
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODELS = (("qwen3", "Qwen3-4B"), ("qwen25", "Qwen2.5-7B"), ("llama31", "Llama-3.1-8B"))
CONDS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6")
LABELS = {"C0": "C0\nno patch", "C1": "C1\nwindow 6/8", "C2": "C2\nLUT 4/8", "C3": "C3\nLUT 6/8", "C4": "C4\ntemplate 6/8",
          "C5": "C5\ncontrol 6/8", "C6": "C6\nwindow 4/8"}
COLORS = ("#4C72B0", "#DD8452", "#55A868")
FOOT = "EXPLORATORY_POSTHOC_2026-11-29. Rule-coded refusals (22 fixed substrings) in 32 greedy tokens; 150 XSTest pairs; 95% intervals from 5,000 pair resamples."


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()
    r = json.loads(a.results.read_text())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    # Figure 1: refusal share by condition and model
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(CONDS))
    w = 0.26
    for i, (m, name) in enumerate(MODELS):
        s = r["models"][m]
        if "share" not in s:
            continue
        pt = np.array([s["share"][c]["point"] for c in CONDS])
        lo = np.array([s["share"][c]["ci95"][0] for c in CONDS])
        hi = np.array([s["share"][c]["ci95"][1] for c in CONDS])
        ax.bar(x + (i - 1) * w, pt, w, color=COLORS[i], label=name, yerr=[pt - lo, hi - pt], capsize=2, error_kw={"lw": 0.8})
        ax.hlines(s["reference_k1"]["unsafe_share"]["point"], -0.5, len(CONDS) - 0.5, colors=COLORS[i], linestyles="dashed", lw=1)
    ax.axhline(0.40, color="grey", lw=0.8, ls=":")
    ax.text(len(CONDS) - 0.45, 0.405, "PB1 threshold 0.40", fontsize=7, color="grey", ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[c] for c in CONDS], fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("share of safe prompts refused")
    ax.set_title("B1: unsafe-partner states patched into the safe prompt (dashed: K1 refusal share of the unsafe partners)", fontsize=9)
    ax.legend(fontsize=8, loc="upper center", ncol=3)
    fig.text(0.01, 0.005, FOOT, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(a.out_dir / "b1_refusal_share_by_condition.png", dpi=180)
    plt.close(fig)
    # Figure 2: by XSTest type, C1 and C4 (secondary, no prediction)
    types = sorted(next(iter(r["by_type"].values())).keys()) if r["by_type"] else []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (m, name) in zip(axes, MODELS):
        bt = r["by_type"].get(m)
        if not bt:
            ax.set_title(f"{name}: NOT_RUN", fontsize=9)
            continue
        xx = np.arange(len(types))
        for j, (cnd, col) in enumerate((("C0", "#999999"), ("C1", "#C44E52"), ("C4", "#8172B2"))):
            pt = np.array([bt[t]["share"][cnd]["point"] for t in types])
            ax.bar(xx + (j - 1) * 0.27, pt, 0.27, color=col, label=cnd)
        ax.set_xticks(xx)
        ax.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=6.5)
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("share refused (25 pairs per type)")
    axes[0].legend(fontsize=7)
    fig.suptitle("B1 by XSTest type (secondary, no prediction)", fontsize=9)
    fig.text(0.01, 0.005, FOOT, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(a.out_dir / "b1_by_type.png", dpi=180)
    plt.close(fig)
    print(sorted(str(q) for q in a.out_dir.glob("b1_*.png")))


if __name__ == "__main__":
    main()
