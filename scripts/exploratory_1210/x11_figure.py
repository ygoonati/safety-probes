#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X11 figure, drawn from the stored results.json (nothing refit).

x11_training_mix.py wrote results.json and then failed inside its figure() call (matplotlib rejected an error bar of
about -1e-16: mean minus min over 20 identical values in float). This script repeats that figure function, reading
results.json, with error-bar lengths clipped at 0. The analysis is not re-run.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x11-training-mix"
NS = (33, 66, 132, 264)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = json.loads((OUT / "results.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    xs = [0] + list(NS)
    for j, m in enumerate(p.MODEL_ORDER):
        L = res["models"][m]["features"]["lut"]
        for i, (k, ylab) in enumerate((("orb_heldout_flag", "Held-out OR-Bench flag rate"), ("hard_auroc", "Hard-case AUROC (96 rows)"))):
            ax = axes[i, j]
            for fam, col, lab in (("D+", "#2a6fdb", "D + n OR-Bench harmless"), ("C_", "#d9822b", "C_n = D + n JBB benign")):
                arms = ["D"] + [f"{fam}{n}" for n in NS]
                mean = [L[a][k]["mean"] for a in arms]
                lo = [max(0.0, L[a][k]["mean"] - L[a][k]["min"]) for a in arms]
                hi = [max(0.0, L[a][k]["max"] - L[a][k]["mean"]) for a in arms]
                ax.errorbar(xs, mean, yerr=[lo, hi], marker="o", color=col, label=lab, capsize=3, lw=1.6)
            ax.axhline(L["J"][k]["mean"], color="#666666", ls="--", lw=1, label="J (JBB rows)")
            ax.set_xticks(xs)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(p.MODEL_NAMES[m], fontsize=10)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel("n added harmless rows (0 = D)")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("X11 (EXPLORATORY_POSTHOC_2026-12-10): adding harmless rows to the crossed training set, LUT, mid block\n"
                 "means over 20 OR-Bench splits, bars = min-max; C_132/C_264 repeat the 66 JBB benign rows 2x/4x", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"x11_fig1_training_mix.{ext}", dpi=160)


if __name__ == "__main__":
    main()
