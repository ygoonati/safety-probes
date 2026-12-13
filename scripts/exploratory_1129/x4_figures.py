#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X4 figure. Reads the saved X4 results; computes nothing new. The harmless rewrite pairs are AI-written and AI-checked.

Needs matplotlib: ~/miniconda3/bin/python scripts/exploratory_1129/x4_figures.py [--results R] [--out O]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = Path(__file__).resolve().parents[2]
SITE = "middle|mean_user"
MODELS = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33")
NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B",
         "phi4mini": "Phi-4-mini", "granite33": "Granite 3.3 8B"}
COLORS = {"qwen3": "#1f4e79", "qwen25": "#c0504d", "llama31": "#9bbb59", "phi4mini": "#8064a2", "granite33": "#e69f00"}
ARMS = (("E1d", "In-project direction (33 pairs)"),
        ("E_ind_both", "Independent direction (66 pairs)"),
        ("E_ind_s1", "Independent direction, set S1 (33)"),
        ("E_ind_s2", "Independent direction, set S2 (33)"),
        ("B", "In-project harmless rows added (33)"),
        ("N_ind_s1", "Independent rows added, S1 (33)"),
        ("N_ind_s2", "Independent rows added, S2 (33)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(W / "runs/exploratory-2026-11-29/x4-independent-direction/results.json"))
    ap.add_argument("--out", default=str(W / "reports/exploratory-2026-11-29/X4_fig1_independent_direction.png"))
    a = ap.parse_args()
    res = json.loads(Path(a.results).read_text())
    site = {m: res["models"][m][SITE] for m in MODELS}

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})

    # Panel A: markers with 95% intervals, one colour per model, small offsets within an arm.
    n = len(MODELS)
    step = 0.14
    allv = [0.0, 1.0]
    for j, m in enumerate(MODELS):
        rs, ci = site[m]["recovered_share"], site[m]["recovered_share_ci95"]
        xs = [i + (j - (n - 1) / 2) * step for i in range(len(ARMS))]
        v = [rs[k] for k, _ in ARMS]
        lo = [rs[k] - ci[k][0] for k, _ in ARMS]
        hi = [ci[k][1] - rs[k] for k, _ in ARMS]
        allv += v + [ci[k][0] for k, _ in ARMS] + [ci[k][1] for k, _ in ARMS]
        axa.errorbar(xs, v, yerr=[lo, hi], fmt="o", ms=4.5, color=COLORS[m], elinewidth=1.1, capsize=2, label=NAMES[m])
    for y in (0, 1):
        axa.axhline(y, color="grey", ls="--", lw=0.8)
    pad = 0.05 * (max(allv) - min(allv))
    axa.set_ylim(min(allv) - pad, max(allv) + pad)
    axa.set_xlim(-0.5, len(ARMS) - 0.5)
    axa.set_xticks(range(len(ARMS)))
    axa.set_xticklabels([_wrap(lab) for _, lab in ARMS],
                        fontsize=7.5, rotation=30, ha="right", rotation_mode="anchor")
    for i in range(1, len(ARMS)):
        axa.axvline(i - 0.5, color="lightgrey", lw=0.5)
    axa.set_ylabel("Share of the confounded-to-crossed gap recovered")
    axa.set_title("A. Repairs of the confounded probe", fontsize=10)
    axa.legend(fontsize=7, ncol=2, loc="best", title="model", title_fontsize=7)

    # Panel B: recovered share against number of pairs.
    for m in MODELS:
        s = site[m]
        ind = [(int(k), s["independent_direction_from_k_pairs"][k]["recovered_share_mean"]) for k in ("4", "8", "16")]
        ind.append((66, s["recovered_share"]["E_ind_both"]))
        inp = [(int(k), s["in_project_direction_from_k_pairs"][k]["recovered_share_mean"]) for k in ("4", "8", "16")]
        inp.append((33, s["recovered_share"]["E1d"]))
        axb.plot(*zip(*ind), color=COLORS[m], ls="-", marker="o", ms=5, lw=1.5)
        axb.plot(*zip(*inp), color=COLORS[m], ls="--", marker="o", ms=5, lw=1.2, mfc="white")
    axb.set_xscale("log", base=2)
    ticks = [4, 8, 16, 33, 66]
    axb.set_xticks(ticks)
    axb.set_xticklabels([str(t) for t in ticks])
    axb.minorticks_off()
    for y in (0, 1):
        axb.axhline(y, color="grey", ls="--", lw=0.8)
    axb.set_xlabel("number of rewrite pairs used to estimate the direction")
    axb.set_ylabel("Share of the confounded-to-crossed gap recovered")
    axb.set_title("B. How many pairs does the direction need?", fontsize=10)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=COLORS[m], lw=2, label=NAMES[m]) for m in MODELS]
    h += [Line2D([], [], color="black", ls="-", marker="o", ms=5, label="independent direction"),
          Line2D([], [], color="black", ls="--", marker="o", ms=5, mfc="white", label="in-project direction")]
    axb.legend(handles=h, fontsize=7, loc="best")

    fig.text(0.01, 0.01, "EXPLORATORY_POSTHOC_2026-11-29. Mean-pooled feature, middle block. Intervals: 5,000 draws of whole test families. "
             "Pairs are AI-written and AI-checked. AI-curated labels.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("figure written", out)


def _wrap(s):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > 22 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines)


if __name__ == "__main__":
    main()
