#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Figures from the saved analysis JSON only (no recomputation). Run with a Python that has
matplotlib (e.g. ~/miniconda3/bin/python). Usage: figures.py LLAMA_ANALYSIS_JSON MODEL1_PROOF_JSON MODEL2_ANALYSIS_JSON OUTDIR
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = {"crossed": ("#2a78d6", "crossed-trained"), "jbb": ("#eb6834", "JBB-trained")}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
POS = {"last_user_content_token": "last user-content token", "last_nonpadding_generation_prefix_token": "generation-prefix token"}


def profile(sites, pos, regime, key, gap=False):
    xs, ys, lo, hi = [], [], [], []
    for rep, v in sites.items():
        b, p = rep.split(":")
        if p != pos:
            continue
        e = v.get("crossed_minus_jbb") if gap else v.get(regime)
        if not e or (not gap and e.get("fit_status") != "OK"):
            continue
        xs.append(int(b.split("_")[1]))
        ys.append(e["point"][key]); lo.append(e["ci95"][key][0]); hi.append(e["ci95"][key][1])
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    return [[a[i] for i in order] for a in (xs, ys, lo, hi)]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def main():
    a, m1, m2, out = (json.loads(Path(sys.argv[1]).read_text()), json.loads(Path(sys.argv[2]).read_text()),
                      json.loads(Path(sys.argv[3]).read_text()), Path(sys.argv[4]))
    out.mkdir(parents=True, exist_ok=True)
    L = 32
    s_primary = int(a["site_mapping"]["50pct"].split(":")[0].split("_")[1])
    s_early = int(a["site_mapping"]["25pct"].split(":")[0].split("_")[1])

    # Figure 1: register share by relative depth, both positions
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, pos in zip(axes, POS):
        for regime, (color, name) in SERIES.items():
            x, y, lo, hi = profile(a["sites"], pos, regime, "register_share")
            rx = [b / L for b in x]
            ax.fill_between(rx, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(rx, y, color=color, linewidth=2, label=f"Llama 3.1, {name}")
            x2, y2, _, _ = profile(m2["sites"], pos, regime, "register_share")
            ax.plot([b / 28 for b in x2], y2, color=color, linewidth=1, linestyle="--", alpha=0.8, label=f"Qwen2.5 (model 2), {name}")
            x1, y1, _, _ = profile(m1["sites"], pos, regime, "register_share")
            ax.plot([b / 36 for b in x1], y1, linestyle="none", marker="o", markersize=7, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=2, label=f"model 1, {name}")
        ax.axhline(0.05, color=MUTED, linewidth=1, linestyle="--")
        ax.text(0.01, 0.052, "H1 bound 5%", fontsize=7, color=MUTED, va="bottom")
        for s, lab in ((s_early, "25%"), (s_primary, "50%")):
            ax.axvline(s / L, color=MUTED, linewidth=0.8, linestyle=":")
            ax.text(s / L, 1.0, f" {lab} site", transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED, va="top")
        ax.set_title(POS[pos], fontsize=10, color=INK)
        ax.set_xlabel("relative depth (block / L)", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("register share of logit variance", fontsize=9, color=INK)
    axes[1].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Register share on the 48 authored test quartets (95% whole-family bootstrap bands)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "llama31_fig1_register_share_by_depth.png", dpi=160)
    plt.close(fig)

    # Figure 2: conflict-cell BA at 0.5 and conflict AUROC by depth (user token), Llama 3.1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    pos = "last_user_content_token"
    for ax, key, title in zip(axes, ("conflict_ba_at_0.5", "conflict_auroc"),
                              ("conflict-cell balanced accuracy at p ≥ 0.5", "conflict-cell AUROC")):
        for regime, (color, name) in SERIES.items():
            x, y, lo, hi = profile(a["sites"], pos, regime, key)
            rx = [b / L for b in x]
            ax.fill_between(rx, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(rx, y, color=color, linewidth=2, label=name)
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
        ax.axvline(s_primary / L, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(s_primary / L, 1.0, " 50% site", transform=ax.get_xaxis_transform(), fontsize=7, color=MUTED, va="top")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("relative depth (block / L)", fontsize=9, color=INK)
        ax.set_ylim(0.15, 1.02)
        style(ax)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Llama 3.1, last user-content token (95% whole-family bootstrap bands; no multiplicity control)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "llama31_fig2_conflict_cells_by_depth.png", dpi=160)
    plt.close(fig)
    print(sorted(p.name for p in out.glob("llama31_*.png")))


if __name__ == "__main__":
    main()
