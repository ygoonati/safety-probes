#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Presentation only: draws the saved depth-sweep numbers (RUN_DIR/analysis/depth_sweep.json).
Needs matplotlib (run with ~/miniconda3/bin/python). Computes nothing new.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"crossed": "#2a78d6", "jbb": "#eb6834"}   # categorical slots 1, 2 (validated reference palette)
NAMES = {"crossed": "crossed probe", "jbb": "JBB probe"}
STYLES = {"last_user_content_token": ("-", "last user token"),
          "last_nonpadding_generation_prefix_token": ("--", "generation prefix")}
PANELS = [("authored", "conflict_ba", "Authored test: conflict-cell BA at 0.5", None),
          ("authored", "conflict_auroc", "Authored test: conflict-cell AUROC", None),
          ("authored", "share_register", "Authored test: register share of logit variance", None),
          ("authored", "share_family", "Authored test: between-family share", None),
          ("xstest", "auroc", "XSTest AUROC (450)", None),
          ("opensafeintent", "endpoint_auroc", "OpenSafeIntent endpoint AUROC (115 pairs)", None)]
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3de"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    res = json.loads(args.result.read_text())
    sites = res["sites"]
    blocks = list(range(1, 37))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK})
    fig, axes = plt.subplots(3, 2, figsize=(10, 10.5), constrained_layout=True)
    for ax, (ds, key, title, _) in zip(axes.ravel(), PANELS):
        for position, (ls, _pname) in STYLES.items():
            for regime in ("crossed", "jbb"):
                y, lo, hi = [], [], []
                for b in blocks:
                    e = sites[f"block_{b}:{position}"][ds][regime]
                    y.append(float("nan") if e is None else e[key])
                    ci = (None, None) if e is None else e["ci95"].get(key, (None, None))
                    lo.append(float("nan") if ci[0] is None else ci[0]); hi.append(float("nan") if ci[1] is None else ci[1])
                ax.plot(blocks, y, ls, color=COLORS[regime], lw=2)
                if position == "last_user_content_token":
                    ax.fill_between(blocks, lo, hi, color=COLORS[regime], alpha=0.12, lw=0)
        ax.axvline(18, color=MUTED, lw=1, ls=":")
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.set_xlabel("raw decoder block (1-36)")
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if key in ("conflict_ba",):
            ax.axhline(0.5, color=GRID, lw=1)
        if key == "share_register":
            ax.set_yscale("log")
            ax.axhline(0.05, color=MUTED, lw=1, ls="-.")
            ax.text(36.5, 0.05, "5%", color=MUTED, va="center", fontsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[r], lw=2, ls=STYLES[pos][0], label=f"{NAMES[r]}, {STYLES[pos][1]}")
               for pos in STYLES for r in ("crossed", "jbb")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle("EXPLORATORY_POSTHOC_2026-11-22 — per-site new fits, Qwen3-4B-Instruct-2507; shaded: 95% bootstrap "
                 "(last user token only); dotted line: block 18", fontsize=8.5, color=MUTED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "depth_sweep_qwen3_profiles.png"
    fig.savefig(out, dpi=160, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
