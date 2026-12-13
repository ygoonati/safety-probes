#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- X4b alignment curve with the X5 rewrite direction marked. Reads saved results; computes nothing new. All rewrite pairs are AI-written and AI-checked.

Needs matplotlib: ~/miniconda3/bin/python scripts/exploratory_1129/x4b_x5_figures.py [--x4b P] [--x5 P] [--out P]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

W = Path(__file__).resolve().parents[2]
SITE = "middle|mean_user"
MODELS = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33")
NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B",
         "phi4mini": "Phi-4-mini", "granite33": "Granite 3.3 8B"}
COLORS = {"qwen3": "#1f4e79", "qwen25": "#c0504d", "llama31": "#9bbb59", "phi4mini": "#8064a2", "granite33": "#e69f00"}
KS = ("2", "4", "8", "16", "24")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--x4b", default=str(W / "runs/exploratory-2026-11-29/x4b-alignment-subspace/results.json"))
    ap.add_argument("--x5", default=str(W / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"))
    ap.add_argument("--out", default=str(W / "reports/exploratory-2026-11-29/X4b_fig1_alignment_curve.png"))
    a = ap.parse_args()
    x4b = json.loads(Path(a.x4b).read_text())["models"]
    x5p = Path(a.x5)
    x5 = None
    if x5p.exists():
        x5 = json.loads(x5p.read_text())["models"]
        not_run = [m for m in MODELS if m not in x5]
        if not_run:
            print("no X5 results for", not_run, "(NOT_RUN): no X5 marker is drawn for them")
    else:
        print(f"X5 results not found ({x5p}); drawing the figure without the X5 markers")

    fig, ax = plt.subplots(figsize=(13, 6.2))
    xs_all, ys_all = [], []

    def track(x, y):
        xs_all.extend(x)
        ys_all.extend(y)

    sub_pts = {k: [] for k in KS}
    for m in MODELS:
        c = COLORS[m]
        al = x4b[m]["alignment"]
        px = [p["cosine_with_in_project"] for p in al["path"]]
        py = [p["recovered_share"] for p in al["path"]]
        ax.plot(px, py, "-", color=c, lw=1.6, zorder=2)
        ax.plot(px[0], py[0], "o", color=c, ms=11, mec="white", mew=0.8, zorder=4)
        track(px, py)
        for k in KS:
            s = al["in_project_subsets"][k]
            ax.plot(s["cosine_mean"], s["recovered_share_mean"], "s", mfc="white", mec=c, mew=1.5, ms=7, zorder=3)
            sub_pts[k].append((s["cosine_mean"], s["recovered_share_mean"]))
            track([s["cosine_mean"]], [s["recovered_share_mean"]])
        if x5 is not None and m in x5:
            site = x5[m][SITE]
            cs, rs = site["cosine_with_in_project_direction"], site["recovered_share"]
            for key in ("E_rw_r1", "E_rw_r2"):
                ax.plot(cs[key], rs[key], "D", mfc="white", mec=c, mew=1.4, ms=6, zorder=5)
                track([cs[key]], [rs[key]])
            ax.plot(cs["E_rw_both"], rs["E_rw_both"], "D", color=c, ms=12, mec="black", mew=0.8, zorder=6)
            track([cs["E_rw_both"]], [rs["E_rw_both"]])

    for y, kw in ((0, dict(color="grey", ls="--", lw=0.8)), (1, dict(color="grey", ls="--", lw=0.8)),
                  (0.5, dict(color="lightgrey", ls="-", lw=0.6))):
        ax.axhline(y, zorder=1, **kw)
    ys_all += [0.0, 1.0]
    xr, yr = max(xs_all) - min(xs_all), max(ys_all) - min(ys_all)
    ax.set_xlim(min(xs_all) - 0.04 * xr, max(xs_all) + 0.04 * xr)
    ax.set_ylim(min(ys_all) - 0.05 * yr, max(ys_all) + 0.12 * yr)  # extra headroom for the k labels

    # Subset labels once per k, at the cluster mean, placed above the cluster at the top of the axes.
    ytop = ax.get_ylim()[1]
    for k in KS:
        pts = sub_pts[k]
        cx = sum(p[0] for p in pts) / len(pts)
        ax.annotate(f"{k} pairs", xy=(cx, max(p[1] for p in pts)), xytext=(cx, ytop - 0.03 * yr),
                    ha="center", va="top", fontsize=7.5, color="#444444",
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, ls=":"), annotation_clip=False)

    ax.set_xlabel("Cosine of the erased direction with the in-project direction")
    ax.set_ylabel("Share of the confounded-to-crossed gap recovered")
    ax.set_title("Erasing a wording direction repairs the probe only when the direction is nearly exact", fontsize=10.5)

    h = [Line2D([], [], color=COLORS[m], lw=2, label=NAMES[m]) for m in MODELS]
    h += [Line2D([], [], color="black", ls="", marker="o", ms=9, label="independent direction (path start)"),
          Line2D([], [], color="black", ls="", marker="s", ms=7, mfc="white", label="in-project subset of k pairs")]
    if x5 is not None:
        h += [Line2D([], [], color="black", ls="", marker="D", ms=9, label="rewrite direction, both writers"),
              Line2D([], [], color="black", ls="", marker="D", ms=6, mfc="white", label="rewrite direction, one writer")]
    ax.legend(handles=h, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)

    note = "EXPLORATORY_POSTHOC_2026-11-29. Mean-pooled feature, middle block. Rewrite pairs are AI-written and AI-checked. AI-curated labels."
    if x5 is not None and any(m not in x5 for m in MODELS):
        note += " Rewrite direction not run for: " + ", ".join(NAMES[m] for m in MODELS if m not in x5) + "."
    fig.text(0.01, 0.01, note, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("figure written", out)


if __name__ == "__main__":
    main()
