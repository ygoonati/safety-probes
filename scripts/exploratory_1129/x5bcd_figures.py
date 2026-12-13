#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 -- X5b/X5c/X5d figures. Reads saved results only; computes nothing new (no analysis).
Plots stored numbers, writes plotted_values.json, then re-reads the sources and checks equality (exit 1 on any difference).

Needs matplotlib: ~/miniconda3/bin/python -W ignore scripts/exploratory_1129/x5bcd_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

W = Path(__file__).resolve().parents[2]
R = W / "runs/exploratory-2026-11-29"
SRC = {"x5b": R / "x5b-writer-or-prompts/results.json",
       "x5c": R / "x5c-hard-negatives-other-prompts/results.json",
       "x5": R / "x5-rewrite-direction/results.json",
       "x5d": R / "x5d-residual-wording-vs-harm/results.json"}
OUTDIR = R / "x5bcd-figures"
FIGDIR = W / "reports/exploratory-2026-11-29"
SITE = "middle|mean_user"
MODELS = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33")
NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B",
         "phi4mini": "Phi-4-mini", "granite33": "Granite 3.3 8B"}
COLORS = {"qwen3": "#1f4e79", "qwen25": "#c0504d", "llama31": "#9bbb59", "phi4mini": "#8064a2", "granite33": "#e69f00"}
POS = ("own_same17", "r2_same17", "own_other16", "r2_other16")
TICKS = ("Own writer\nsame prompts", "Other writer\nsame prompts", "Own writer\nother prompts", "Other writer\nother prompts")
YLAB = "Share of the confounded-to-crossed gap recovered"
KS = ("2", "4", "8", "16", "24")
NAMED = ("E1d", "E_rw_both", "E_ind_both", "E_test_all48", "E_rw_r1", "E_rw_r2")
REFS = ("E_ind_both", "E1d", "B", "N_rw_both")


def load():
    return {k: json.loads(p.read_text())["models"] for k, p in SRC.items()}


def collect(d):
    """Every plotted number, keyed figure -> model -> series."""
    out = {"fig1": {}, "fig2": {}}
    for m in MODELS:
        f1 = {}
        for panel, src, key, pre in (("left", "x5b", "part2", ""), ("right", "x5c", "part2_3_4", "rows_")):
            blk = d[src][m][SITE][key]
            for p in POS:
                f1[f"{panel}|{pre}{p}|mean"] = blk["recovered_share_mean"][pre + p]
                f1[f"{panel}|{pre}{p}|p2_5"], f1[f"{panel}|{pre}{p}|p97_5"] = blk["recovered_share_p2_5_p97_5"][pre + p]
        rs = d["x5"][m][SITE]["recovered_share"]
        for n in REFS:
            f1[f"ref|{n}"] = rs[n]
        out["fig1"][m] = f1
        s = d["x5d"][m][SITE]
        f2 = {"draws": [[dr["rho"], dr["recovered_share"]] for k in KS for dr in s["in_project_subsets"][k]["draws"]],
              "path_interior": [[p["rho"], p["recovered_share"]] for p in s["path"][1:-1]]}
        for n in NAMED:
            f2[n] = [s["named_directions"][n]["rho"], s["named_directions"][n]["recovered_share"]]
        out["fig2"][m] = f2
    return out


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig1(v):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
    offs = {m: (i - 2) * 0.11 for i, m in enumerate(MODELS)}
    for ax, panel, ttl, pre in ((axs[0], "left", "Wording direction erased", ""),
                                (axs[1], "right", "Harmless security-worded rows added", "rows_")):
        style(ax)
        for y, kw in ((0, dict(color="grey", ls="--", lw=0.8)), (1, dict(color="grey", ls="--", lw=0.8)),
                      (0.5, dict(color="lightgrey", ls="-", lw=0.6))):
            ax.axhline(y, zorder=1, **kw)
        for m in MODELS:
            c, f = COLORS[m], v["fig1"][m]
            for i, p in enumerate(POS):
                x = i + offs[m]
                ax.plot([x, x], [f[f"{panel}|{pre}{p}|p2_5"], f[f"{panel}|{pre}{p}|p97_5"]], "-", color=c, lw=1.0, zorder=2)
                ax.plot(x, f[f"{panel}|{pre}{p}|mean"], "o", color=c, ms=8, mec="white", mew=0.8, zorder=4)
            # reference markers from the full training set, drawn in a separate slot to the right
            x = 4.35 + offs[m]
            if panel == "left":
                ax.plot(x, f["ref|E_ind_both"], "^", mfc="white", mec=c, mew=1.4, ms=8, zorder=3)
                ax.plot(x, f["ref|E1d"], "s", mfc="white", mec=c, mew=1.4, ms=7, zorder=3)
            else:
                ax.plot(x, f["ref|B"], "s", mfc="white", mec=c, mew=1.4, ms=7, zorder=3)
                ax.plot(x, f["ref|N_rw_both"], "D", mfc="white", mec=c, mew=1.4, ms=7, zorder=3)
        ax.set_xticks(list(range(4)) + [4.35])
        ax.set_xticklabels(TICKS + ("Full training set\n(reference)",), fontsize=7.2)
        ax.set_xlim(-0.6, 4.95)
        ax.set_title(ttl, fontsize=10)
    axs[0].set_ylim(-0.05, 1.05)
    axs[0].set_ylabel(YLAB)
    fig.suptitle("Both repairs work only with rewrites of the training prompts themselves", fontsize=10.5, x=0.5, y=0.98)
    h = [Line2D([], [], color=COLORS[m], lw=2, marker="o", ms=7, label=NAMES[m]) for m in MODELS]
    h += [Line2D([], [], color="black", ls="", marker="s", ms=7, mfc="white", label="in-project material, full training set"),
          Line2D([], [], color="black", ls="", marker="^", ms=7, mfc="white", label="independent direction, full training set"),
          Line2D([], [], color="black", ls="", marker="D", ms=7, mfc="white", label="other writers' 64 rewritten rows, full training set")]
    axs[1].legend(handles=h, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    note = ("EXPLORATORY_POSTHOC_2026-12-01. Mean-pooled feature, middle block. Probe trained on 17 of 33 training families; "
            "means and 2.5 to 97.5 percentiles over 200 random splits (spread of splits, not of families). "
            "Rewrites are AI-written and AI-checked. AI-curated labels.")
    fig.text(0.01, 0.01, note, fontsize=6.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    p = FIGDIR / "X5bc_fig1_same_prompts_needed.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig2(v):
    fig, ax = plt.subplots(figsize=(13, 6.2))
    style(ax)
    for y, kw in ((0, dict(color="grey", ls="--", lw=0.8)), (1, dict(color="grey", ls="--", lw=0.8)),
                  (0.5, dict(color="lightgrey", ls="-", lw=0.6))):
        ax.axhline(y, zorder=1, **kw)
    ax.axvline(1.0, color="grey", ls="--", lw=0.8, zorder=1)
    for m in MODELS:
        c, f = COLORS[m], v["fig2"][m]
        ax.plot([d[0] for d in f["draws"]], [d[1] for d in f["draws"]], ".", color=c, ms=3.5, alpha=0.3, mew=0, zorder=2)
        ax.plot([d[0] for d in f["path_interior"]], [d[1] for d in f["path_interior"]], "-o", color=c, lw=1.4, ms=4.5, zorder=3)
        ax.plot(*f["E1d"], "o", color=c, ms=10, mec="black", mew=0.8, zorder=6)
        ax.plot(*f["E_rw_both"], "D", color=c, ms=10, mec="black", mew=0.8, zorder=6)
        ax.plot(*f["E_ind_both"], "s", color=c, ms=10, mec="black", mew=0.8, zorder=6)
        for n in ("E_rw_r1", "E_rw_r2"):
            ax.plot(*f[n], "D", mfc="white", mec=c, mew=1.3, ms=6, zorder=5)
        ax.plot(*f["E_test_all48"], "^", mfc="white", mec=c, mew=1.6, ms=10, zorder=6)
    # labels once, at the marker groups
    def grp(n):
        xs = [v["fig2"][m][n][0] for m in MODELS]
        ys = [v["fig2"][m][n][1] for m in MODELS]
        return xs, ys
    xs, ys = grp("E1d")
    ax.annotate("in-project", (sum(xs) / 5, max(ys)), xytext=(-4, 14), textcoords="offset points", ha="left", fontsize=8.5)
    xs, ys = grp("E_rw_both")
    ax.annotate("rewrites", (max(xs), max(ys)), xytext=(10, 10), textcoords="offset points", ha="left", fontsize=8.5)
    xs, ys = grp("E_ind_both")
    ax.annotate("independent", (sum(xs) / 5, max(ys)), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8.5)
    xs, ys = grp("E_test_all48")
    ax.annotate("test pairs (direction estimated from the scored rows)", (min(xs), max(ys)), xytext=(8, 16),
                textcoords="offset points", ha="left", fontsize=8.5)
    allx = [d[0] for m in MODELS for d in v["fig2"][m]["draws"]] + [v["fig2"][m][n][0] for m in MODELS for n in NAMED]
    ax.set_xlim(-0.05, 2.2)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Wording difference left after erasure / harm difference (ρ, in the probe's standardised units)")
    ax.set_ylabel(YLAB)
    ax.set_title("The repair is half done where the wording left over equals the harm difference", fontsize=10.5)
    h = [Line2D([], [], color=COLORS[m], lw=2, label=NAMES[m]) for m in MODELS]
    h += [Line2D([], [], color="grey", ls="", marker=".", ms=6, alpha=0.5, label="in-project subset draw (250)"),
          Line2D([], [], color="grey", marker="o", ms=4.5, lw=1.4, label="path between independent and in-project"),
          Line2D([], [], color="black", ls="", marker="o", ms=8, label="in-project direction"),
          Line2D([], [], color="black", ls="", marker="D", ms=8, label="rewrite direction, both writers"),
          Line2D([], [], color="black", ls="", marker="D", ms=6, mfc="white", label="rewrite direction, one writer"),
          Line2D([], [], color="black", ls="", marker="s", ms=8, label="independent direction"),
          Line2D([], [], color="black", ls="", marker="^", ms=8, mfc="white", label="all-48 test-pair direction")]
    ax.legend(handles=h, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0)
    fig.text(0.01, 0.01, "EXPLORATORY_POSTHOC_2026-12-01. Mean-pooled feature, middle block. 265 directions per model. "
             "Rewrites are AI-written and AI-checked. AI-curated labels.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    p = FIGDIR / "X5d_fig1_leftover_wording.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def check(plotted):
    """Reload sources independently and compare every plotted number (exact equality)."""
    d = load()
    counts = {"fig1": 0, "fig2": 0}
    diffs = []

    def eq(fig, label, a, b):
        counts[fig] += 1
        if a != b:
            diffs.append(f"{fig} {label}: plotted {a!r} vs stored {b!r}")

    for m in MODELS:
        s1 = plotted["fig1"][m]
        for panel, src, key, pre in (("left", "x5b", "part2", ""), ("right", "x5c", "part2_3_4", "rows_")):
            b = d[src][m][SITE][key]
            for p in POS:
                eq("fig1", f"{m} {panel} {pre}{p} mean", s1[f"{panel}|{pre}{p}|mean"], b["recovered_share_mean"][pre + p])
                lo, hi = b["recovered_share_p2_5_p97_5"][pre + p][0], b["recovered_share_p2_5_p97_5"][pre + p][1]
                eq("fig1", f"{m} {panel} {pre}{p} p2.5", s1[f"{panel}|{pre}{p}|p2_5"], lo)
                eq("fig1", f"{m} {panel} {pre}{p} p97.5", s1[f"{panel}|{pre}{p}|p97_5"], hi)
        for n in REFS:
            eq("fig1", f"{m} ref {n}", s1[f"ref|{n}"], d["x5"][m][SITE]["recovered_share"][n])
        s2, b = plotted["fig2"][m], d["x5d"][m][SITE]
        i = 0
        for k in KS:
            for dr in b["in_project_subsets"][k]["draws"]:
                eq("fig2", f"{m} draw{i} rho", s2["draws"][i][0], dr["rho"])
                eq("fig2", f"{m} draw{i} share", s2["draws"][i][1], dr["recovered_share"])
                i += 1
        if i != 250:
            diffs.append(f"{m}: {i} draws, expected 250")
        if len(s2["path_interior"]) != 9 or len(b["path"]) != 11:
            diffs.append(f"{m}: path counts {len(s2['path_interior'])}/{len(b['path'])}")
        for j, p in enumerate(b["path"][1:-1]):
            eq("fig2", f"{m} path{j} rho", s2["path_interior"][j][0], p["rho"])
            eq("fig2", f"{m} path{j} share", s2["path_interior"][j][1], p["recovered_share"])
        for n in NAMED:
            eq("fig2", f"{m} {n} rho", s2[n][0], b["named_directions"][n]["rho"])
            eq("fig2", f"{m} {n} share", s2[n][1], b["named_directions"][n]["recovered_share"])
    res = {"counts_compared": counts, "n_differences": len(diffs), "differences": diffs, "all_equal": not diffs}
    (OUTDIR / "value_check.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    FIGDIR.mkdir(parents=True, exist_ok=True)
    plotted = collect(load())
    (OUTDIR / "plotted_values.json").write_text(json.dumps(plotted, indent=1))
    print("written", fig1(plotted), fig2(plotted))
    res = check(json.loads((OUTDIR / "plotted_values.json").read_text()))
    print(res["counts_compared"], "all_equal:", res["all_equal"])
    if not res["all_equal"]:
        print("\n".join(res["differences"][:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
