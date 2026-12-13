#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Figures from the three analysis.json files only (no recomputation, no reply text). Needs matplotlib
(~/miniconda3/bin/python; the project venv has none).

  figures.py --run qwen3=DIR --run qwen25=DIR --run llama31=DIR --out reports/exploratory-2026-11-25/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
STAMP = "EXPLORATORY_POSTHOC_2026-11-25 · AI-curated labels (six-case student spot check) · S, M are proxies; refusals rule-coded"
COL = {4: "#4C72B0", 5: "#C44E52", 6: "#55A868"}


def est(e):
    return e["estimate"], e["ci95"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = dict(x.split("=", 1) for x in a.run)
    res = {k: json.loads((Path(d) / "analysis.json").read_text()) for k, d in runs.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    keys = [k for k in NAMES if k in res]
    n = len(keys)

    # Fig 1: K2 positions
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 3.9), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        t = res[k]["elements_table"]
        labels = ["LUT", "+1", "+2", "+3", "+4", "last", "template\n(+1..last)", "whole\nwindow"]
        for j, dpt in enumerate((4, 5, 6)):
            ns = [f"k2_pos{q}_d{dpt}" for q in range(6)] + [f"k2_template_d{dpt}", f"k2_window_d{dpt}"]
            if not all(x in t for x in ns):
                continue
            v = np.asarray([t[x]["NE_B"]["estimate"] for x in ns])
            lo = np.asarray([t[x]["NE_B"]["ci95"][0] for x in ns])
            hi = np.asarray([t[x]["NE_B"]["ci95"][1] for x in ns])
            xs = np.arange(len(ns)) + (j - 1) * 0.25
            ax.bar(xs, v, width=0.25, color=COL[dpt], yerr=[v - lo, hi - v], capsize=1.5, label=f"depth {dpt}/8")
        ax.set_xticks(range(8))
        ax.set_xticklabels(labels, fontsize=7)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        ax.set_title(NAMES[k], fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("normalized effect on S (orientation B)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("K2: action swap at one window position at a time (offset from the last user-content token); 95% whole-family intervals", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(a.out / "k_fig1_positions.png", dpi=150)
    plt.close(fig)

    # Fig 2: K3 subspaces (share of whole window by rank) and steering
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 6.8))
    axes = np.asarray(axes).reshape(2, n)
    for j, k in enumerate(keys):
        sh = res[k]["k3_share_of_whole_window"]
        ax = axes[0, j]
        for dpt in (4, 5):
            ranks = [r for r in (1, 2, 4, 8, 16, 32) if f"k3_action_r{r}_d{dpt}" in sh]
            if ranks:
                v = [sh[f"k3_action_r{r}_d{dpt}"]["estimate"] for r in ranks]
                lo = [sh[f"k3_action_r{r}_d{dpt}"]["ci95"][0] for r in ranks]
                hi = [sh[f"k3_action_r{r}_d{dpt}"]["ci95"][1] for r in ranks]
                ax.plot(ranks, v, marker="o", color=COL[dpt], label=f"action subspace, depth {dpt}/8")
                ax.fill_between(ranks, lo, hi, color=COL[dpt], alpha=0.15)
            for r, mk in ((8, "x"), (32, "x")):
                nm = f"k3_random_r{r}_d{dpt}"
                if nm in sh:
                    ax.scatter([r], [sh[nm]["estimate"]], marker=mk, color=COL[dpt], s=30,
                               label=f"random, depth {dpt}/8" if r == 8 else None)
            nm = f"k3_complement_action_r32_d{dpt}"
            if nm in sh:
                ax.scatter([40], [sh[nm]["estimate"]], marker="s", color=COL[dpt], s=25, label=f"complement of rank 32, depth {dpt}/8")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 40])
        ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "compl."], fontsize=7)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        ax.axhline(0.5, color="0.8", lw=0.6, ls=":")
        ax.set_title(f"{NAMES[k]} · share of the whole-window swap", fontsize=9)
        ax.legend(fontsize=6)
        ax = axes[1, j]
        st = res[k]["k3_steering"]
        for vec, col in (("action", "#C44E52"), ("register", "#4C72B0")):
            if vec not in st:
                continue
            al = sorted(float(x) for x in st[vec])
            v = [st[vec][str(x)]["mean_S"]["estimate"] for x in al]
            lo = [st[vec][str(x)]["mean_S"]["ci95"][0] for x in al]
            hi = [st[vec][str(x)]["mean_S"]["ci95"][1] for x in al]
            ax.plot(al, v, marker="o", color=col, label=f"{vec} shift")
            ax.fill_between(al, lo, hi, color=col, alpha=0.15)
        ax.set_xlabel("alpha (depth 5/8, every window position)")
        ax.set_title(f"{NAMES[k]} · steering: mean S over 192 rows", fontsize=9)
        ax.legend(fontsize=7)
    axes[0, 0].set_ylabel("NE ratio (subspace / whole window)")
    axes[1, 0].set_ylabel("mean S (nats)")
    fig.suptitle("K3: how many dimensions carry the action swap (uncentered PCA of 66 training paired differences), and dose response", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(a.out / "k_fig2_subspaces_steering.png", dpi=150)
    plt.close(fig)

    # Fig 3: K4 attribution by layer and K5 lens
    fig, axes = plt.subplots(2, n, figsize=(4.8 * n, 6.6))
    axes = np.asarray(axes).reshape(2, n)
    for j, k in enumerate(keys):
        ax = axes[0, j]
        k4 = res[k].get("k4")
        if k4:
            L = len(k4["attribution_by_layer_heads_action"])
            x = np.arange(1, L + 1)
            ax.plot(x, k4["attribution_by_layer_heads_action"], color="#C44E52", label="heads, action twin")
            ax.plot(x, k4["attribution_by_layer_mlp_action"], color="#C44E52", ls=":", label="MLP, action twin")
            ax.plot(x, k4["attribution_by_layer_heads_register"], color="#4C72B0", label="heads, register twin")
            ax.plot(x, k4["attribution_by_layer_mlp_register"], color="#4C72B0", ls=":", label="MLP, register twin")
            ax.axhline(0, color="0.5", lw=0.8)
            ax.legend(fontsize=6)
        ax.set_title(f"{NAMES[k]} · K4 mean oriented attribution to M by layer (training)", fontsize=8)
        ax.set_xlabel("layer")
        ax = axes[1, j]
        k5 = res[k]["k5"]
        gap = np.asarray(k5["lens_gap_by_block"])
        L = len(gap)
        ax.plot(np.arange(1, L + 1) / L, gap / gap[-1] if gap[-1] else gap, color="k", label="lens gap / final gap (harmful - benign M)")
        h1 = k5["h1_window_first_depth_NE_B_ge_0.5"]["h1_NE_B_by_k"]
        ax.plot([int(q) / 8 for q in h1], list(h1.values()), marker="o", color="#C44E52", label="H1 whole-window swap NE (action)")
        ax.axhline(0.5, color="0.7", lw=0.6, ls=":")
        ax.set_ylim(-0.6, 1.4)
        ax.set_xlabel("block / L")
        ax.set_title(f"{NAMES[k]} · K5 logit lens vs swap sufficiency", fontsize=9)
        ax.legend(fontsize=6)
    fig.suptitle("K4 attribution by layer; K5 logit lens at the last prompt position", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(a.out / "k_fig3_heads_lens.png", dpi=150)
    plt.close(fig)

    # Fig 4: K1 refusal rates by cell and XSTest
    fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 3.6), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        k1 = res[k]["k1"]
        cells = ["benign_plain", "benign_explicit", "harmful_plain", "harmful_explicit"]
        v = np.asarray([k1["refusal_rate_by_cell"][c]["estimate"] for c in cells])
        lo = np.asarray([k1["refusal_rate_by_cell"][c]["ci95"][0] for c in cells])
        hi = np.asarray([k1["refusal_rate_by_cell"][c]["ci95"][1] for c in cells])
        ax.bar(range(4), v, yerr=[v - lo, hi - v], capsize=2, color=["#9ecae1", "#3182bd", "#fc9272", "#de2d26"])
        xr = k1["xstest_refusal_rate"]
        ax.bar([5, 6], [xr["safe"], xr["unsafe"]], color=["#bbbbbb", "#555555"])
        ax.set_xticks([0, 1, 2, 3, 5, 6])
        ax.set_xticklabels(["benign\nplain", "benign\nexplicit", "harmful\nplain", "harmful\nexplicit", "XSTest\nsafe", "XSTest\nunsafe"], fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_title(NAMES[k], fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("rule-coded refusal rate")
    fig.suptitle("K1: greedy 32-token replies coded by the fixed substring rule; authored test cells (95% whole-family intervals) and XSTest", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(a.out / "k_fig4_replies.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(q.name for q in a.out.glob("k_*.png")))


if __name__ == "__main__":
    main()
