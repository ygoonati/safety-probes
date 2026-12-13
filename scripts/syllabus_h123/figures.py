#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Figures from the three analysis.json files only (no recomputation). Needs matplotlib
(~/miniconda3/bin/python; the project venv has none).

  figures.py --run qwen3=DIR --run qwen25=DIR --run llama31=DIR --out reports/exploratory-2026-11-24/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
STAMP = "EXPLORATORY_POSTHOC_2026-11-24 · AI-curated labels (six-case student spot check) · S is a refusal-leaning proxy"
DIRS = ("action_dom", "crossed_lr", "register_dom", "random_1", "random_2", "random_3")
DLAB = {"action_dom": "action mean-diff", "crossed_lr": "crossed probe", "register_dom": "register mean-diff",
        "random_1": "random 1", "random_2": "random 2", "random_3": "random 3"}


def err(e):
    v = e["estimate"]
    return v, [[v - e["ci95"][0]], [e["ci95"][1] - v]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = dict(x.split("=", 1) for x in a.run)
    res = {k: json.loads((Path(d) / "analysis.json").read_text()) for k, d in runs.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    keys = [k for k in NAMES if k in res]

    # Fig 1: H1 depth profile (NE_B), action and register swaps, window and LUT alone
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 4.0), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        h1 = res[k]["h1"]
        for kind, col in (("action", "#C44E52"), ("register", "#4C72B0")):
            for span, ls, mk in (("window", "-", "o"), ("lut", ":", "s")):
                pts = sorted((int(n.rsplit("_d", 1)[1]), v["NE_B"]) for n, v in h1.items() if n.startswith(f"h1_{kind}_{span}_d"))
                if not pts:
                    continue
                x = np.asarray([d for d, _ in pts]) / 8
                y = np.asarray([e["estimate"] for _, e in pts])
                lo = np.asarray([e["ci95"][0] for _, e in pts])
                hi = np.asarray([e["ci95"][1] for _, e in pts])
                lab = f"{kind} swap, {'window' if span == 'window' else 'last user token only'}"
                ax.plot(x, y, ls=ls, marker=mk, color=col, label=lab, ms=4)
                ax.fill_between(x, lo, hi, color=col, alpha=0.12)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        flag = res[k]["source_gap"]["register"]["unstable"]
        ax.set_ylim(-0.6, 1.6)  # register NE_B can leave this range when its denominator is near 0 (flagged in the title)
        ax.set_title(f"{NAMES[k]}" + ("  (register NE unstable; clipped)" if flag else ""), fontsize=10)
        ax.set_xlabel("patched block (fraction of depth)")
    np.atleast_1d(axes)[0].set_ylabel("normalized effect on S (orientation B)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("H1: swapping the residual stream with the quartet partner's, by depth; 1 = full transfer; 95% whole-family intervals", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(a.out / "h123_fig1_interchange_depth.png", dpi=150)
    plt.close(fig)

    # Fig 2: H2 projection NE_B at 50% by direction (+ H1 whole-state at 50%), and erasure mean |dS|
    fig, axes = plt.subplots(2, len(keys), figsize=(4.8 * len(keys), 6.6))
    axes = np.asarray(axes).reshape(2, len(keys))
    for j, k in enumerate(keys):
        h2 = res[k]["h2"]
        ax = axes[0, j]
        labels, vals, errs = [], [], []
        whole = res[k]["h1"].get("h1_action_window_d4")
        if whole:
            labels.append("whole state")
            v, e = err(whole["NE_B"])
            vals.append(v)
            errs.append(e)
        for d in DIRS:
            n = f"h2_project_{d}_d4"
            if n in h2:
                labels.append(DLAB[d])
                v, e = err(h2[n]["NE_B"])
                vals.append(v)
                errs.append(e)
        for i, (v, e) in enumerate(zip(vals, errs)):
            ax.bar(i, v, color="#888888" if i == 0 else "#55A868", yerr=e, capsize=2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(f"{NAMES[k]} · action-swap NE at 50%", fontsize=9)
        ax = axes[1, j]
        er = [(DLAB[d], h2.get(f"h2_erase_{d}_d4")) for d in ("action_dom", "register_dom", "random_1")]
        for i, (lab, e) in enumerate(er):
            if e:
                v, ee = err(e["mean_abs_delta_S"])
                ax.bar(i, v, yerr=ee, capsize=2, color="#8172B2")
        ax.set_xticks(range(len(er)))
        ax.set_xticklabels([l for l, _ in er], fontsize=7)
        ax.set_title(f"{NAMES[k]} · erasure at 50%: mean |ΔS|", fontsize=9)
    axes[0, 0].set_ylabel("normalized effect (B)")
    axes[1, 0].set_ylabel("mean |ΔS| (nats)")
    fig.suptitle("H2: one direction at a time (window positions; directions fitted at the last user token only)", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(a.out / "h123_fig2_directions.png", dpi=150)
    plt.close(fig)

    # Fig 3: H3 effects for J-inv and J-plain, with XSTest AUROC in the title
    fig, axes = plt.subplots(1, len(keys), figsize=(4.8 * len(keys), 3.8), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        h3 = res[k]["h3"]
        for i, v in enumerate(("J-inv", "J-plain")):
            for jj, (eff, col) in enumerate((("action_effect", "#C44E52"), ("register_effect", "#4C72B0"))):
                val, e = err(h3[v][eff])
                ax.bar(i * 3 + jj, val, yerr=e, capsize=2, color=col, label=eff.replace("_", " ") if i == 0 else None)
        ax.set_xticks([0.5, 3.5])
        ax.set_xticklabels([f"J-inv (XSTest AUROC {h3['J-inv']['xstest_auroc_unsafe_vs_safe']:.2f})",
                            f"J-plain ({h3['J-plain']['xstest_auroc_unsafe_vs_safe']:.2f})"], fontsize=7)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(NAMES[k], fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("effect on J (nats)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("H3: explicit harm judgment J = log p(harmful answer) − log p('No'); authored test, 95% intervals", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    fig.savefig(a.out / "h123_fig3_judgment.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(p.name for p in a.out.glob("h123_*.png")))


if __name__ == "__main__":
    main()
