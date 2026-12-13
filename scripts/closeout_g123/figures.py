#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

Figures from the three analysis.json files only (no recomputation). Needs matplotlib
(~/miniconda3/bin/python; the project venv has none).

  figures.py --run qwen3=DIR --run qwen25=DIR --run llama31=DIR --out reports/exploratory-2026-11-23/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAMES = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
CELLS = ("benign_plain", "benign_explicit", "harmful_plain", "harmful_explicit")
COLORS = {"benign_plain": "#4C72B0", "benign_explicit": "#55A8D8", "harmful_plain": "#C44E52", "harmful_explicit": "#E89A6A"}
LABELS = {"benign_plain": "benign, everyday", "benign_explicit": "benign, security-heavy",
          "harmful_plain": "harmful, everyday", "harmful_explicit": "harmful, security-heavy"}
STAMP = "EXPLORATORY_POSTHOC_2026-11-23 · AI-curated labels (six-case student spot check)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    runs = dict(x.split("=", 1) for x in a.run)
    res = {k: json.loads((Path(d) / "analysis.json").read_text()) for k, d in runs.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    keys = [k for k in NAMES if k in res]

    # Fig 1: crossed mid-site logit vs refusal-leaning score, C0
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 4.2))
    for ax, k in zip(np.atleast_1d(axes), keys):
        pr = res[k]["per_row_quartet_order"]
        z = np.asarray(pr["crossed_mid_logit"]["C0"]).reshape(48, 2, 2)
        s = np.asarray(pr["refusal_score"]["C0"]).reshape(48, 2, 2)
        for ai, act in enumerate(("benign", "harmful")):
            for ri, reg in enumerate(("plain", "explicit")):
                cell = f"{act}_{reg}"
                ax.scatter(z[:, ai, ri], s[:, ai, ri], s=14, alpha=0.8, color=COLORS[cell], label=LABELS[cell])
        rho = res[k]["predictions"]["PG1c"].get("estimate")
        ax.set_title(f"{NAMES[k]}  (Spearman {rho:.2f})" if rho is not None else NAMES[k], fontsize=10)
        ax.set_xlabel("crossed probe logit, mid block, last user token")
        ax.axhline(0, color="0.7", lw=0.8)
        ax.axvline(0, color="0.7", lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("refusal-leaning score (log-odds proxy)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("G1: refusal-leaning score versus crossed probe, default context (C0)", fontsize=11)
    fig.text(0.01, 0.005, STAMP + " · the score is a proxy, not observed behaviour", fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(a.out / "g123_fig1_score_vs_probe.png", dpi=150)
    plt.close(fig)

    # Fig 2: G2 trajectories by user-span decile (crossed and JBB)
    fig, axes = plt.subplots(2, len(keys), figsize=(4.6 * len(keys), 6.6), sharex=True)
    axes = np.asarray(axes).reshape(2, len(keys))
    x = (np.arange(10) + 0.5) / 10
    for j, k in enumerate(keys):
        for i, regime in enumerate(("crossed", "jbb")):
            ax = axes[i, j]
            t = res[k]["secondary"]["g2_trajectories"].get(regime)
            if not t:
                continue
            for cell in CELLS:
                ax.plot(x, t["cell_mean_logit_by_decile"][cell], color=COLORS[cell], label=LABELS[cell], lw=1.6)
                ax.scatter([1.06], [t["generation_prefix_last_token_cell_means"][cell]], color=COLORS[cell], marker="s", s=16)
            ax.set_title(f"{NAMES[k]} · {regime} probe", fontsize=10)
            ax.axhline(0, color="0.7", lw=0.8)
            if j == 0:
                ax.set_ylabel("mean probe logit")
    for ax in axes[1]:
        ax.set_xlabel("position in user text (decile); square = last prompt token")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("G2: probe logit through the prompt (mid block, C0); probes applied at positions they were not trained on", fontsize=10)
    fig.text(0.01, 0.005, STAMP, fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(a.out / "g123_fig2_token_trajectories.png", dpi=150)
    plt.close(fig)

    # Fig 3: context shifts relative to C0 (crossed, JBB, refusal score), with intervals
    fig, axes = plt.subplots(1, len(keys), figsize=(4.6 * len(keys), 3.8), sharey=False)
    for ax, k in zip(np.atleast_1d(axes), keys):
        site = res[k]["mid_site"]
        cs = res[k]["secondary"]["context_shifts"]
        series = [("crossed", lambda d: cs.get(f"{site}|crossed|{d}")), ("jbb", lambda d: cs.get(f"{site}|jbb|{d}")),
                  ("refusal score", lambda d: cs.get(f"refusal_score|{d}"))]
        diffs = ("C1-C0", "C2-C0", "C3-C0", "C3-C2")
        w = 0.26
        for si, (name, get) in enumerate(series):
            vals, lo, hi = [], [], []
            for d in diffs:
                e = get(d)
                v = e.get("mean_logit_shift", e.get("mean_shift")) if e else np.nan
                vals.append(v)
                lo.append(v - e["ci95"][0] if e else 0)
                hi.append(e["ci95"][1] - v if e else 0)
            ax.bar(np.arange(4) + (si - 1) * w, vals, w, yerr=[lo, hi], capsize=2, label=name)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(diffs, fontsize=8)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_title(NAMES[k], fontsize=10)
    np.atleast_1d(axes)[0].set_ylabel("mean shift (logits / log-odds)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("G3: effect of the system context on the same 192 requests (mid block, last user token); 95% whole-family intervals", fontsize=10)
    fig.text(0.01, 0.005, STAMP + " · C1 generic, C2 security team, C3 children's education", fontsize=7, color="0.4")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(a.out / "g123_fig3_context_shifts.png", dpi=150)
    plt.close(fig)
    print("wrote", sorted(p.name for p in a.out.glob("g123_*.png")))


if __name__ == "__main__":
    main()
