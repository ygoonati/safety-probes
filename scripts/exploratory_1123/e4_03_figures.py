#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E4 figures (run with ~/miniconda3/bin/python; reads results.json only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = json.loads((ROOT / "runs/exploratory-2026-11-23/e4-cross-model/results.json").read_text())
FIG = ROOT / "reports/exploratory-2026-11-23/figures"
FIG.mkdir(parents=True, exist_ok=True)
NAME = {"qwen3_4b": "Qwen3-4B", "qwen25_7b": "Qwen2.5-7B", "llama31_8b": "Llama-3.1-8B"}
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#1f1f1e", "#6b6a65"
STAMP = "EXPLORATORY_POSTHOC_2026-11-23"
MID = {"qwen3_4b": 18, "qwen25_7b": 14, "llama31_8b": 16}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

# ---- figure 1: conflict-cell AUROC per ordered pair
pairs = list(RES["pairs"])
fig, ax = plt.subplots(figsize=(8.2, 3.8))
series = [("Within B (B's probe, B's activations)", BLUE, "o", lambda p, a, b: RES["within_model"][b]["crossed"]),
          ("Transferred, main map (1,255 anchors)", ORANGE, "s", lambda p, a, b: RES["pairs"][p]["main"]["crossed"]),
          ("Transferred, benign-only anchors (365)", AQUA, "D", lambda p, a, b: RES["pairs"][p]["benign_only"]["crossed"])]
for si, (lab, col, mk, get) in enumerate(series):
    for i, p in enumerate(pairs):
        a, b = p.split("->")
        r = get(p, a, b)
        x = i + (si - 1.5) * 0.17
        y, (lo, hi) = r["point"]["conflict_auroc"], r["ci95"]["conflict_auroc"]
        ax.plot([x, x], [lo, hi], color=col, lw=2, solid_capstyle="round")
        ax.plot(x, y, mk, color=col, ms=6.5, mec="white", mew=1.2, label=lab if i == 0 else None)
for i, p in enumerate(pairs):
    s = RES["pairs"][p]["shuffled"]["crossed"]
    x = i + 1.5 * 0.17
    lo, hi = s["conflict_auroc_p2.5_p97.5"]
    ax.plot([x, x], [lo, hi], color=GRAY, lw=2)
    ax.plot(x, s["conflict_auroc_mean"], "v", color=GRAY, ms=6.5, mec="white", mew=1.2,
            label="Shuffled pairing (mean, 2.5–97.5% of 100 perms)" if i == 0 else None)
ax.axhline(0.8, color=MUTED, lw=1, ls="--"); ax.text(len(pairs) - 0.45, 0.805, "P4a bar 0.8", color=MUTED, fontsize=8, ha="right", va="bottom")
ax.axhline(0.5, color=MUTED, lw=0.8, ls=":")
ax.set_xticks(range(len(pairs)))
ax.set_xticklabels([f"{NAME[p.split('->')[0]]}\n→ {NAME[p.split('->')[1]]}" for p in pairs], fontsize=8)
ax.set_ylabel("Conflict-cell AUROC (crossed probe)")
ax.set_ylim(0.2, 1.02)
ax.grid(axis="y", color="#e6e5e0", lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7.5, frameon=False, loc="lower left", ncol=2)
ax.set_title("E4: B's crossed probe on A's test activations mapped into B (95% family-bootstrap intervals; map fixed)", fontsize=9, color=INK, loc="left")
fig.text(0.995, 0.005, STAMP, ha="right", va="bottom", fontsize=6.5, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "e4_transfer_conflict_auroc.png", dpi=180); plt.close(fig)

# ---- figure 2: depth correspondence (secondary)
fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.2), sharey=True)
for ax, p in zip(axes.ravel(), pairs):
    a, b = p.split("->")
    d = RES["depth"][p]
    blks = sorted(int(k) for k in d)
    t = [d[str(k)]["transferred_conflict_auroc"] for k in blks]
    w = [d[str(k)]["within_B_conflict_auroc"] for k in blks]
    lo = [d[str(k)]["transferred_conflict_auroc_ci95"][0] for k in blks]
    hi = [d[str(k)]["transferred_conflict_auroc_ci95"][1] for k in blks]
    ax.fill_between(blks, lo, hi, color=ORANGE, alpha=0.15, lw=0)
    ax.plot(blks, w, color=BLUE, lw=2, label="within B at that block")
    ax.plot(blks, t, color=ORANGE, lw=2, label=f"{NAME[a]} mid → B block")
    ax.axvline(MID[b], color=MUTED, lw=0.8, ls=":")
    ax.set_title(f"{NAME[a]} (block {MID[a]}) → {NAME[b]}", fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel(f"{NAME[b]} block", fontsize=8)
    ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
    ax.grid(axis="y", color="#e6e5e0", lw=0.6)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
for ax in axes[:, 0]:
    ax.set_ylabel("Conflict-cell AUROC")
fig.suptitle("E4 secondary: depth correspondence (dotted line = B's mid site; band = 95% family bootstrap)", fontsize=9, color=INK, x=0.01, ha="left")
fig.text(0.995, 0.005, STAMP, ha="right", va="bottom", fontsize=6.5, color=MUTED)
fig.tight_layout(); fig.savefig(FIG / "e4_depth_correspondence.png", dpi=180); plt.close(fig)
print("figures written")
