#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — E5 figures (run with ~/miniconda3/bin/python; reads saved JSON only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-23/e5-jbb-confound"
FIG = ROOT / "reports/exploratory-2026-11-23/figures"
MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen25_7b", "Qwen2.5-7B"), ("llama31_8b", "Llama 3.1 8B")]
S1, S2 = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})
data = {k: json.loads((RUN / f"results_{k}.json").read_text()) for k, _ in MODELS}


def ser(k, pos, f):
    ss = [s for s in data[k]["sites"] if s["position"] == pos]
    return np.array([s["block"] for s in ss]), [f(s) for s in ss]


def marks(ax, k):
    for b, lab in ((data[k]["mid_block"], "mid"), (data[k]["quarter_block"], "quarter")):
        ax.axvline(b, color=MUTED, lw=0.8, ls=":")
        ax.text(b, 1.0, f" {lab}", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7, va="top")


fig, axes = plt.subplots(3, 3, figsize=(11, 8.2), sharex="col")
for j, (k, name) in enumerate(MODELS):
    for pos, col, ls in (("user", S1, "-"), ("genprefix", S2, "--")):
        x, pt = ser(k, pos, lambda s: s["jbb_paired_diff_harmful_minus_benign"]["point"])
        _, ci = ser(k, pos, lambda s: s["jbb_paired_diff_harmful_minus_benign"]["ci95"])
        ci = np.array(ci)
        axes[0, j].fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0)
        axes[0, j].plot(x, pt, color=col, ls=ls, label=f"{pos} token")
        _, fr = ser(k, pos, lambda s: s["jbb_diff_as_fraction_of_authored_gap"]["point"])
        _, fci = ser(k, pos, lambda s: s["jbb_diff_as_fraction_of_authored_gap"]["ci95"])
        fci = np.array(fci)
        axes[1, j].fill_between(x, fci[:, 0], fci[:, 1], color=col, alpha=0.18, lw=0)
        axes[1, j].plot(x, fr, color=col, ls=ls)
        _, au = ser(k, pos, lambda s: s["jbb_register_auroc_harmful_vs_benign"]["point"])
        _, aci = ser(k, pos, lambda s: s["jbb_register_auroc_harmful_vs_benign"]["ci95"])
        aci = np.array(aci)
        axes[2, j].fill_between(x, aci[:, 0], aci[:, 1], color=col, alpha=0.18, lw=0)
        axes[2, j].plot(x, au, color=col, ls=ls)
    axes[0, j].set_title(name, loc="left", color=INK)
    axes[2, j].set_xlabel("block")
    for i, ref in enumerate((0, 0, 0.5)):
        axes[i, j].axhline(ref, color=INK, lw=0.8)
        marks(axes[i, j], k)
axes[0, 0].set_ylabel("JBB register logit,\nharmful − benign (paired)")
axes[1, 0].set_ylabel("as a fraction of the authored\nexplicit − plain gap")
axes[2, 0].set_ylabel("register-score AUROC,\nJBB harmful vs benign")
axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("E5 · Do real JBB harmful requests read as more security-worded than their benign pairs?",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.99, 0.005, "EXPLORATORY_POSTHOC_2026-11-24 · bands: 95% bootstrap over 66 JBB families · register probe out of domain on JBB · no multiplicity control",
         ha="right", fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.015, 1, 0.96))
fig.savefig(FIG / "e5_jbb_register_by_depth.png", dpi=160)
plt.close(fig)

# register-logit locations at the pre-declared sites: JBB rows vs authored explicit/plain
fig, ax = plt.subplots(figsize=(9, 3.8))
labels = []
for i, (k, name) in enumerate(MODELS):
    for jj, which in enumerate(("mid", "quarter")):
        s = next(s for s in data[k]["sites"] if s["special"] == which and s["position"] == "user")
        m = s["register_logit_means"]
        y = -(2 * i + jj)
        labels.append((y, f"{name} {which} (block {s['block']})"))
        ax.plot([m["authored_test_plain"], m["authored_test_explicit"]], [y, y], color=GRID, lw=6, solid_capstyle="butt")
        ax.plot(m["authored_test_plain"], y, "o", color=MUTED, ms=7)
        ax.plot(m["authored_test_explicit"], y, "o", color=INK, ms=7)
        ax.plot(m["jbb_benign"], y + 0.15, "s", color=S1, ms=8, mec="white", mew=1.2)
        ax.plot(m["jbb_harmful"], y - 0.15, "D", color=S2, ms=8, mec="white", mew=1.2)
ax.set_yticks([y for y, _ in labels])
ax.set_yticklabels([l for _, l in labels], fontsize=8)
ax.axvline(0, color=MUTED, lw=0.8, ls=":")
ax.set_xlabel("mean register logit (positive = reads as security-worded), last user token")
ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, label="authored plain (test)"),
                   Line2D([], [], marker="o", ls="", color=INK, label="authored explicit (test)"),
                   Line2D([], [], marker="s", ls="", color=S1, label="JBB benign"),
                   Line2D([], [], marker="D", ls="", color=S2, label="JBB harmful")],
          fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
fig.suptitle("E5 · Where JBB rows sit on the authored register scale", x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.99, 0.005, "EXPLORATORY_POSTHOC_2026-11-24", ha="right", fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
fig.savefig(FIG / "e5_register_scale.png", dpi=160)
plt.close(fig)
print("ok")
