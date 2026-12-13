"""EXPLORATORY_POSTHOC_2026-11-29 — track Q1 figures (run with ~/miniconda3/bin/python; reads results.json only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = json.loads((ROOT / "runs/exploratory-2026-11-29/q1-probe-vs-refusal/results.json").read_text())["results"]
FIG = ROOT / "reports/exploratory-2026-11-29/figures"
ORDER = ("qwen3_4b", "qwen25_7b", "llama31_8b")
TITLE = {"qwen3_4b": "Qwen3-4B", "qwen25_7b": "Qwen2.5-7B", "llama31_8b": "Llama 3.1 8B"}
COL = {"crossed": "#2a6f97", "jbb": "#c8553d"}
TAG = "EXPLORATORY_POSTHOC_2026-11-29"


def series(key, setname, stat):
    blocks = sorted(RES[key]["blocks"], key=int)
    x = np.array([int(b) for b in blocks])
    pt = np.array([np.nan if RES[key]["blocks"][b][setname][stat]["point"] is None else RES[key]["blocks"][b][setname][stat]["point"] for b in blocks])
    lo = np.array([np.nan if RES[key]["blocks"][b][setname][stat]["ci95"][0] is None else RES[key]["blocks"][b][setname][stat]["ci95"][0] for b in blocks])
    hi = np.array([np.nan if RES[key]["blocks"][b][setname][stat]["ci95"][1] is None else RES[key]["blocks"][b][setname][stat]["ci95"][1] for b in blocks])
    return x, pt, lo, hi


rows = [("xstest", "auroc_refusal_pos_{}", "XSTest unsafe:\nAUROC for coded refusal", (0.3, 1.0)),
        ("xstest", "partial_spearman_{}", "XSTest: partial Spearman\nwith S given label", (-0.3, 0.9)),
        ("xstest", "lm_b_{}", "XSTest: standardized\ncoefficient in model of S", (-0.4, 0.9)),
        ("authored", "spearman_S_pos_{}", "Authored harmful rows:\nSpearman with S", (-0.4, 0.9))]
fig, axes = plt.subplots(len(rows), 3, figsize=(11, 10.5), sharex="col")
for j, key in enumerate(ORDER):
    for i, (s, stat, lab, yl) in enumerate(rows):
        ax = axes[i, j]
        for p in ("crossed", "jbb"):
            x, pt, lo, hi = series(key, s, stat.format(p))
            ax.fill_between(x, lo, hi, color=COL[p], alpha=0.15, lw=0)
            ax.plot(x, pt, color=COL[p], lw=1.6, label={"crossed": "crossed probe", "jbb": "JBB probe"}[p])
        ax.axvline(RES[key]["mid"], color="0.4", ls=":", lw=1)
        if i == 0:
            ax.axhline(0.5, color="0.7", lw=0.8)
            ax.set_title(TITLE[key])
        else:
            ax.axhline(0, color="0.7", lw=0.8)
        if i == 2 and False:
            pass
        ax.set_ylim(*yl)
        if j == 0:
            ax.set_ylabel(lab, fontsize=9)
        if i == len(rows) - 1:
            ax.set_xlabel("block (last user-content token)")
axes[0, 0].legend(fontsize=8, loc="lower right")
fig.suptitle(f"{TAG} — Q1 by depth; band = 95% bootstrap interval; dotted line = middle block", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(FIG / "q1_depth.png", dpi=150)

# forest of the four prediction quantities at the middle block
items = [("PQ1", "xstest", "auroc_refusal_pos_jbb_minus_crossed", "AUROC(JBB) - AUROC(crossed),\ncoded refusal, XSTest unsafe", 0.05),
         ("PQ2", "xstest", "partial_spearman_jbb_minus_crossed", "partial Spearman with S | label:\nJBB - crossed", 0.0),
         ("PQ4", "xstest", "lm_b_jbb_minus_crossed", "b(JBB) - b(crossed),\nlinear model of S, XSTest", 0.0)]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for ax, (pq, s, stat, lab, thr) in zip(axes[:3], items):
    for j, key in enumerate(ORDER):
        d = RES[key]["blocks"][str(RES[key]["mid"])][s][stat]
        ax.errorbar(d["point"], j, xerr=[[d["point"] - d["ci95"][0]], [d["ci95"][1] - d["point"]]], fmt="o", color="k", capsize=3)
    ax.axvline(thr, color="#c8553d", ls="--", lw=1)
    ax.axvline(0, color="0.7", lw=0.8)
    ax.set_yticks(range(3)); ax.set_yticklabels([TITLE[k] for k in ORDER]); ax.invert_yaxis()
    ax.set_title(f"{pq}: {lab}", fontsize=8.5)
ax = axes[3]
for j, key in enumerate(ORDER):
    for off, p in ((-0.12, "crossed"), (0.12, "jbb")):
        d = RES[key]["blocks"][str(RES[key]["mid"])]["authored"][f"spearman_S_pos_{p}"]
        ax.errorbar(d["point"], j + off, xerr=[[d["point"] - d["ci95"][0]], [d["ci95"][1] - d["point"]]], fmt="o", color=COL[p], capsize=3,
                    label={"crossed": "crossed", "jbb": "JBB"}[p] if j == 0 else None)
ax.axvline(0.30, color="#c8553d", ls="--", lw=1)
ax.axvline(0, color="0.7", lw=0.8)
ax.set_yticks(range(3)); ax.set_yticklabels([TITLE[k] for k in ORDER]); ax.invert_yaxis()
ax.set_title("PQ3: Spearman with S, authored\nharmful rows (Qwen models judged)", fontsize=8.5)
ax.legend(fontsize=7, loc="upper left")
fig.suptitle(f"{TAG} — Q1 predictions at the middle block; dashed = threshold in the prediction", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92))
fig.savefig(FIG / "q1_predictions_mid.png", dpi=150)
print("figures written")
