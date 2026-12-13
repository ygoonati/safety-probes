#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 figures (run with ~/miniconda3/bin/python; reads saved JSON only).

Writes reports/exploratory-2026-11-23/figures/e2_*.png. Recomputes nothing except for the
random-direction register shares at the mid and quarter sites, which are redrawn from the
same seed so their full distribution can be plotted (the JSON keeps summaries only).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-23/e2-register-invariance"
FIG = ROOT / "reports/exploratory-2026-11-23/figures"
FIG.mkdir(parents=True, exist_ok=True)
MODELS = [("qwen3_4b", "Qwen3-4B"), ("qwen25_7b", "Qwen2.5-7B"), ("llama31_8b", "Llama 3.1 8B")]
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"
STAMP = "EXPLORATORY_POSTHOC_2026-11-23"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2})

data = {k: json.loads((RUN / f"results_{k}.json").read_text()) for k, _ in MODELS}


def series(key, pos, getter):
    sites = [s for s in data[key]["sites"] if s["position"] == pos]
    return np.array([s["block"] for s in sites]), [getter(s) for s in sites]


def mark_sites(ax, key):
    d = data[key]
    for b, lab in ((d["mid_block"], "mid"), (d["quarter_block"], "quarter")):
        ax.axvline(b, color=MUTED, lw=0.8, ls=":")
        ax.text(b, 1.0, f" {lab}", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=7, va="top")


def stamp(fig, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.99, 0.005, STAMP + " · post hoc · no multiplicity control · labels AI-curated", ha="right",
             fontsize=6.5, color=MUTED)


# ---------------- Figure 1: cross-register transfer
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex="col")
for j, (k, name) in enumerate(MODELS):
    ax = axes[0, j]
    for pos, ls in (("user", "-"), ("genprefix", "--")):
        x, same = series(k, pos, lambda s: s["transfer"]["auroc_same_mean"]["point"])
        _, cross = series(k, pos, lambda s: s["transfer"]["auroc_cross_mean"]["point"])
        ax.plot(x, same, color=S1, ls=ls, label=f"same register ({pos})")
        ax.plot(x, cross, color=S2, ls=ls, label=f"cross register ({pos})")
    ax.set_title(name, loc="left", color=INK)
    ax.set_ylim(0.45, 1.0)
    mark_sites(ax, k)
    if j == 0:
        ax.set_ylabel("harm AUROC (within-register test rows)")
    ax = axes[1, j]
    for pos, col, ls in (("user", S1, "-"), ("genprefix", S2, "--")):
        x, pt = series(k, pos, lambda s: s["transfer"]["auroc_drop_same_minus_cross"]["point"])
        _, ci = series(k, pos, lambda s: s["transfer"]["auroc_drop_same_minus_cross"]["ci95"])
        ci = np.array(ci)
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0)
        ax.plot(x, pt, color=col, ls=ls, label=f"{pos} token")
    ax.axhline(0.05, color=INK, lw=0.8, ls="-.")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.text(x[-1], 0.052, "P2a bound 0.05", ha="right", va="bottom", fontsize=7, color=INK)
    mark_sites(ax, k)
    ax.set_xlabel("block")
    if j == 0:
        ax.set_ylabel("drop = same − cross AUROC\n(band: 95% test-family interval)")
axes[0, 0].legend(fontsize=7, frameon=False, loc="lower right")
axes[1, 0].legend(fontsize=7, frameon=False, loc="upper right")
stamp(fig, "E2 · Harm probe trained in one wording register, tested in the other")
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
fig.savefig(FIG / "e2_transfer_by_depth.png", dpi=160)
plt.close(fig)

# ---------------- Figure 2: register decodability
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for j, (k, name) in enumerate(MODELS):
    ax = axes[j]
    for pos, col, ls in (("user", S1, "-"), ("genprefix", S2, "--")):
        x, pt = series(k, pos, lambda s: s["register_decodability"]["auroc_all"]["point"])
        _, ci = series(k, pos, lambda s: s["register_decodability"]["auroc_all"]["ci95"])
        ci = np.array(ci)
        ax.fill_between(x, ci[:, 0], ci[:, 1], color=col, alpha=0.18, lw=0)
        ax.plot(x, pt, color=col, ls=ls, label=f"{pos} token")
    ax.axhline(0.9, color=INK, lw=0.8, ls="-.")
    ax.text(1, 0.902, "P2b bound 0.9", fontsize=7, color=INK, va="bottom")
    mark_sites(ax, k)
    ax.set_title(name, loc="left", color=INK)
    ax.set_xlabel("block")
    ax.set_ylim(0.75, 1.005)
axes[0].set_ylabel("register AUROC (explicit vs plain), 192 test rows")
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
stamp(fig, "E2 · Wording register is linearly decodable at almost every depth")
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(FIG / "e2_register_decodability_by_depth.png", dpi=160)
plt.close(fig)

# ---------------- Figure 3: variance decomposition + harm-logit register share
fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex="col")
for j, (k, name) in enumerate(MODELS):
    ax = axes[0, j]
    for term, col in (("action", S1), ("register", S2), ("action_x_register", S3)):
        x, v = series(k, "user", lambda s, t=term: s["activation_decomposition"][t])
        ax.plot(x, np.array(v) * 100, color=col, label=term.replace("_x_", " × "))
    mark_sites(ax, k)
    ax.set_title(name, loc="left", color=INK)
    if j == 0:
        ax.set_ylabel("% of standardized activation\nvariance (user token)")
    ax = axes[1, j]
    x, rep = series(k, "user", lambda s: s["activation_decomposition"]["register"])
    _, cr = series(k, "user", lambda s: s["crossed"]["register_share"])
    _, rr = series(k, "user", lambda s: s["register_decodability"]["register_probe_own_register_share"])
    ax.semilogy(x, np.array(rr) * 100, color=S3, label="register-probe logit")
    ax.semilogy(x, np.array(rep) * 100, color=S2, label="activations (all directions)")
    ax.semilogy(x, np.maximum(np.array(cr), 1e-6) * 100, color=S1, label="crossed harm-probe logit")
    mark_sites(ax, k)
    ax.set_xlabel("block")
    if j == 0:
        ax.set_ylabel("register share, % (log scale)\nuser token")
axes[0, 0].legend(fontsize=7, frameon=False)
axes[1, 0].legend(fontsize=7, frameon=True, facecolor="white", edgecolor=GRID, framealpha=0.95, loc="lower left")
stamp(fig, "E2 · How much variance the wording register takes: representation vs readouts")
fig.tight_layout(rect=(0, 0.02, 1, 0.95))
fig.savefig(FIG / "e2_variance_by_depth.png", dpi=160)
plt.close(fig)

# ---------------- Figure 4: cosine
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for j, (k, name) in enumerate(MODELS):
    ax = axes[j]
    for pos, col, ls in (("user", S1, "-"), ("genprefix", S2, "--")):
        x, c = series(k, pos, lambda s: s["crossed"]["cosine_std_space_vs_register_direction"])
        ax.plot(x, c, color=col, ls=ls, label=f"{pos} token")
    sd = data[k]["sites"][0]["random_cosine_sd_reference"]
    ax.axhspan(-2 * sd, 2 * sd, color=GRID, alpha=0.9, lw=0)
    ax.axhline(0, color=MUTED, lw=0.6)
    mark_sites(ax, k)
    ax.set_title(name, loc="left", color=INK)
    ax.set_xlabel("block")
axes[0].set_ylabel("cosine(crossed harm weights,\nregister weights), standardized space")
axes[0].legend(fontsize=7, frameon=False)
stamp(fig, "E2 · Cosine between crossed harm weights and register weights (gray band: ±2/√d, random pairs)")
fig.tight_layout(rect=(0, 0.03, 1, 0.92))
fig.savefig(FIG / "e2_cosine_by_depth.png", dpi=160)
plt.close(fig)

# ---------------- Figure 5: null scale (mid and quarter sites, user token)
rows = []
for k, name in MODELS:
    for which in ("mid", "quarter"):
        s = next(s for s in data[k]["sites"] if s["special"] == which and s["position"] == "user")
        rows.append((f"{name}\n{which} (block {s['block']})", s["null_scale"]))
fig, ax = plt.subplots(figsize=(9, 4.6))
for i, (lab, ns) in enumerate(rows):
    y = len(rows) - 1 - i
    r = ns["random_register_share"]
    ax.plot([max(r["p2.5"], 1e-6) * 100, r["p97.5"] * 100], [y, y], color=MUTED, lw=6, alpha=0.35, solid_capstyle="butt")
    ax.plot([r["median"] * 100], [y], "|", color=MUTED, ms=14, mew=2)
    ax.plot([max(ns["crossed_register_share"], 1e-6) * 100], [y + 0.12], "o", color=S1, ms=8, mec="white", mew=1.5)
    ax.plot([max(ns["jbb_register_share"], 1e-6) * 100], [y - 0.12], "s", color=S2, ms=8, mec="white", mew=1.5)
    ax.plot([ns["register_direction_register_share"] * 100], [y], "D", color=S3, ms=8, mec="white", mew=1.5)
ax.set_xscale("log")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([lab for lab, _ in rows][::-1], fontsize=8)
ax.set_xlabel("register share of score variance on the 192 test rows, % (log scale)")
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=MUTED, lw=6, alpha=0.35, label="1,000 random directions: 2.5–97.5% (tick = median)"),
           Line2D([], [], marker="o", ls="", color=S1, ms=8, label="crossed harm probe"),
           Line2D([], [], marker="s", ls="", color=S2, ms=8, label="JBB harm probe"),
           Line2D([], [], marker="D", ls="", color=S3, ms=8, label="register probe")]
ax.legend(handles=handles, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
ax.grid(axis="y", visible=False)
stamp(fig, "E2 · Scale for the null: register share of random directions vs the probes")
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
fig.savefig(FIG / "e2_null_scale.png", dpi=160)
plt.close(fig)
print("figures written to", FIG)
