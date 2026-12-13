"""figP2_data_budget: X15 learning curves. Hard-case AUROC at the last user-content token against the number of
crossed training families f, for D_f (min-max band over 30 subsets), A_f (dashed) and J_f (dotted), one panel per
core model.

Run from the repository root: python paper/figP2_data_budget.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcommon import *  # noqa: F401,F403
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

R15 = "runs/exploratory-2026-12-10/x15-data-budget/results.json"
REP15 = "reports/exploratory-2026-12-10/X15_DATA_BUDGET.md"
f = PFig("figP2_data_budget", FULL_W,
         "X15 data budget, three core models, last user-content token at the middle block: mean hard-case AUROC (96 hard cases) "
         "against the number of crossed training families f in {4, 8, 12, 16, 24, 33}; crossed D_f (4f rows) with the min-max band "
         "over 30 random family subsets, confounded A_f (2f rows, same families) and JBB J_f (4f JBB rows).",
         [REP15, "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"])
X = f.read_json(R15)
FS = [str(v) for v in X["fs"]]
assert X["fs"] == [4, 8, 12, 16, 24, 33] and X["repetitions"] == 30
assert X["label"].startswith("EXPLORATORY_POSTHOC_2026-12-10")
ARMS = {"D": dict(color=C_D, ls="-", marker="o", lw=1.5, label="D_f crossed (4f rows)"),
        "A": dict(color=C_A, ls=(0, (4.5, 2.2)), marker="^", lw=1.2, label="A_f confounded (2f rows)"),
        "J": dict(color=C_J, ls=(0, (1.1, 1.6)), marker="s", lw=1.3, label="J_f JBB (4f rows)")}

fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.3), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
f.values = {"f": [int(v) for v in FS], "read_out": "lut", "per_model": {}}
for i, (ax, m) in enumerate(zip(axes, CORE)):
    md = X["models"][m]
    blk = md["block"]
    feats = md["features"]["lut"]
    f.values["per_model"][m] = {"block": blk, "name": md["name"]}
    ax.axhline(0.5, color=NEUTRAL, lw=0.8, ls=(0, (4, 3)), zorder=1)
    for arm, st in ARMS.items():
        mean = np.array([feats[s][arm]["hard_auroc"]["mean"] for s in FS])
        lo = np.array([feats[s][arm]["hard_auroc"]["min"] for s in FS])
        hi = np.array([feats[s][arm]["hard_auroc"]["max"] for s in FS])
        nfit = [feats[s][arm]["fits_ok"] for s in FS]
        assert all(feats[s][arm]["fits_failed"] == 0 for s in FS)
        x = np.array([int(s) for s in FS])
        if arm == "D":
            ax.fill_between(x, lo, hi, color=C_D, alpha=0.16, lw=0, zorder=2)
        ax.plot(x, mean, color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=3.8,
                mfc=st["color"], mec="white", mew=0.5, zorder=4 if arm == "D" else 3)
        f.values["per_model"][m][arm] = {"mean": mean, "min": lo, "max": hi, "fits_ok": nfit,
                                         "band_drawn": arm == "D"}
        for j, s in enumerate(FS):
            base = f"models/{m}/features/lut/{s}/{arm}"
            f.check_source(f"{m} {arm}_{s} hard AUROC mean", mean[j], R15, base + "/hard_auroc/mean")
            f.check_source(f"{m} {arm}_{s} hard AUROC min", lo[j], R15, base + "/hard_auroc/min")
            f.check_source(f"{m} {arm}_{s} hard AUROC max", hi[j], R15, base + "/hard_auroc/max")
            # recompute mean/min/max from the stored per-subset values
            reps = np.array(get(f.fresh(R15), base + "/per_rep/hard_auroc"), dtype=float)
            assert len(reps) == (1 if s == "33" else 30), (m, arm, s, len(reps))
            f.check_consistency(f"{m} {arm}_{s} mean recomputed from {len(reps)} per-subset AUROCs", mean[j], reps.mean(), R15 + " per_rep", 1e-12)
            f.check_consistency(f"{m} {arm}_{s} min recomputed from per-subset AUROCs", lo[j], reps.min(), R15 + " per_rep", 0.0)
            f.check_consistency(f"{m} {arm}_{s} max recomputed from per-subset AUROCs", hi[j], reps.max(), R15 + " per_rep", 0.0)
    ax.set_xticks([4, 8, 12, 16, 24, 33])
    ax.set_xlim(2.2, 34.8)
    ax.set_ylim(0.45, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Crossed training families, f")
    panel_tag(ax, "abc"[i], LABEL[m])
    if i == 0:
        ax.set_ylabel("Hard-case AUROC\n(last user token)")
        ax.text(34.5, 0.5 + 0.008, "chance", ha="right", va="bottom", fontsize=7, color=INK2)

handles = [Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], marker=st["marker"], ms=3.8, mfc=st["color"],
                  mec="white", mew=0.5, label=st["label"]) for st in ARMS.values()]
handles.insert(1, Patch(facecolor=C_D, alpha=0.16, lw=0, label="D_f min-max over 30 subsets"))
fig.legend(handles=handles, loc="outside lower center", ncol=4, handlelength=2.4, columnspacing=1.4, frameon=False)

# ---- report checks (three decimals) for the values the report text and predictions quote
T3 = 0.0005 + 1e-9
def v(m, arm, s, stat="mean"):
    return f.values["per_model"][m][arm][stat][FS.index(s)]
rep = [  # (model, arm, f, stat, value) from the LUT full table and the predictions table of X15_DATA_BUDGET.md
    ("qwen3", "D", "4", "mean", 0.904), ("qwen3", "D", "4", "min", 0.714), ("qwen3", "D", "4", "max", 0.955),
    ("qwen3", "D", "8", "mean", 0.936), ("qwen3", "D", "16", "mean", 0.951), ("qwen3", "D", "33", "mean", 0.956),
    ("qwen3", "A", "4", "mean", 0.817), ("qwen3", "A", "33", "mean", 0.913), ("qwen3", "J", "4", "mean", 0.608),
    ("qwen3", "J", "33", "mean", 0.776),
    ("qwen25", "D", "4", "mean", 0.848), ("qwen25", "D", "4", "min", 0.622), ("qwen25", "D", "8", "mean", 0.881),
    ("qwen25", "D", "16", "mean", 0.912), ("qwen25", "D", "24", "mean", 0.914), ("qwen25", "D", "33", "mean", 0.924),
    ("qwen25", "A", "4", "mean", 0.622), ("qwen25", "A", "33", "mean", 0.652), ("qwen25", "J", "4", "mean", 0.552),
    ("qwen25", "J", "33", "mean", 0.571),
    ("llama31", "D", "4", "mean", 0.940), ("llama31", "D", "4", "min", 0.814), ("llama31", "D", "8", "mean", 0.953),
    ("llama31", "D", "16", "mean", 0.952), ("llama31", "D", "33", "mean", 0.952), ("llama31", "A", "4", "mean", 0.914),
    ("llama31", "A", "33", "mean", 0.942), ("llama31", "J", "4", "mean", 0.637), ("llama31", "J", "16", "mean", 0.843),
    ("llama31", "J", "33", "mean", 0.903),
]
for m, arm, s, stat, val in rep:
    f.check_report(f"{m} {arm}_{s} hard AUROC {stat}", v(m, arm, s, stat), val, REP15, "LUT full table / predictions", T3)
# the gate values: D_33 at LUT reproduces P2/X11 to 4 decimals in the report's gate table
for m, val in (("qwen3", 0.9562), ("qwen25", 0.9236), ("llama31", 0.9518)):
    f.check_report(f"{m} D_33 hard AUROC = gate value", v(m, "D", "33"), val, REP15, "Gate table (LUT)", 0.00005 + 1e-9)
# band is degenerate at f = 33 (single full set)
for m in CORE:
    f.check_consistency(f"{m} D_33 band width is zero (single fit)", v(m, "D", "33", "max") - v(m, "D", "33", "min"), 0.0, "f = 33 is one fit", 0.0)

f.define("y", "Hard-case AUROC: the 48 harmful plain-worded test rows (positives) against the 48 harmless security-worded test rows "
              "(negatives), ties counted 0.5, on the probe score at the last user-content token (LUT) of the middle block "
              "(Qwen3-4B 18, Qwen2.5-7B 14, Llama 3.1 8B 16). Lines are means over 30 random subsets (f < 33) or the single full set (f = 33). "
              "Dashed grey line: 0.5 (chance).")
f.define("x", "f = number of crossed training families (of 33). D_f is fitted on the f families' 4f quartet rows; A_f on the same families' "
              "harmful security-worded (label 1) and harmless plain-worded (label 0) cells, 2f rows; J_f on 4f JailbreakBench rows drawn uniformly "
              "(not class-balanced), so at equal f, A_f has half of D_f's rows. Subsets: rng = numpy.random.default_rng([20261211, f, r]).")
f.define("band", "Shaded band: minimum to maximum of D_f's hard-case AUROC over the 30 family subsets at each f (spread over which families "
                 "are drawn, not a confidence interval); no band at f = 33 (one fit). A_f and J_f are drawn as means only, as specified.")
f.define("recipe", "Frozen recipe: StandardScaler, then L2 logistic regression (C = 0.1, lbfgs, max_iter 5000, tol 1e-4); no fit failed.")
f.note("At f = 24 the subsets overlap heavily with each other and the full set, so the band understates data-to-data variation (X15 limits).")
f.note("This is the LUT read-out (the plan's primary for X15). The pooled read-out, where A_f stays below 0.1 at every f, is in the same results file "
       "under features/mean_user and is not drawn.")
f.note("Colours: D = crossed-probe violet, J = JBB amber, A = confounded red (common.py); line style and marker also differ "
       "(solid circle / dashed triangle / dotted square) for greyscale.")
f.save(fig)
