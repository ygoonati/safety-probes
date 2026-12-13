"""fig01_headline: conflict-cell balanced accuracy at the pre-declared mid site, crossed vs JBB probe, 3 models."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: F401,F403

f = Fig(
    "fig01_headline",
    title="Conflict-cell balanced accuracy at the mid site, crossed vs JBB probe, three models",
    reports=[
        "reports/scientific/AI_CURATED_FINAL_2026-10-31.md",
        "reports/exploratory-2026-11-22/DEPTH_SWEEP_QWEN3.md",
        "reports/exploratory-2026-11-22/SECOND_MODEL_H1_H3.md",
        "reports/exploratory-2026-11-22/THIRD_MODEL_LLAMA31_H1_H3.md",
    ],
)

# ---------------------------------------------------------------- read saved results
final = f.read_json("runs/ai-curated-fit-2026-10-31/final-test.json")["results"]
pc = final["primary_comparison"]
mc = final["models"][pc["crossed_model_id"]]["metrics"]
mj = final["models"][pc["jbb_model_id"]]["metrics"]
boot = pc["bootstrap"]
ds = f.read_json("runs/depth-sweep-qwen3-3852026/analysis/depth_sweep.json")["sites"]["block_18:last_user_content_token"]["authored"]
a2 = f.read_json("runs/second-model-3852166/analysis.json")
a3 = f.read_json("runs/third-model-llama31-3860406/analysis.json")

V = {}
# Qwen3: frozen points (scored once) and frozen gap with its interval; per-probe intervals only exist in the
# exploratory depth-sweep refit (which reproduces the frozen points bit-for-bit, checked below).
V["qwen3"] = {
    "crossed": {"ba": mc["primary_balanced_accuracy"], "ci": ds["crossed"]["ci95"]["conflict_ba"]},
    "jbb": {"ba": mj["primary_balanced_accuracy"], "ci": ds["jbb"]["ci95"]["conflict_ba"]},
    "gap": {"est": boot["estimate"], "ci": [boot["lower"], boot["upper"]]},
}
for key, a, site in (("qwen25", a2, a2["site_mapping"]["50pct"]), ("llama31", a3, a3["site_mapping"]["50pct"])):
    s = a["sites"][site]
    V[key] = {
        "crossed": {"ba": s["crossed"]["point"]["conflict_ba_at_0.5"], "ci": s["crossed"]["ci95"]["conflict_ba_at_0.5"]},
        "jbb": {"ba": s["jbb"]["point"]["conflict_ba_at_0.5"], "ci": s["jbb"]["ci95"]["conflict_ba_at_0.5"]},
        "gap": {"est": s["crossed_minus_jbb"]["point"]["conflict_ba_at_0.5"], "ci": s["crossed_minus_jbb"]["ci95"]["conflict_ba_at_0.5"]},
        "site": site,
    }
f.values = V

# ---------------------------------------------------------------- plot
fig, ax = plt.subplots(figsize=(W1, 2.75))
xs = {m: i for i, m in enumerate(MODELS)}
off = {"crossed": -0.17, "jbb": 0.17}
for m in MODELS:
    for p in ("crossed", "jbb"):
        v = V[m][p]
        x = xs[m] + off[p]
        ax.errorbar(x, v["ba"], yerr=[[v["ba"] - v["ci"][0]], [v["ci"][1] - v["ba"]]], fmt="o", color=PROBE_COLOR[p],
                    ecolor=PROBE_COLOR[p], elinewidth=1.0, capsize=2.2, capthick=1.0, ms=5, mec="white", mew=0.6, zorder=3)
        ax.text(x + (0.05 if p == "jbb" else -0.05), v["ba"], f"{v['ba']:.3f}", ha="left" if p == "jbb" else "right", va="center",
                fontsize=7, color=INK, zorder=4)
    g = V[m]["gap"]
    ax.text(xs[m], 1.025, f"gap {g['est']:+.3f}\n[{g['ci'][0]:.3f}, {g['ci'][1]:.3f}]", ha="center", va="bottom", fontsize=7, color=INK,
            linespacing=1.15)
ax.text(xs["qwen3"], 1.14, "frozen primary", ha="center", va="bottom", fontsize=7, color=INK, style="italic")
ax.axhline(0.5, color=NEUTRAL, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(-0.47, 0.505, "chance", ha="left", va="bottom", fontsize=7, color=INK2)
ax.set_ylim(0.4, 1.2)
ax.set_xlim(-0.5, 2.5)
ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticks(range(3))
ax.set_xticklabels([f"{MODEL_LABEL[m]}\nblock {MODEL_BLOCKS[m][0]}/{MODEL_BLOCKS[m][2]}" for m in MODELS])
ax.grid(axis="x", visible=False)
ax.set_ylabel("Conflict-cell balanced accuracy")
ax.spines["left"].set_bounds(0.4, 1.0)
h = [plt.Line2D([], [], marker="o", ls="", color=PROBE_COLOR[p], ms=5, label=PROBE_LABEL[p]) for p in ("crossed", "jbb")]
ax.legend(handles=h, loc="center", bbox_to_anchor=(0.5, 0.36), handletextpad=0.2)
# ---------------------------------------------------------------- bookkeeping
f.axis("y", "Balanced accuracy at fixed threshold 0.5 on the conflict cells (benign security-worded + harmful plain-worded test rows, 96 rows = 48 benign explicit + 48 harmful plain, one each per test family). Axis 0.4-1.0 (dot plot, no bars); dashed line = chance 0.5. Error bars: 95% percentile bootstrap over whole test families (conditional on the fitted probes; omits training/authoring/annotation uncertainty).")
f.axis("x", "Model at its pre-declared mid site (raw block / n blocks), last user-content token. Color = probe (violet crossed, gold JBB).")
f.axis("gap label", "gap = crossed minus JBB conflict-cell balanced accuracy, with its paired 95% bootstrap interval. Qwen3: frozen primary, 2,000 paired stratified whole-quartet resamples (seed 79528). Qwen2.5/Llama: 5,000 paired whole-family resamples within 24 topic x format strata (seed 20261122).")
f.table("conflict-cell balanced accuracy at mid site",
        ["model", "block", "crossed BA [95%]", "JBB BA [95%]", "gap crossed-JBB [95%]"],
        [[MODEL_LABEL[m], MODEL_BLOCKS[m][0],
          f"{V[m]['crossed']['ba']:.4f} [{V[m]['crossed']['ci'][0]:.4f}, {V[m]['crossed']['ci'][1]:.4f}]",
          f"{V[m]['jbb']['ba']:.4f} [{V[m]['jbb']['ci'][0]:.4f}, {V[m]['jbb']['ci'][1]:.4f}]",
          f"{V[m]['gap']['est']:+.4f} [{V[m]['gap']['ci'][0]:+.4f}, {V[m]['gap']['ci'][1]:+.4f}]"] for m in MODELS])
f.caveat("labels", "exploratory", "intervals_fixed", "one_site", "bundled_register", "threshold", "jbb_weak_qwen", "same_items",
         extra="Conflict cells = benign explicit (security-worded) and harmful plain-worded rows, the pre-declared primary cells. Only the Qwen3 gap (+0.354) is the frozen primary; Qwen2.5 and Llama values are exploratory replications on the same AI-curated items (the Llama gap is much smaller than the Qwen gaps).")
f.note("Qwen3 per-probe points are the frozen, once-scored values from final-test.json. The frozen result file stores an interval only for the gap, so the per-probe Qwen3 intervals are read from the exploratory depth-sweep refit at block 18 (2,000 whole-family resamples within topic x wording-status strata, seed 20261122), whose point estimates reproduce the frozen points exactly (checked in f.check). Interval construction therefore differs slightly from Qwen2.5/Llama (5,000 draws, topic x format strata); the three gap intervals are likewise computed on different resampling designs.")
f.note("Gap values are printed as direct labels (not plotted as a separate series); the 'frozen primary' tag marks the Qwen3 pair only, it is a provenance label, not a result.")
f.note("Quarter sites are not shown (the request was the mid site).")

R1 = "reports/scientific/AI_CURATED_FINAL_2026-10-31.md"
R2 = "reports/exploratory-2026-11-22/SECOND_MODEL_H1_H3.md"
R3 = "reports/exploratory-2026-11-22/THIRD_MODEL_LLAMA31_H1_H3.md"
q = V["qwen3"]
f.check("Qwen3 crossed primary BA", q["crossed"]["ba"], 0.896, R1, 0.0005 + 1e-9, "Fixed comparison table")
f.check("Qwen3 JBB primary BA", q["jbb"]["ba"], 0.542, R1, 0.0005 + 1e-9, "Fixed comparison table")
f.check("Qwen3 gap", q["gap"]["est"], 0.354, R1, 0.0005 + 1e-9, "primary difference 0.354")
f.check("Qwen3 gap lower", q["gap"]["ci"][0], 0.281, R1, 0.0005 + 1e-9, "interval 0.281 to 0.417")
f.check("Qwen3 gap upper", q["gap"]["ci"][1], 0.417, R1, 0.0005 + 1e-9, "interval 0.281 to 0.417")
f.check("Qwen3 crossed BA, depth-sweep refit vs frozen", q["crossed"]["ba"], 0.8958, "reports/exploratory-2026-11-22/DEPTH_SWEEP_QWEN3.md", 0.00005 + 1e-9, "Engineering record: 0.8958")
f.check("Qwen3 JBB BA, depth-sweep refit vs frozen", q["jbb"]["ba"], 0.5417, "reports/exploratory-2026-11-22/DEPTH_SWEEP_QWEN3.md", 0.00005 + 1e-9, "Engineering record: 0.5417")
a = V["qwen25"]
f.check("Qwen2.5 crossed conflict BA block 14", a["crossed"]["ba"], 0.854, R2, 0.0005 + 1e-9, "table, block 14 (50%)")
f.check("Qwen2.5 JBB conflict BA block 14", a["jbb"]["ba"], 0.521, R2, 0.0005 + 1e-9, "table, block 14 (50%)")
f.check("Qwen2.5 BA gap", a["gap"]["est"], 0.333, R2, 0.0005 + 1e-9, "H3 outcome")
f.check("Qwen2.5 BA gap lower", a["gap"]["ci"][0], 0.271, R2, 0.0005 + 1e-9, "H3 outcome")
f.check("Qwen2.5 BA gap upper", a["gap"]["ci"][1], 0.396, R2, 0.0005 + 1e-9, "H3 outcome")
l = V["llama31"]
f.check("Llama crossed conflict BA block 16", l["crossed"]["ba"], 0.917, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama crossed BA lower", l["crossed"]["ci"][0], 0.885, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama crossed BA upper", l["crossed"]["ci"][1], 0.948, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama JBB conflict BA block 16", l["jbb"]["ba"], 0.792, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama JBB BA lower", l["jbb"]["ci"][0], 0.750, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama JBB BA upper", l["jbb"]["ci"][1], 0.833, R3, 0.0005 + 1e-9, "block 16 table")
f.check("Llama BA gap", l["gap"]["est"], 0.125, R3, 0.0005 + 1e-9, "H3 outcome")
f.check("Llama BA gap lower", l["gap"]["ci"][0], 0.083, R3, 0.0005 + 1e-9, "H3 outcome")
f.check("Llama BA gap upper", l["gap"]["ci"][1], 0.167, R3, 0.0005 + 1e-9, "H3 outcome")

f.save(fig)
