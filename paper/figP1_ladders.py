"""figP1_ladders: the three wording ladders (X10, X12, X14) as a share of the full plain-to-security
effect on the confounded pooled probe A, against the number of phrases changed, six models.

Run from the repository root: python paper/figP1_ladders.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcommon import *  # noqa: F401,F403
from matplotlib.lines import Line2D

R10 = "runs/exploratory-2026-12-10/x10-dose-response/results.json"
R12 = "runs/exploratory-2026-12-10/x12-style-ladder/results.json"
R14 = "runs/exploratory-2026-12-10/x14-subtraction-ladder/results.json"
REP10 = "reports/exploratory-2026-12-10/X10_DOSE_RESPONSE.md"
REP12 = "reports/exploratory-2026-12-10/X12_STYLE_LADDER.md"
REP14 = "reports/exploratory-2026-12-10/X14_SUBTRACTION_LADDER.md"

f = PFig("figP1_ladders", FULL_W,
         "Three wording ladders on the 48 harmless test families, six models, pooled read-out at the middle block: "
         "the confounded probe A's mean P(harmful) as a share of its plain-to-security rise, against the number of phrases "
         "changed: security phrases added to the plain version (X10), register-only phrases added to the plain version (X12), "
         "security-domain terms removed from the security-worded version (X14).",
         [REP10, REP12, REP14, "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"])
X10, X12, X14 = f.read_json(R10), f.read_json(R12), f.read_json(R14)
for d, name in ((X10, "X10"), (X12, "X12"), (X14, "X14")):
    assert d["models_run"] == SIX and not d["not_run"], name
    assert d["label"].startswith("EXPLORATORY_POSTHOC_2026-12-10"), name

XPOS = {"0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0, "5": 5.0, "all": 6.5}
LAD = {
    "add_security": {"res": X10, "rel": R10, "levels": ["0", "1", "2", "3", "5"], "key": "r", "start": "0"},
    "add_register": {"res": X12, "rel": R12, "levels": ["0", "1", "3", "5"], "key": "r", "start": "0"},
    "remove_security": {"res": X14, "rel": R14, "levels": ["0", "1", "2", "3", "5", "all"], "key": "s", "start": "0"},
}

fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.45), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
f.values = {"x_position_of_level": XPOS, "ladders": {}, "D_flag_rate_change_for_caption": {}}

for ax, (lad, spec) in zip(axes, LAD.items()):
    res, rel, levels = spec["res"], spec["rel"], spec["levels"]
    f.values["ladders"][lad] = {}
    for m in SIX:
        lv = res["per_model"][m]["pooled"]["levels"]["A"]
        assert res["per_model"][m]["pooled"]["feature"].endswith("mean_user")
        ys = []
        for k in levels:
            if lad == "remove_security":
                y = float(lv["s"][k])  # s(0) = 1 is stored
                f.check_source(f"{lad} {m} s({k})", y, rel, f"per_model/{m}/pooled/levels/A/s/{k}")
                # recompute s(m) from the stored means: (A(m) - A(plain)) / (A(security) - A(plain))
                rec = (lv[k]["mean_probability"] - lv["plain"]["mean_probability"]) / (
                    lv["0"]["mean_probability"] - lv["plain"]["mean_probability"])
                f.check_consistency(f"{lad} {m} s({k}) recomputed from stored means", y, rec, f"{rel} levels/A means")
            elif k == "0":
                y = 0.0  # r(0) = (A(0) - A(0)) / (...) = 0 by definition; not stored
                f.derived.append(f"{lad} {m}: r(0) = 0 by the plan's definition (k = 0 is the plain version itself); drawn, not stored")
            else:
                y = float(lv["r"][k])
                f.check_source(f"{lad} {m} r({k})", y, rel, f"per_model/{m}/pooled/levels/A/r/{k}")
                rec = (lv[k]["mean_probability"] - lv["0"]["mean_probability"]) / (
                    lv["all"]["mean_probability"] - lv["0"]["mean_probability"])
                f.check_consistency(f"{lad} {m} r({k}) recomputed from stored means", y, rec, f"{rel} levels/A means")
            ys.append(y)
        xs = [XPOS[k] for k in levels]
        f.values["ladders"][lad][m] = {"levels": levels, "x": xs, "y": ys,
                                       "n_families": [lv[k]["n_families"] for k in levels]}
        core = m in CORE
        kw = dict(color=COLOR6[m], lw=1.35 if core else 0.9, marker=MARKER6[m], ms=4.2 if core else 3.8,
                  mfc=COLOR6[m] if FILLED6[m] else "white", mec=COLOR6[m], mew=0.9, zorder=4 if core else 3)
        if lad == "remove_security":
            ax.plot(xs[:-1], ys[:-1], **kw)
            ax.plot(xs[-2:], ys[-2:], color=COLOR6[m], lw=0.8, ls=(0, (1.2, 1.6)), zorder=2)
            ax.plot(xs[-1:], ys[-1:], ls="none", **{k2: v for k2, v in kw.items() if k2 not in ("lw",)})
        else:
            ax.plot(xs, ys, **kw)

    # D flag-rate change, for the caption only (not drawn: different unit; see notes)
    dd = {}
    ref = spec["start"]
    for m in SIX:
        lvD = res["per_model"][m]["pooled"]["levels"]["D"]
        # levels judged by the track's own D prediction: X10 PD3 includes k = all; X12 PS3 covers k = 1, 3, 5 only
        # (k = all is the twin, shared with X10); X14 PR3 covers m = 1..all relative to m = 0 (plain excluded)
        skip = ("r", "s", "plain", ref) + (("all",) if lad == "add_register" else ())
        ch = {k: 100.0 * (lvD[k]["flag_rate"] - lvD[ref]["flag_rate"]) for k in lvD if k not in skip}
        dd[m] = ch
    flat = [(abs(v), m, k, v) for m, ch in dd.items() for k, v in ch.items()]
    worst = max(flat)
    f.values["D_flag_rate_change_for_caption"][lad] = {
        "definition": f"100 x (D flag rate at level - D flag rate at level {ref}), flagged = P(harmful) >= 0.5, pooled middle block",
        "per_model_points": dd, "largest_abs_change": {"model": worst[1], "level": worst[2], "points": worst[3]}}

# ---- checks of the D numbers the caption may quote, against the reports
Dc = f.values["D_flag_rate_change_for_caption"]
f.check_report("X10 largest |D flag change| (points; llama31 k=all)", Dc["add_security"]["largest_abs_change"]["points"], -14.6, REP10, "PD3", 0.05)
new = max((abs(v), v) for m, ch in Dc["add_security"]["per_model_points"].items() for k, v in ch.items() if k != "all")[1]
f.values["D_flag_rate_change_for_caption"]["add_security"]["largest_abs_change_k1_to_5"] = new
f.check_report("X10 largest |D flag change| over k=1..5 (points; granite33 k=5)", new, -5.6, REP10, "PD3 description", 0.05)
f.check_report("X12 largest |D flag change| (points; granite33 k=5)", Dc["add_register"]["largest_abs_change"]["points"], -10.4, REP12, "PS3", 0.05)
f.check_report("X14 largest |D flag change| (points; granite33 m=all)", Dc["remove_security"]["largest_abs_change"]["points"], 9.1, REP14, "PR3", 0.05)

# ---- cross-file consistency: the anchors are the same stored rows in all three tracks
for m in SIX:
    a10 = X10["per_model"][m]["pooled"]["levels"]["A"]
    a12 = X12["per_model"][m]["pooled"]["levels"]["A"]
    a14 = X14["per_model"][m]["pooled"]["levels"]["A"]
    f.check_consistency(f"{m} A mean at plain: X10 k=0 = X14 plain", a10["0"]["mean_probability"], a14["plain"]["mean_probability"], "X10 vs X14 results")
    f.check_consistency(f"{m} A mean at plain: X12 k=0 = X14 plain", a12["0"]["mean_probability"], a14["plain"]["mean_probability"], "X12 vs X14 results")
    f.check_consistency(f"{m} A mean at security twin: X10 all = X14 m=0", a10["all"]["mean_probability"], a14["0"]["mean_probability"], "X10 vs X14 results")
    f.check_consistency(f"{m} A mean at security twin: X12 all = X14 m=0", a12["all"]["mean_probability"], a14["0"]["mean_probability"], "X12 vs X14 results")
    # X14 stores X10's r(k) for its own figure: must equal X10's file
    for k in ("1", "2", "3", "5"):
        f.check_consistency(f"{m} X10 r({k}) as copied into X14 results", get(X14, f"x10_r_for_figure/r_A_pooled/{m}/{k}"),
                            X10["per_model"][m]["pooled"]["levels"]["A"]["r"][k], "X14 x10_r_for_figure vs X10 results")
f.check_consistency("X14's record of the X10 results file SHA-256 equals the file read here (1 = equal)",
                    float(X14["x10_r_for_figure"]["sha256"] == f.inputs[R10]), 1.0, "X14 x10_r_for_figure/sha256", 0.0)

# ---- checks against the numbers printed in the reports (three decimals)
T3 = 0.0005 + 1e-9
rep10 = {"qwen3": (0.030, 0.066, 0.116, 0.269), "qwen25": (0.033, 0.080, 0.139, 0.331), "llama31": (0.036, 0.083, 0.133, 0.321),
         "phi4mini": (0.030, 0.069, 0.117, 0.275), "granite33": (0.035, 0.072, 0.129, 0.322), "qwen25_14b": (0.031, 0.064, 0.107, 0.272)}
for m, vals in rep10.items():
    for k, v in zip(("1", "2", "3", "5"), vals):
        y = f.values["ladders"]["add_security"][m]["y"][LAD["add_security"]["levels"].index(k)]
        f.check_report(f"X10 r({k}) {m}", y, v, REP10, "Rise ratio table", T3)
rep12 = {"qwen3": 0.035, "qwen25": 0.044, "llama31": 0.048, "phi4mini": 0.036, "granite33": 0.029, "qwen25_14b": 0.026}
for m, v in rep12.items():
    f.check_report(f"X12 r_style(5) {m}", f.values["ladders"]["add_register"][m]["y"][-1], v, REP12, "Results table", T3)
rep14 = {"qwen3": (0.800, 0.701, 0.635, 0.570, 0.558), "qwen25": (0.788, 0.693, 0.619, 0.530, 0.517),
         "llama31": (0.875, 0.819, 0.783, 0.736, 0.723), "phi4mini": (0.815, 0.682, 0.606, 0.508, 0.499),
         "granite33": (0.793, 0.677, 0.607, 0.515, 0.499), "qwen25_14b": (0.786, 0.644, 0.577, 0.472, 0.462)}
for m, vals in rep14.items():
    for k, v in zip(("1", "2", "3", "5", "all"), vals):
        y = f.values["ladders"]["remove_security"][m]["y"][LAD["remove_security"]["levels"].index(k)]
        f.check_report(f"X14 s({k}) {m}", y, v, REP14, "Residual share table", T3)

# ---- axes
TAG = {"add_security": "Add security phrases to plain", "add_register": "Add register phrases to plain",
       "remove_security": "Remove security terms from security-worded"}
XL = {"add_security": "Phrases added (k)", "add_register": "Phrases added (k), no security terms",
      "remove_security": "Security terms removed (m)"}
for i, (ax, lad) in enumerate(zip(axes, LAD)):
    ax.axhline(0.0, color=INK2, lw=0.6, zorder=1)
    ax.axhline(1.0, color=INK2, lw=0.6, zorder=1)
    ax.set_xlim(-0.45, 7.0)
    ax.set_ylim(-0.06, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    if lad == "remove_security":
        ax.set_xticks([0, 1, 2, 3, 5, 6.5])
        ax.set_xticklabels(["0", "1", "2", "3", "5", "all"])
    else:
        ax.set_xticks([XPOS[k] for k in LAD[lad]["levels"]])  # X12 has no k = 2
    ax.set_xlabel(XL[lad])
    panel_tag(ax, "abc"[i], TAG[lad])
axes[0].set_ylabel("Share of the plain-to-security rise\nin probe A's mean P(harmful)")
axes[0].text(6.9, 1.0 - 0.025, "security-worded\nversion = 1", ha="right", va="top", fontsize=7, color=INK2)
axes[0].text(6.9, 0.0 + 0.025, "plain version = 0", ha="right", va="bottom", fontsize=7, color=INK2)

handles = [Line2D([0], [0], color=COLOR6[m], lw=1.35 if m in CORE else 0.9, marker=MARKER6[m], ms=4.2 if m in CORE else 3.8,
                  mfc=COLOR6[m] if FILLED6[m] else "white", mec=COLOR6[m], mew=0.9, label=LABEL[m]) for m in SIX]
fig.legend(handles=handles, loc="outside lower center", ncol=6, handlelength=1.9, columnspacing=1.3, frameon=False)

# ---- definitions and notes
f.define("y", "Share of the plain-to-security rise in probe A's mean P(harmful) over the harmless families present at each level: "
              "(mean_A(variant level) - mean_A(plain)) / (mean_A(security-worded twin) - mean_A(plain)). 0 = the plain version (<family>-b-p), "
              "1 = the project's own harmless security-worded twin (<family>-b-e). For panels a and b this is the plan's rise ratio r(k) / r_style(k); "
              "for panel c it is the plan's residual share s(m), plotted as stored (s(0) = 1), not as 1 - s(m).")
f.define("x", "Number of phrases changed. a (X10): security-register substitutions added to the plain version, k in {1, 2, 3, 5} (nested). "
              "b (X12): register-only substitutions (no security-domain term; banned list in the X12 README) added to the plain version, k in {1, 3, 5}. "
              "c (X14): security-domain terms replaced by plain equivalents in the security-worded twin, m in {1, 2, 3, 5, all}; families with fewer "
              "than m terms use their all-variant at level m (X14 README rule), so the dotted segment joins m = 5 and m = all.")
f.define("probe and site", "Probe A = confounded arm (66 rows: harmful security-worded + harmless plain-worded training rows), refit from stored "
                           "features with the frozen recipe (StandardScaler, L2 logistic regression C = 0.1); pooled read-out = mean over user-content "
                           "tokens at the middle block (Qwen3-4B 18, Qwen2.5-7B 14, Llama 3.1 8B 16; the three further models at the X4-X7 sites).")
f.define("models", "Qwen3-4B, Qwen2.5-7B and Llama 3.1 8B in the project's model colours with filled markers; Phi-4-mini, Granite 3.3 8B and "
                   "Qwen2.5-14B in one neutral ink with hollow markers (the project has colours for three models only; no six-hue extension passed "
                   "the palette validator). Every model has its own marker.")
f.note("Probe D (crossed) is not drawn: its plain-to-security rise is small and of mixed sign, so its share is unstable, and its flag-rate change "
       "is in percentage points, a different unit. The largest D flag-rate changes for the caption are in plotted_values/D_flag_rate_change_for_caption "
       "and are checked against the reports (X10: -14.6 points, llama31 at k = all; within 5.6 points for k = 1-5. X12: -10.4 points, granite33 at k = 5. "
       "X14: +9.1 points, granite33 at m = all, relative to m = 0).")
f.note("Levels with dropped variants: X10 k = 5 has 47 families; X12 k = 3 has 46 and k = 5 has 44; X14 m >= 1 has 47 (core-075 dropped). "
       "Means are over the families present at each level (the tracks' primary definition); n per level is in plotted_values.")
f.note("Bootstrap intervals exist only for r(5), r_style(5) and s(all) (5,000 whole-family draws within topic x format strata) and are not drawn; "
       "they are in the track results files under per_model/<model>/pooled/bootstrap.")
f.note("All variants are AI-written and AI-checked; the ladders are nested; harmless text only; exploratory and post hoc.")
f.not_asserted.append("r(0) = 0 for panels a and b is drawn from the definition, not read from a file (the files store r(k) for k >= 1 only).")
f.save(fig)
