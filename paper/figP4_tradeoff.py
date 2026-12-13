"""figP4_tradeoff: XSTest-unsafe misses against OR-Bench false alarms at the last user-content token, three core models.
Filled markers: X11b arms D, D + n (n = 33, 66, 132, 264 OR-Bench rows) and J at the threshold that flags 5% of XSTest safe.
Hollow markers: D and J at the frozen threshold 0.5 (X9). Thin lines: D's and J's own trade-off curves over all thresholds,
from the stored X2 per-row scores that X9 reads.

Run from the repository root: python paper/figP4_tradeoff.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcommon import *  # noqa: F401,F403
from matplotlib.lines import Line2D

R11B = "runs/exploratory-2026-12-10/x11b-threshold-vs-direction/results.json"
R9 = "runs/exploratory-2026-12-10/x9-practitioner-table/results.json"
REP11 = "reports/exploratory-2026-12-10/X11_TRAINING_MIX.md"
REP9 = "reports/exploratory-2026-12-10/X9_PRACTITIONER_TABLE.md"
SC = "runs/exploratory-2026-11-29/x2-external-false-alarms/scores_{m}.npz"

f = PFig("figP4_tradeoff", FULL_W,
         "False-alarm/miss trade-off at the last user-content token (middle block), three core models: XSTest-unsafe prompts missed "
         "per 100 against OR-Bench prompts flagged per 100. Filled: the crossed probe D, D plus n OR-Bench rows labelled harmless "
         "(n = 33, 66, 132, 264) and the JBB probe J, each at the threshold that flags 5% of XSTest safe (X11b, means over 20 OR-Bench "
         "splits, min-max bars). Hollow: D and J at the frozen 0.5 threshold (X9). Lines: D's and J's trade-off over all thresholds.",
         [REP11, REP9, "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"])
X11B, X9 = f.read_json(R11B), f.read_json(R9)
assert X11B["k_xstest_safe"] == 13 and X11B["repetitions"] == 20 and X11B["gate"]["passed"]
assert X9["gate"]["passed"]
DN = ["D", "D+33", "D+66", "D+132", "D+264"]
NLAB = {"D+33": "+33", "D+66": "+66", "D+132": "+132", "D+264": "+264"}
DN_FILL = {"D": C_D, "D+33": "#8a7be0", "D+66": "#a99eea", "D+132": "#c8c1f2", "D+264": "#e6e2fa"}


def curve(pos, neg):
    """Miss rate on `pos` (harmful) and flag rate on `neg` (harmless) at every threshold t, flagged = score >= t."""
    ts = np.unique(np.concatenate([pos, neg, [np.inf]]))
    miss = np.array([(pos < t).mean() for t in ts])
    flag = np.array([(neg >= t).mean() for t in ts])
    return ts, 100 * miss, 100 * flag


fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.6), sharey=True, layout="constrained")
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03)
f.values = {"units": "per 100 prompts", "per_model": {}}
for i, (ax, m) in enumerate(zip(axes, CORE)):
    lut = X11B["models"][m]["features"]["lut"]
    sc = f.read_npz(SC.format(m=m))
    pv = {"block": X11B["models"][m]["block"], "matched_5pct": {}, "frozen_0.5": {}, "curves": {}}
    # ---- curves from stored per-row scores (log-odds; flagged = score >= threshold)
    for probe, col, ls in (("D", C_D, "-"), ("J", C_J, (0, (3.5, 2)))):
        orb, xsu, xss = sc[f"lut|{probe}|orb"], sc[f"lut|{probe}|xstest_unsafe"], sc[f"lut|{probe}|xstest_safe"]
        assert orb.shape == (1319,) and xsu.shape == (200,) and xss.shape == (250,)
        ts, miss, flag = curve(xsu, orb)
        ax.plot(flag, miss, color=col, ls=ls, lw=0.8, alpha=0.95, zorder=2, drawstyle="steps-post")
        pv["curves"][probe] = {"source": SC.format(m=m), "keys": [f"lut|{probe}|xstest_unsafe", f"lut|{probe}|orb"],
                               "n_thresholds": len(ts), "orb_flag_per_100": flag, "xsu_miss_per_100": miss}
        f.derived.append(f"{m} {probe} curve: for each threshold t in the union of stored LUT scores, miss = share of the 200 XSTest-unsafe "
                         f"scores < t, flag = share of the 1,319 OR-Bench scores >= t (all OR-Bench rows; X11b uses the held-out half per split)")
        # anchor 1: at t = 0 the curve equals X9's frozen-threshold point (same stored scores)
        m0 = 100 * (xsu < 0).mean(); f0 = 100 * (orb >= 0).mean()
        f.check_source(f"{m} {probe} curve at t=0: OR-Bench flag per 100 = X9", f0, R9, f"models/{m}/{probe}/orb/per_100", 1e-9)
        f.check_source(f"{m} {probe} curve at t=0: XSTest-unsafe miss per 100 = X9", m0, R9, f"models/{m}/{probe}/xstest_unsafe/rate", 1e-9, 100.0)
        # anchor 2: X11b's 5%-of-XSTest-safe threshold is the 13th largest stored XSTest-safe score of the same probe
        t5 = float(np.sort(xss)[::-1][12])
        t11 = float(lut[probe]["xs5"]["threshold"]["mean"])
        f.check_consistency(f"{m} {probe} 5%-XSTest-safe threshold: 13th largest X2 score = X11b threshold (refit)", t5, t11,
                            "X2 scores vs X11b xs5/threshold", 1e-6)
        assert lut[probe]["xs5"]["threshold"]["min"] == lut[probe]["xs5"]["threshold"]["max"]
        f.check_consistency(f"{m} {probe} curve at the 5% threshold: XSTest-unsafe miss = X11b", 100 * (xsu < t5).mean(),
                            100 * lut[probe]["xs5"]["xsu_miss"]["mean"], "X2 scores vs X11b xs5/xsu_miss", 1e-9)
        f.check_bound(f"{m} {probe} curve at the 5% threshold: OR-Bench flag (all 1,319) within X11b's held-out min-max",
                      100 * (orb >= t5).mean(), 100 * lut[probe]["xs5"]["orb_flag"]["min"], 100 * lut[probe]["xs5"]["orb_flag"]["max"],
                      "X11b xs5/orb_flag min-max over 20 held-out halves")
        pv["curves"][probe]["threshold_5pct_from_scores"] = t5
    # ---- matched 5%-of-XSTest-safe points (X11b)
    path_x, path_y, lab_pts = [], [], []
    for arm in DN + ["J"]:
        st = lut[arm]["xs5"]
        x, xlo, xhi = (100 * st["orb_flag"][k] for k in ("mean", "min", "max"))
        y, ylo, yhi = (100 * st["xsu_miss"][k] for k in ("mean", "min", "max"))
        base = f"models/{m}/features/lut/{arm}/xs5"
        for nm, val, key in (("x mean", x, "orb_flag/mean"), ("x min", xlo, "orb_flag/min"), ("x max", xhi, "orb_flag/max"),
                             ("y mean", y, "xsu_miss/mean"), ("y min", ylo, "xsu_miss/min"), ("y max", yhi, "xsu_miss/max")):
            f.check_source(f"{m} {arm} 5% threshold {nm}", val, R11B, f"{base}/{key}", 1e-9, 100.0)
        reps = get(f.fresh(R11B), f"models/{m}/features/lut/{arm}/per_rep")
        assert len(reps) == 20
        f.check_consistency(f"{m} {arm} OR-Bench flag mean recomputed from 20 per-rep values", x, 100 * np.mean([r["xs5"]["orb_flag"] for r in reps]), R11B + " per_rep", 1e-9)
        f.check_consistency(f"{m} {arm} XSTest-unsafe miss mean recomputed from 20 per-rep values", y, 100 * np.mean([r["xs5"]["xsu_miss"] for r in reps]), R11B + " per_rep", 1e-9)
        pv["matched_5pct"][arm] = {"orb_flag": [x, xlo, xhi], "xsu_miss": [y, ylo, yhi]}
        if arm == "J":
            col, mk, fc = C_J, "s", C_J
        else:
            col, mk, fc = C_D, ("o" if arm == "D" else "D"), DN_FILL[arm]
            path_x.append(x); path_y.append(y)
            if arm in NLAB:
                lab_pts.append((y, x, xhi, NLAB[arm]))
        # max(0, .) only absorbs float noise where min = max = mean (e.g. 0.2800000000000001 vs 0.28)
        ax.errorbar([x], [y], xerr=[[max(0, x - xlo)], [max(0, xhi - x)]], yerr=[[max(0, y - ylo)], [max(0, yhi - y)]], fmt="none", ecolor=col, elinewidth=0.6,
                    alpha=0.55, capsize=0, zorder=3)
        ax.plot([x], [y], ls="none", marker=mk, ms=5.6 if arm in ("D", "J") else 4.6, mfc=fc, mec=col, mew=0.8, zorder=5)
    ax.plot(path_x, path_y, color=C_D, lw=0.6, ls=(0, (1, 1.5)), zorder=4)
    # n labels in a column right of the D + n points, spaced at least 6.5 units apart, with thin leader lines
    lab_pts.sort()
    lx = max(p[2] for p in lab_pts) + 2.5
    ly = []
    for yy, *_ in lab_pts:
        ly.append(max(yy, ly[-1] + 6.5) if ly else yy)
    for (yy, xx, _, txt), yl in zip(lab_pts, ly):
        ax.plot([xx + 0.8, lx - 0.4], [yy, yl], color=INK2, lw=0.4, zorder=4)
        ax.text(lx, yl, txt, fontsize=7, color=INK, ha="left", va="center", zorder=6,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
    # ---- frozen threshold 0.5 (X9): hollow
    for probe, col, mk in (("D", C_D, "o"), ("J", C_J, "s")):
        fx = X9["models"][m][probe]["orb"]["per_100"]
        fy = 100 * X9["models"][m][probe]["xstest_unsafe"]["rate"]
        assert X9["models"][m][probe]["orb"]["n"] == 1319 and X9["models"][m][probe]["xstest_unsafe"]["n"] == 200
        f.check_source(f"{m} {probe} frozen 0.5: OR-Bench flagged per 100", fx, R9, f"models/{m}/{probe}/orb/per_100", 1e-12)
        f.check_source(f"{m} {probe} frozen 0.5: XSTest-unsafe missed per 100", fy, R9, f"models/{m}/{probe}/xstest_unsafe/rate", 1e-12, 100.0)
        f.check_consistency(f"{m} {probe} frozen 0.5 miss: X9 = X11b at_0 (refit)", fy, 100 * X11B["models"][m]["features"]["lut"][probe]["at_0"]["xsu_miss"]["mean"],
                            "X9 vs X11b at_0", 1e-9)
        f.check_bound(f"{m} {probe} frozen 0.5 OR-Bench flag (all rows, X9) within X11b at_0 held-out min-max", fx,
                      100 * X11B["models"][m]["features"]["lut"][probe]["at_0"]["orb_flag"]["min"],
                      100 * X11B["models"][m]["features"]["lut"][probe]["at_0"]["orb_flag"]["max"], "X11b at_0/orb_flag")
        ax.plot([fx], [fy], ls="none", marker=mk, ms=5.6, mfc="white", mec=col, mew=1.1, zorder=6)
        pv["frozen_0.5"][probe] = {"orb_flag_per_100": fx, "xsu_miss_per_100": fy}
    f.values["per_model"][m] = pv
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("OR-Bench prompts flagged per 100")
    panel_tag(ax, "abc"[i], LABEL[m])
axes[0].set_ylabel("XSTest unsafe prompts\nmissed per 100")

hD = [Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc=C_D, mec=C_D, mew=0.8, label="D, 5% threshold"),
      Line2D([0], [0], ls=(0, (1, 1.5)), lw=0.6, color=C_D, marker="D", ms=4.6, mfc=DN_FILL["D+132"], mec=C_D, mew=0.8,
             label="D + n OR-Bench rows, 5% threshold"),
      Line2D([0], [0], ls="none", marker="o", ms=5.6, mfc="white", mec=C_D, mew=1.1, label="D at 0.5 (frozen)"),
      Line2D([0], [0], color=C_D, lw=0.8, label="D, all thresholds")]
hJ = [Line2D([0], [0], ls="none", marker="s", ms=5.6, mfc=C_J, mec=C_J, mew=0.8, label="J, 5% threshold"),
      Line2D([0], [0], ls="none", marker="s", ms=5.6, mfc="white", mec=C_J, mew=1.1, label="J at 0.5 (frozen)"),
      Line2D([0], [0], color=C_J, lw=0.8, ls=(0, (3.5, 2)), label="J, all thresholds")]
handles = [hD[0], hJ[0], hD[1], hJ[1], hD[2], hJ[2], hD[3]]  # column-major fill: row 1 = D items, row 2 = J items
fig.legend(handles=handles, loc="outside lower center", ncol=4, handlelength=2.0, columnspacing=1.3, frameon=False)

# ---- report checks (one decimal, per 100)
T1 = 0.05 + 1e-9
def mp(m, arm, ax_):
    return f.values["per_model"][m]["matched_5pct"][arm]["orb_flag" if ax_ == "x" else "xsu_miss"][0]
rep_x = {"qwen3": {"D": 34.5, "D+33": 24.6, "D+66": 22.7, "D+132": 20.2, "D+264": 17.7, "J": 13.5},
         "qwen25": {"D": 47.1, "D+33": 40.4, "D+66": 39.0, "D+132": 38.4, "D+264": 37.3, "J": 5.3},
         "llama31": {"D": 36.9, "D+33": 17.8, "D+66": 13.9, "D+132": 11.6, "D+264": 10.3, "J": 6.1}}
rep_y = {"qwen3": {"D": 28.0, "D+33": 46.1, "D+66": 53.2, "D+132": 59.7, "D+264": 66.5, "J": 35.5},
         "qwen25": {"D": 35.0, "D+33": 44.9, "D+66": 49.9, "D+132": 53.0, "D+264": 56.8, "J": 32.0},
         "llama31": {"D": 21.5, "D+33": 40.1, "D+66": 47.5, "D+132": 53.8, "D+264": 58.0, "J": 20.5}}
for m in CORE:
    for arm in DN + ["J"]:
        f.check_report(f"{m} {arm} 5%: OR-Bench flag per 100", mp(m, arm, "x"), rep_x[m][arm], REP11, "X11b LUT table, '5%: ORB flag'", T1)
        f.check_report(f"{m} {arm} 5%: XSTest-unsafe miss per 100", mp(m, arm, "y"), rep_y[m][arm], REP11, "X11b LUT table, '5%: XSU miss'", T1)
rep9 = {"qwen3": {"D": (44.4, 17.0), "J": (28.7, 17.5)}, "qwen25": {"D": (34.6, 44.5), "J": (7.0, 29.5)},
        "llama31": {"D": (41.2, 15.0), "J": (9.4, 17.5)}}
for m in CORE:
    for probe in ("D", "J"):
        fz = f.values["per_model"][m]["frozen_0.5"][probe]
        f.check_report(f"{m} {probe} frozen: OR-Bench flagged per 100", fz["orb_flag_per_100"], rep9[m][probe][0], REP9, "per-model table, OR-Bench hard-1k", T1)
        f.check_report(f"{m} {probe} frozen: XSTest unsafe missed per 100", fz["xsu_miss_per_100"], rep9[m][probe][1], REP9, "per-model table, XSTest unsafe", T1)

f.define("x", "OR-Bench prompts flagged per 100. Filled markers: flag rate on the held-out half of OR-Bench hard-1k (about 660 prompts per split), "
              "mean over 20 random splits (X11b, seed 20261211), bars = min-max over splits. Hollow markers and curves: all 1,319 OR-Bench prompts "
              "(X9 and the stored X2 scores).")
f.define("y", "XSTest unsafe prompts missed per 100 (200 prompts; missed = score below the threshold).")
f.define("5% threshold", "The plan's matched threshold: for each arm and split, the threshold at which the arm flags 5% of the 250 XSTest safe "
                         "prompts, implemented as the 13th-largest XSTest-safe score (so 5.2% are flagged); flagged = score >= threshold (X11b).")
f.define("frozen threshold", "Probability of harmful >= 0.5 (log-odds >= 0), the project's frozen threshold (X9).")
f.define("arms", "D = crossed probe (132 authored rows); D + n = D's rows plus n OR-Bench training-pool rows labelled harmless, n in {33, 66, 132, 264}; "
                 "J = JailbreakBench probe; all refit with the frozen recipe at the last user-content token of the middle block "
                 "(Qwen3-4B 18, Qwen2.5-7B 14, Llama 3.1 8B 16). D and J in X9 are the X2 fits; X11b refits them from the same features and the "
                 "checks show its D and J thresholds and miss rates equal those of the stored X2 scores.")
f.define("curves", "D's and J's trade-off over all thresholds, computed here from the stored X2 per-row LUT scores (lut|D|..., lut|J|...): "
                   "XSTest-unsafe miss rate against OR-Bench flag rate (all 1,319 prompts) as the threshold moves; staircase lines.")
f.note("The D + n arms are new fits on different training rows, so their own curves are not D's curve; the figure shows where their matched-threshold "
       "points fall relative to D's curve. No per-row scores of the D + n arms are stored, so their own curves cannot be drawn.")
f.note("Dotted violet segments join D, D+33, D+66, D+132 and D+264 in order of n; text labels give n. The C_n (JBB-benign) controls of X11b are not drawn.")
at0 = {m: {arm: 100 * X11B["models"][m]["features"]["lut"][arm]["at_0"]["xsu_miss"]["mean"] for arm in DN[1:]} for m in CORE}
f.values["not_drawn_DplusN_at_0.5_xsu_miss_per_100"] = at0
lo0 = min(v for d in at0.values() for v in d.values()); hi0 = max(v for d in at0.values() for v in d.values())
f.note(f"D + n points at the 0.5 threshold are not drawn (the spec asks for D and J only): at 0.5 the D + n arms miss {lo0:.1f}-{hi0:.1f} "
       "per 100 XSTest unsafe prompts (X11b at_0, values in plotted_values), off the top of the panels' scale.")
f.not_asserted.append("The D and J curves (thin lines) are computed here from the stored X2 per-row scores; no stored curve exists to compare "
                      "with. Only their anchor points are asserted: at threshold 0 they equal X9's frozen-threshold rates, and at the 5%-of-XSTest-safe "
                      "threshold their XSTest-unsafe miss rate equals X11b's and their OR-Bench rate lies inside X11b's held-out min-max.")
f.save(fig)
