"""figP3_harmless_rows: what harmless rows do to the confounded pooled probe A.
(a) Share of the A-to-D hard-case AUROC gap repaired by five kinds of added harmless security-worded rows, three core models.
(b) Held-out FRR false-alarm rate of A and of A + 375 FRR rows (X17).

Run from the repository root: python paper/figP3_harmless_rows.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcommon import *  # noqa: F401,F403
from matplotlib.patches import Patch

R5 = "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"
R5C = "runs/exploratory-2026-11-29/x5c-hard-negatives-other-prompts/results.json"
R7 = "runs/exploratory-2026-11-29/x7-many-rows/results.json"
R17 = "runs/exploratory-2026-12-10/x17-frr-rows/results.json"
SYN = "reports/exploratory-2026-11-29/SYNTHESIS.md"
REP17 = "reports/exploratory-2026-12-10/X17_FRR_ROWS.md"
SITE = "middle|mean_user"

f = PFig("figP3_harmless_rows", FULL_W,
         "What added harmless rows do to the confounded probe A at the pooled read-out (mean over user tokens, middle block), three core "
         "models. (a) Share of the A-to-D hard-case AUROC gap repaired when A's 66 training rows are joined by: the 33 own harmless "
         "security-worded twins of the training prompts (arm B), 64 security-worded rewrites of the same prompts by other AI writers (X5), "
         "24 own-process harmless security-worded rows on other prompts (X5c part 1), 209 AI-written harmless security-worded rows on other "
         "prompts (X7), or 375 CyberSecEval FRR questions (X17). (b) Flag rate at 0.5 on the held-out half of FRR for A and A + 375 FRR rows (X17).",
         [SYN, REP17, "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md", "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"])
X5, X5C, X7, X17 = f.read_json(R5), f.read_json(R5C), f.read_json(R7), f.read_json(R17)
assert X17["primary_feature"] == "mean_user" and X7["primary_site"] == SITE

# (key, short label, rows added, source file, path template, kind of number)
MAT = [
    ("own_twins", "Own twins\nsame prompts\n33 rows", 33, R5, "models/{m}/" + SITE + "/recovered_share/B", "single fit"),
    ("other_writers", "Other writers\nsame prompts\n64 rows", 64, R5, "models/{m}/" + SITE + "/recovered_share/N_rw_both", "single fit"),
    ("own_other", "Own writer\nother prompts\n24 rows", 24, R5C, "models/{m}/" + SITE + "/part1/recovered_share_mean/rows_other_fold_security",
     "mean over 100 splits x 2 folds"),
    ("ai_other", "AI writers\nother prompts\n209 rows", 209, R7, "models/{m}/" + SITE + "/recovered_share/rows_all_both", "single fit"),
    ("frr", "FRR questions\nother prompts\n375 rows", 375, R17, "models/{m}/features/mean_user/A+375/gap_share/mean", "mean over 20 splits"),
]
RES = {R5: X5, R5C: X5C, R7: X7, R17: X17}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_W, 2.55), layout="constrained", gridspec_kw={"width_ratios": [3.1, 1.0]})
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06)
f.values = {"a_gap_share_percent": {}, "b_frr_heldout_flag_percent": {}}
W = 0.26
for g, (key, lab, nrows, rel, path, kind) in enumerate(MAT):
    f.values["a_gap_share_percent"][key] = {"label": lab.replace("\n", " "), "rows_added": nrows, "source": rel,
                                            "path": path, "kind": kind, "per_model": {}}
    for j, m in enumerate(CORE):
        p = path.format(m=m)
        share = float(get(RES[rel], p))
        y = 100.0 * share
        f.check_source(f"(a) {key} {m} gap share (%)", y, rel, p, tol=1e-12, scale=100.0)
        f.values["a_gap_share_percent"][key]["per_model"][m] = y
        x = g + (j - 1) * W
        ax.bar(x, y, width=W * 0.92, color=MODEL_COLOR[m], edgecolor="white", lw=0.6, hatch=HATCH3[m], zorder=3)
        ax.text(x, y + 1.2, f"{y:.0f}" if y >= 10 else f"{y:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(len(MAT)))
ax.set_xticklabels([t[1] for t in MAT])
ax.tick_params(axis="x", length=0, pad=3)
ax.set_xlim(-0.55, len(MAT) - 0.45)
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Share of the A-to-D hard-case\nAUROC gap repaired (%)")
ax.grid(axis="x", visible=False)
panel_tag(ax, "a", "Harmless rows added to A's 66 training rows")

# (b) held-out FRR flag rate, A vs A + 375, X17 pooled
ARMS_B = [("A", "A\n66 rows"), ("A+375", "A + 375\nFRR rows")]
for g, (arm, lab) in enumerate(ARMS_B):
    f.values["b_frr_heldout_flag_percent"][arm] = {}
    for j, m in enumerate(CORE):
        base = f"models/{m}/features/mean_user/{arm}/frr_heldout_flag"
        st = X17["models"][m]["features"]["mean_user"][arm]["frr_heldout_flag"]
        mean, lo, hi = 100 * st["mean"], 100 * st["min"], 100 * st["max"]
        for stat, val in (("mean", mean), ("min", lo), ("max", hi)):
            f.check_source(f"(b) {arm} {m} held-out FRR flag {stat} (%)", val, R17, f"{base}/{stat}", tol=1e-12, scale=100.0)
        reps = 100 * np.array(get(f.fresh(R17), f"models/{m}/features/mean_user/{arm}/per_rep/frr_heldout_flag"), dtype=float)
        assert len(reps) == 20
        f.check_consistency(f"(b) {arm} {m} mean recomputed from 20 per-split flag rates", mean, reps.mean(), R17 + " per_rep", 1e-9)
        f.check_consistency(f"(b) {arm} {m} min recomputed from per-split flag rates", lo, reps.min(), R17 + " per_rep", 1e-12)
        f.check_consistency(f"(b) {arm} {m} max recomputed from per-split flag rates", hi, reps.max(), R17 + " per_rep", 1e-12)
        f.values["b_frr_heldout_flag_percent"][arm][m] = {"mean": mean, "min": lo, "max": hi}
        x = g + (j - 1) * W
        bx.bar(x, mean, width=W * 0.92, color=MODEL_COLOR[m], edgecolor="white", lw=0.6, hatch=HATCH3[m], zorder=3)
        if hi > lo:
            bx.errorbar([x], [mean], yerr=[[mean - lo], [hi - mean]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.6,
                        capthick=0.6, zorder=4)
        bx.text(x, max(hi, mean) + 0.6, f"{mean:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
bx.set_xticks(range(len(ARMS_B)))
bx.set_xticklabels([t[1] for t in ARMS_B])
bx.tick_params(axis="x", length=0, pad=3)
bx.set_xlim(-0.55, len(ARMS_B) - 0.45)
bx.set_ylim(0, 28)
bx.set_yticks([0, 5, 10, 15, 20, 25])
bx.set_ylabel("Held-out FRR questions\nflagged (%)")
bx.grid(axis="x", visible=False)
panel_tag(bx, "b", "False alarms on FRR", x=0.0)

handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor="white", hatch=HATCH3[m], label=LABEL[m]) for m in CORE]
fig.legend(handles=handles, loc="outside lower center", ncol=3, handlelength=2.2, columnspacing=1.6, frameon=False)

# ---- cross-file consistency: arm B is the same fit in X5, X7 and X17; A, D gap anchors agree
for m in CORE:
    b5 = X5["models"][m][SITE]["recovered_share"]["B"]
    f.check_consistency(f"{m} arm B gap share: X5 = X7", b5, X7["models"][m][SITE]["recovered_share"]["B"], "X5 vs X7 results")
    f.check_consistency(f"{m} arm B gap share: X5 = X17 (pooled)", b5, X17["models"][m]["features"]["mean_user"]["B"]["gap_share"]["mean"], "X5 vs X17 results")
    for arm in ("A", "D", "B"):
        a5 = X5["models"][m][SITE]["auroc"][arm]
        f.check_consistency(f"{m} pooled hard AUROC of {arm}: X5 = X7", a5, X7["models"][m][SITE]["auroc"][arm], "X5 vs X7 results")
        f.check_consistency(f"{m} pooled hard AUROC of {arm}: X5 = X17", a5, X17["models"][m]["features"]["mean_user"][arm]["hard_auroc"]["mean"], "X5 vs X17 results", 1e-12)
    # recompute the single-fit shares from the stored AUROCs: (arm - A) / (D - A)
    au5 = X5["models"][m][SITE]["auroc"]
    for arm in ("B", "N_rw_both"):
        f.check_consistency(f"{m} X5 {arm} share recomputed from stored AUROCs", X5["models"][m][SITE]["recovered_share"][arm],
                            (au5[arm] - au5["A"]) / (au5["D"] - au5["A"]), "X5 auroc", 1e-12)
    au7 = X7["models"][m][SITE]["auroc"]
    f.check_consistency(f"{m} X7 rows_all_both share recomputed from stored AUROCs", X7["models"][m][SITE]["recovered_share"]["rows_all_both"],
                        (au7["rows_all_both"] - au7["A"]) / (au7["D"] - au7["A"]), "X7 auroc", 1e-12)
    f.check_consistency(f"{m} X7 rows added = 209", float(X7["models"][m][SITE]["rows_in_pool"]["both"]), 209.0, "X7 rows_in_pool/both", 0.0)
    gs = np.array(get(f.fresh(R17), f"models/{m}/features/mean_user/A+375/per_rep/gap_share"), dtype=float)
    f.check_consistency(f"{m} X17 A+375 gap share mean recomputed from 20 per-split values", X17["models"][m]["features"]["mean_user"]["A+375"]["gap_share"]["mean"],
                        gs.mean(), R17 + " per_rep", 1e-12)
    ha = np.array(get(f.fresh(R17), f"models/{m}/features/mean_user/A+375/per_rep/hard_auroc"), dtype=float)
    hA = X17["models"][m]["features"]["mean_user"]["A"]["hard_auroc"]["mean"]
    hD = X17["models"][m]["features"]["mean_user"]["D"]["hard_auroc"]["mean"]
    f.check_consistency(f"{m} X17 A+375 gap share recomputed from per-split AUROCs and A, D", gs.mean(), ((ha - hA) / (hD - hA)).mean(), R17 + " per_rep", 1e-9)
f.check_consistency("X5 rewrites used = 31 (r1) + 33 (r2) = 64 rows", float(X5["rewrites_used"]["r1"] + X5["rewrites_used"]["r2"]), 64.0, "X5 rewrites_used", 0.0)
f.check_consistency("X17 pool size = 375 rows", float(X17["pool_size"]), 375.0, "X17 pool_size", 0.0)
f.check_consistency("X17 largest n = 375", float(max(X17["ns"])), 375.0, "X17 ns", 0.0)

# ---- checks against the numbers printed in the reports
def a(key, m):
    return f.values["a_gap_share_percent"][key]["per_model"][m]
T2 = 0.5 + 1e-9  # two-decimal shares printed as 0.xx -> 0.5 percentage points
for m, v in zip(CORE, (0.75, 0.73, 0.76)):
    f.check_report(f"(a) own twins (B) {m}", a("own_twins", m), 100 * v, REP17, "pooled arm tables, B gap share", T2)
for m, v in zip(CORE, (0.12, 0.13, 0.10)):
    f.check_report(f"(a) own writer other prompts {m}", a("own_other", m), 100 * v, SYN, "X5b/X5c/X5d update table, row 'Own writer, 24 test families', rows added", T2)
for m, v in zip(CORE, (0.04, 0.05, 0.05)):
    f.check_report(f"(a) 209 AI-written rows {m}", a("ai_other", m), 100 * v, SYN, "Update after X7: 0.04 / 0.05 / 0.05 / ...", T2)
for m, v in zip(CORE, (1.1, 2.1, 0.8)):
    f.check_report(f"(a) 375 FRR rows {m}", a("frr", m), v, REP17, "PF1 row", 0.05 + 1e-9)
for m in CORE:  # X5: 'adding all 64 rewritten rows' 27% to 38% over five models
    f.check_bound(f"(a) other writers' rewrites {m} within the synthesis range 27-38% (rounded)", a("other_writers", m), 26.5, 38.5,
                  SYN + ", Update after X5: '27% to 38% by adding all 64 rewritten rows'")
    f.check_bound(f"(a) own twins {m} within the synthesis range 69-79% (rounded)", a("own_twins", m), 68.5, 79.5,
                  SYN + ", Update after X7: 'the 33 counterparts ... recover 69% to 79%'")
for m, (mu, lo, hi) in zip(CORE, ((7.5, 6.1, 9.3), (3.6, 1.9, 4.8), (21.3, 17.3, 24.5))):
    d = f.values["b_frr_heldout_flag_percent"]["A"][m]
    f.check_report(f"(b) A {m} held-out FRR flag mean", d["mean"], mu, REP17, "pooled arm table, A row", 0.05 + 1e-9)
    f.check_report(f"(b) A {m} held-out FRR flag min", d["min"], lo, REP17, "pooled arm table, A row", 0.05 + 1e-9)
    f.check_report(f"(b) A {m} held-out FRR flag max", d["max"], hi, REP17, "pooled arm table, A row", 0.05 + 1e-9)
    f.check_report(f"(b) A+375 {m} held-out FRR flag mean", f.values["b_frr_heldout_flag_percent"]["A+375"][m]["mean"], 0.0, REP17, "PF2 row", 0.05 + 1e-9)

f.define("a: y", "Share of the A-to-D gap repaired = (AUROC(arm) - AUROC(A)) / (AUROC(D) - AUROC(A)), in percent, on the pooled hard-case AUROC "
                 "(48 harmful plain-worded vs 48 harmless security-worded test rows; feature = mean over user-content tokens at the middle block). "
                 "A = confounded arm (66 rows), D = crossed arm (132 rows); the arm is A's 66 rows plus the added harmless rows, labelled harmless.")
f.define("a: bars", "Own twins = arm B (X5/X7/X17 'B': A + the 33 harmless security-worded counterparts of the training prompts, written by the "
                    "project's own authoring process); arm B, not E1d, because E1d erases a direction rather than adding rows. "
                    "Other writers = X5 'N_rw_both': A + 64 security-worded rewrites of the 33 harmless training prompts by two other AI writers "
                    "(31 + 33 rows). Own writer, other prompts = X5c part 1 'rows_other_fold_security': A + the 24 harmless security-worded test rows "
                    "of one fold of test families (own authoring process, prompts not in training), scored on the other fold's 24 families; "
                    "mean over 100 random splits x 2 folds. AI writers = X7 'rows_all_both': A + 209 AI-written, AI-checked harmless "
                    "security-worded rows on other prompts. FRR = X17 'A+375': A + 375 CyberSecEval false-refusal (FRR) questions, mean over 20 "
                    "random FRR splits.")
f.define("b: y", "Flag rate (probability of harmful >= 0.5, i.e. log-odds >= 0) on the held-out half of FRR (375 rows per split), pooled read-out, "
                 "mean over 20 splits; error bars = min-max over the splits (A+375 is 0.0 in every split, so it has no bar or error bar).")
f.note("Bars in (a) are point values: X5 has bootstrap intervals for B and N_rw_both, X5c percentile ranges over splits, X17 min-max over splits, "
       "and X7 none, so no intervals are drawn; all are in the source files.")
f.note("The rows added differ in number (24 to 375), so (a) compares kinds of material, not equal amounts. The 24-row bar is scored on 24 test "
       "families per fold, the others on all 48.")
f.note("M1 (runs/exploratory-2026-11-29/m1-repairs) is at the last user-content token, not the pooled read-out, so it is not used here; at the "
       "pooled read-out arm B is the reference arm of X5, X7 and X17, and the three files agree exactly (checked).")
alt = {m: 100 * X5C["models"][m][SITE]["part2_3_4"]["recovered_share_mean"]["rows_own_other16"] for m in CORE}
f.values["alternative_not_drawn_own_writer_rows_own_other16_percent"] = alt
f.note("Alternative for the own-writer bar, not drawn: X5c part 2 'rows_own_other16' (A trained on 17 families plus 16 own rows from the other 16 "
       "training families) = " + " / ".join(f"{alt[m]:.1f}" for m in CORE) + "% for Qwen3-4B / Qwen2.5-7B / Llama 3.1 8B "
       "(values in plotted_values); it uses half the training families.")
f.note("Colours = model; hatch = model (none / diagonal / dots) for greyscale.")
f.save(fig)
