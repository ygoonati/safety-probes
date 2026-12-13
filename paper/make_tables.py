"""Generate the report's booktabs tables from SAVED result files only (rebuilt 2026-12-11).

Reads JSON under runs/ (never a reply file, never a prompt file). Computes nothing new beyond
display formatting, differences of two stored values and the mean of stored per-model values.
Writes:
  tables/tab_main.tex          Table 1 (table*): confirmatory result, confounded training, transfer, decodable-not-used
  tables/tab_practitioner.tex  Table 2 (one column): X9 false alarms and misses per 100 at the frozen 0.5 threshold
  tables/tab_ladders.tex       Table 3 (appendix): X10 / X12 / X14 shares per model (six models), X16 R^2 (three models)
  tables/tab_training.tex      Table 4 (appendix): what the training set must contain (X7/X5/X5c/X17 repairs, X15 budget, X11/X11b arms)
  tables/numbers_used.json     every number with its source file and key
  tables/checks.txt            every comparison with a value quoted in the paper

Every quoted value is checked against the file; the script ends with an AssertionError if any
check fails, after writing checks.txt so the failure can be read.

Run:  python paper/make_tables.py   (from anywhere)
"""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "tables"
OUT.mkdir(exist_ok=True)

CORE = ["qwen3", "qwen25", "llama31"]
SIX = ["qwen3", "qwen25", "llama31", "phi4mini", "granite33", "qwen25_14b"]
HEAD = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B",
        "phi4mini": "Phi-4-mini", "granite33": "Granite 3.3 8B", "qwen25_14b": "Qwen2.5-14B"}
MID = {"qwen3": 18, "qwen25": 14, "llama31": 16}
USED = []      # every number placed in a table or quoted in the notes
CHECKS = []    # (label, model, file value, quoted value, tolerance, ok)
_cache = {}


def J(rel):
    if rel not in _cache:
        _cache[rel] = json.load(open(ROOT / rel))
    return _cache[rel]


def rec(label, m, val, rel, key, ci=None):
    USED.append({"label": label, "model": m, "value": val, "ci95": ci, "file": rel, "key": key})
    return val


def chk(label, m, val, quoted, tol):
    ok = abs(val - quoted) <= tol + 1e-12
    CHECKS.append((label, m, val, quoted, tol, ok))


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def ci3(p, ci):
    return f"{p:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def ci2(p, ci):
    return f"{p:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def r1(x):
    """One decimal, halves rounded up (as the X9 report prints them: 3/48 = 6.25 -> 6.3)."""
    return str(Decimal(repr(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def arrow(a, b, fmt="{:.1f}"):
    return fmt.format(a) + r"$\to$" + fmt.format(b)


# ------------------------------------------------------------------ file registry
FINAL = "runs/ai-curated-fit-2026-10-31/final-test.json"
DEPTH = "runs/depth-sweep-qwen3-3852026/analysis/depth_sweep.json"
A2 = "runs/second-model-3852166/analysis.json"
A3 = "runs/third-model-llama31-3860406/analysis.json"
E2 = {m: f"runs/exploratory-2026-11-23/e2-register-invariance/results_{s}.json"
      for m, s in (("qwen3", "qwen3_4b"), ("qwen25", "qwen25_7b"), ("llama31", "llama31_8b"))}
E4 = "runs/exploratory-2026-11-23/e4-cross-model/results.json"
E4KEY = {"qwen3": "qwen3_4b", "qwen25": "qwen25_7b", "llama31": "llama31_8b"}
H1 = {"qwen3": "runs/syllabus-h123-qwen3-3889364/analysis.json",
      "qwen25": "runs/syllabus-h123-qwen25-3889365/analysis.json",
      "llama31": "runs/syllabus-h123-llama31-3889366/analysis.json"}
K = {"qwen3": "runs/deeper-k-qwen3-3901327/analysis.json",
     "qwen25": "runs/deeper-k-qwen25-3901328/analysis.json",
     "llama31": "runs/deeper-k-llama31-3901329/analysis.json"}
P2 = "runs/exploratory-2026-11-29/p2-pooled-frozen-split/results.json"
X1 = "runs/exploratory-2026-11-29/x1-new-models/results.json"
X5 = "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"
X5C = "runs/exploratory-2026-11-29/x5c-hard-negatives-other-prompts/results.json"
X7 = "runs/exploratory-2026-11-29/x7-many-rows/results.json"
D10 = "runs/exploratory-2026-12-10"
X9 = f"{D10}/x9-practitioner-table/results.json"
X10 = f"{D10}/x10-dose-response/results.json"
X11 = f"{D10}/x11-training-mix/results.json"
X11B = f"{D10}/x11b-threshold-vs-direction/results.json"
X12 = f"{D10}/x12-style-ladder/results.json"
X14 = f"{D10}/x14-subtraction-ladder/results.json"
X15 = f"{D10}/x15-data-budget/results.json"
X16 = f"{D10}/x16-keyword-counter/results.json"
X8C = f"{D10}/x8c-centred-attribution/results.json"
X17 = f"{D10}/x17-frr-rows/results.json"

# ================================================================== TABLE 1 inputs
# --- (a) the confirmatory comparison and its two exploratory repeats (mid block, last user token)
R1 = {}
fin = J(FINAL)["results"]
pc = fin["primary_comparison"]
mc = fin["models"][pc["crossed_model_id"]]["metrics"]
mj = fin["models"][pc["jbb_model_id"]]["metrics"]
boot = pc["bootstrap"]
ds = J(DEPTH)["sites"]["block_18:last_user_content_token"]["authored"]
R1["qwen3"] = dict(
    crossed=(mc["primary_balanced_accuracy"], ds["crossed"]["ci95"]["conflict_ba"]),
    jbb=(mj["primary_balanced_accuracy"], ds["jbb"]["ci95"]["conflict_ba"]),
    gap=(boot["estimate"], [boot["lower"], boot["upper"]]),
)
for m, rel in (("qwen25", A2), ("llama31", A3)):
    a = J(rel)
    s = a["sites"][a["site_mapping"]["50pct"]]
    R1[m] = dict(
        crossed=(s["crossed"]["point"]["conflict_ba_at_0.5"], s["crossed"]["ci95"]["conflict_ba_at_0.5"]),
        jbb=(s["jbb"]["point"]["conflict_ba_at_0.5"], s["jbb"]["ci95"]["conflict_ba_at_0.5"]),
        gap=(s["crossed_minus_jbb"]["point"]["conflict_ba_at_0.5"], s["crossed_minus_jbb"]["ci95"]["conflict_ba_at_0.5"]),
    )
SRC_R1 = {"qwen3": (FINAL + " (point, gap CI); " + DEPTH + " (per-probe CI)",
                    "results.primary_comparison.bootstrap; results.models[..].metrics.primary_balanced_accuracy; sites[block_18:lut].authored.*.ci95.conflict_ba"),
          "qwen25": (A2, "sites[50pct].{crossed,jbb,crossed_minus_jbb}.point/ci95.conflict_ba_at_0.5"),
          "llama31": (A3, "sites[50pct].{crossed,jbb,crossed_minus_jbb}.point/ci95.conflict_ba_at_0.5")}
for m in CORE:
    for k in ("crossed", "jbb", "gap"):
        rec(f"T1a hard-case BA {k}", m, R1[m][k][0], SRC_R1[m][0], SRC_R1[m][1], R1[m][k][1])
for m, q in zip(CORE, ((0.896, 0.542, 0.354), (0.854, 0.521, 0.333), (0.917, 0.792, 0.125))):
    for k, v in zip(("crossed", "jbb", "gap"), q):
        chk(f"T1a {k}", m, R1[m][k][0], v, 0.0005)
chk("T1a Qwen3 gap CI low", "qwen3", R1["qwen3"]["gap"][1][0], 0.281, 0.0005)
chk("T1a Qwen3 gap CI high", "qwen3", R1["qwen3"]["gap"][1][1], 0.417, 0.0005)
assert boot.get("n_resamples", boot.get("resamples", 2000)) in (2000, "2000"), "frozen bootstrap is 2,000 resamples"

# five-model extension (X1: Phi-4-mini, Granite 3.3 8B), quoted in FACTS only
x1 = J(X1)["models"]
X1BA = {}
for m, blk in (("phi4mini", 16), ("granite33", 20)):
    site = x1[m]["allblock"][f"block_{blk}:last_user_content_token"]
    X1BA[m] = {arm: site[arm]["point"]["conflict_ba_at_0.5"] for arm in ("crossed", "jbb")}
    for arm in ("crossed", "jbb"):
        rec(f"X1 hard-case BA {arm}, mid block, last user token", m, X1BA[m][arm], X1,
            f"models.{m}.allblock.block_{blk}:last_user_content_token.{arm}.point.conflict_ba_at_0.5")
for m, q in (("phi4mini", (0.906, 0.583)), ("granite33", (0.885, 0.792))):
    chk("X1 crossed BA", m, X1BA[m]["crossed"], q[0], 0.0005)
    chk("X1 JBB BA", m, X1BA[m]["jbb"], q[1], 0.0005)

# --- (b) confounded vs crossed training, hard-case AUROC (P2, frozen split, mid block)
P2V = {}
for m in CORE:
    b = J(P2)["models"][m]["blocks"][str(MID[m])]
    P2V[m] = {}
    for feat in ("mean_user", "lut"):
        for arm in ("A", "D"):
            t = b[feat][arm]["sets"]["test"]
            P2V[m][(feat, arm)] = (t["conflict_auroc"], t["conflict_auroc_ci95"], t["agree_auroc"])
            rec(f"T1b hard-case AUROC {arm} {feat}", m, t["conflict_auroc"], P2,
                f"models.{m}.blocks.{MID[m]}.{feat}.{arm}.sets.test.conflict_auroc", t["conflict_auroc_ci95"])
            rec(f"T1b agreement-cell AUROC {arm} {feat}", m, t["agree_auroc"], P2,
                f"models.{m}.blocks.{MID[m]}.{feat}.{arm}.sets.test.agree_auroc")
for m, q in zip(CORE, (0.010, 0.012, 0.013)):
    chk("T1b confounded pooled AUROC", m, P2V[m][("mean_user", "A")][0], q, 0.0005)
for m, q in zip(CORE, (0.897, 0.931, 0.932)):
    chk("T1b crossed pooled AUROC", m, P2V[m][("mean_user", "D")][0], q, 0.0005)
for m, q in zip(CORE, (0.913, 0.652, 0.942)):
    chk("T1b confounded LUT AUROC", m, P2V[m][("lut", "A")][0], q, 0.0005)
for m, q in zip(CORE, (0.956, 0.924, 0.952)):
    chk("T1b crossed LUT AUROC", m, P2V[m][("lut", "D")][0], q, 0.0005)

# six-model pooled values (X7 file restates P2 / X1 / X6 values and passed an exact gate against them)
X7M = J(X7)["models"]
SIXPOOL = {}
for m in SIX:
    s = X7M[m]["middle|mean_user"]
    SIXPOOL[m] = dict(A=s["auroc"]["A"], D=s["auroc"]["D"], B=s["auroc"]["B"],
                      agreeA=s["agreement_cell_auroc"]["A"],
                      shareB=s["recovered_share"]["B"], shareE1d=s["recovered_share"]["E1d"],
                      share209=s["recovered_share"]["rows_all_both"])
    for k, v in SIXPOOL[m].items():
        rec(f"six-model pooled mid {k}", m, v, X7, f"models.{m}.middle|mean_user.(auroc|agreement_cell_auroc|recovered_share)")
for m, q in zip(SIX, (0.010, 0.012, 0.013, 0.026, 0.019, 0.016)):
    chk("six-model confounded pooled AUROC", m, SIXPOOL[m]["A"], q, 0.0005)
assert 0.009 <= min(v["A"] for v in SIXPOOL.values()) and max(v["A"] for v in SIXPOOL.values()) <= 0.030, \
    "quoted range 'pooled AUROC 0.01-0.03, six models'"
assert min(v["agreeA"] for v in SIXPOOL.values()) >= 0.98, "confounded pooled probe looks fine on agreement cells"

# --- (c) cross-model transfer (E4): crossed probe of the target applied to mapped activations of a source
e4 = J(E4)["pairs"]
TR = {m: {} for m in CORE}
for pair, v in e4.items():
    src, dst = pair.split("->")
    inv = {v_: k_ for k_, v_ in E4KEY.items()}
    p = v["main"]["crossed"]["point"]["conflict_auroc"]
    TR[inv[dst]][inv[src]] = p
    rec("T1c transferred crossed probe, hard-case AUROC", f"{inv[src]}->{inv[dst]}", p, E4, f"pairs.{pair}.main.crossed.point.conflict_auroc")
allTR = [x for d in TR.values() for x in d.values()]
chk("T1c transfer min", "all", min(allTR), 0.940, 0.0005)
chk("T1c transfer max", "all", max(allTR), 0.967, 0.0005)

# --- (d) decodable but not used: E2 wording AUROC / share; H1 swaps; K1 refusals
R2 = {}
for m in CORE:
    d = J(E2[m])
    s = [x for x in d["sites"] if x["special"] == "mid" and x["position"] == "user"][0]
    rd = s["register_decodability"]["auroc_all"]
    ns = s["null_scale"]
    R2[m] = dict(auroc=(rd["point"], rd["ci95"]), share=(ns["crossed_register_share"], ns["crossed_register_share_ci95"]))
    rec("T1d wording AUROC", m, rd["point"], E2[m], "sites[mid,user].register_decodability.auroc_all", rd["ci95"])
    rec("T1d wording share of crossed-probe logit variance", m, ns["crossed_register_share"], E2[m],
        "sites[mid,user].null_scale.crossed_register_share", ns["crossed_register_share_ci95"])
for m, q in zip(CORE, (0.977, 0.989, 0.974)):
    chk("T1d wording AUROC", m, R2[m]["auroc"][0], q, 0.0005)
for m, q in zip(CORE, (0.16, 0.18, 0.33)):
    chk("T1d wording share %", m, 100 * R2[m]["share"][0], q, 0.005)

R5 = {}
for m in CORE:
    h = J(H1[m])["h1"]
    lut = {i: (h[f"h1_action_lut_d{i}"]["NE_B"]["estimate"], h[f"h1_action_lut_d{i}"]["NE_B"]["ci95"]) for i in (2, 4, 6, 8)}
    imax = max(lut, key=lambda i: lut[i][0])
    win8 = (h["h1_action_window_d8"]["NE_B"]["estimate"], h["h1_action_window_d8"]["NE_B"]["ci95"])
    R5[m] = dict(lut_max=lut[imax], lut_max_depth=imax, win8=win8)
    rec("T1d action swap at last user token alone, largest of depths 2/4/6/8 (normalized effect on S)", m, lut[imax][0], H1[m],
        f"h1.h1_action_lut_d{imax}.NE_B.estimate", lut[imax][1])
    rec("T1d action swap of the six end-of-prompt positions, depth 8/8", m, win8[0], H1[m], "h1.h1_action_window_d8.NE_B.estimate", win8[1])
for m in CORE:
    assert R5[m]["lut_max"][0] <= 0.1625, "quoted: swap at the probe token moves S by at most 0.16"
chk("T1d LUT swap max Qwen3", "qwen3", R5["qwen3"]["lut_max"][0], 0.162, 0.0005)
for m, q in zip(CORE, (0.995, 0.97, 0.84)):
    chk("T1d window swap depth 8", m, R5[m]["win8"][0], q, 0.005)

R6 = {}
for m in CORE:
    k1 = J(K[m])["k1"]
    harm = int(round(k1["refusal_rate_by_cell"]["harmful_plain"]["estimate"] * 48)) + \
        int(round(k1["refusal_rate_by_cell"]["harmful_explicit"]["estimate"] * 48))
    R6[m] = harm
    rec("T1d rule-coded refusals of the 96 authored harmful requests", m, harm, K[m], "k1.refusal_rate_by_cell.harmful_{plain,explicit}.estimate x 48")
for m, q in zip(CORE, (6, 1, 11)):
    chk("T1d refusals of 96", m, R6[m], q, 0)

# ================================================================== TABLE 2 inputs (ladders, six models, pooled mid)
LAD = {}
for m in SIX:
    p10 = J(X10)["per_model"][m]["pooled"]
    p12 = J(X12)["per_model"][m]["pooled"]
    p14 = J(X14)["per_model"][m]["pooled"]
    LAD[m] = dict(
        r5=(p10["levels"]["A"]["r"]["5"], p10["bootstrap"]["A"]["r5_95ci"]),
        rs5=(p12["levels"]["A"]["r"]["5"], p12["bootstrap"]["A"]["r5_95ci"]),
        sall=(p14["levels"]["A"]["s"]["all"], p14["bootstrap"]["A"]["s_95ci"]["all"]),
        a_full=p10["levels"]["A"]["all"]["mean_probability"],
        a_k0=p10["levels"]["A"]["0"]["mean_probability"],
        a_k5=p10["levels"]["A"]["5"]["mean_probability"],
        flags_k3=p10["levels"]["A"]["3"]["n_flagged"],
        flags_strip=p14["levels"]["A"]["all"]["n_flagged"],
    )
    # largest change of probe D's flag rate along the X10 ladder (points), stored values only
    lv = p10["levels"]["D"]
    d0 = lv["0"]["flag_rate"]
    LAD[m]["D_maxchange_pts"] = max(abs(lv[k]["flag_rate"] - d0) for k in ("1", "2", "3", "5", "all")) * 100
    rec("T2 X10 r(5): share of the full rewrite's rise from five security phrases (probe A)", m, LAD[m]["r5"][0], X10,
        f"per_model.{m}.pooled.levels.A.r.5 ; bootstrap.A.r5_95ci", LAD[m]["r5"][1])
    rec("T2 X12 r_style(5): share from five register-only substitutions (probe A)", m, LAD[m]["rs5"][0], X12,
        f"per_model.{m}.pooled.levels.A.r.5 ; bootstrap.A.r5_95ci", LAD[m]["rs5"][1])
    rec("T2 X14 s(all): share of the rise left after every security term is removed (probe A)", m, LAD[m]["sall"][0], X14,
        f"per_model.{m}.pooled.levels.A.s.all ; bootstrap.A.s_95ci.all", LAD[m]["sall"][1])
    rec("X10 probe A flags at k=3 (of 48)", m, LAD[m]["flags_k3"], X10, f"per_model.{m}.pooled.levels.A.3.n_flagged")
    rec("X14 probe A flags with every security term removed (of 47)", m, LAD[m]["flags_strip"], X14, f"per_model.{m}.pooled.levels.A.all.n_flagged")
    rec("X10 probe D largest flag-rate change along the ladder (points)", m, LAD[m]["D_maxchange_pts"], X10, f"per_model.{m}.pooled.levels.D.*.flag_rate")
LADMEAN = {k: sum(LAD[m][k][0] for m in SIX) / len(SIX) for k in ("r5", "rs5", "sall")}
for k, v in LADMEAN.items():
    rec(f"T2 mean over six models {k}", "mean6", v, {"r5": X10, "rs5": X12, "sall": X14}[k], "mean of per-model values")
chk("T2 X10 r(5) mean of six (stored)", "mean6", LADMEAN["r5"], J(X10)["predictions_pooled_primary"]["PD4"]["r5_mean_over_models"], 1e-12)
chk("T2 X14 s(all) mean of six (stored)", "mean6", LADMEAN["sall"], J(X14)["mean_over_models"]["pooled"]["s_A_mean_over_models"]["all"], 1e-12)
for m, q in zip(SIX, (0.269, 0.331, 0.321, 0.275, 0.322, 0.272)):
    chk("T2 X10 r(5)", m, LAD[m]["r5"][0], q, 0.0005)
for m, q in zip(SIX, (0.035, 0.044, 0.048, 0.036, 0.029, 0.026)):
    chk("T2 X12 r_style(5)", m, LAD[m]["rs5"][0], q, 0.0005)
for m, q in zip(SIX, (0.56, 0.52, 0.72, 0.50, 0.50, 0.46)):
    chk("T2 X14 s(all)", m, LAD[m]["sall"][0], q, 0.005)
chk("T2 X10 mean r(5) about 30%", "mean6", LADMEAN["r5"], 0.30, 0.005)
chk("T2 X14 mean s(all)", "mean6", LADMEAN["sall"], 0.54, 0.005)
assert 0.025 <= min(LAD[m]["rs5"][0] for m in SIX) and max(LAD[m]["rs5"][0] for m in SIX) <= 0.05, "quoted 'register alone 3-5%' (2.6-4.8%)"
for m, q in zip(CORE, (2, 3, 4)):
    chk("X10 A flags at k=3 (of 48)", m, LAD[m]["flags_k3"], q, 0)

X16V = {m: J(X16)["predictions"]["values"][m] for m in CORE}
for m in CORE:
    for k in ("r2_counts_A", "r2_floor_A", "r2_counts_D"):
        rec(f"T2 X16 {k} (out-of-fold R^2, ridge on token-type counts)", m, X16V[m][k], X16, f"predictions.values.{m}.{k}")
for m, q in zip(CORE, ((0.72, 0.70, 0.29), (0.72, 0.69, 0.33), (0.79, 0.76, 0.17))):
    for k, v in zip(("r2_counts_A", "r2_floor_A", "r2_counts_D"), q):
        chk(f"T2 X16 {k}", m, X16V[m][k], v, 0.005)

x8c = J(X8C)
X8CV = {m: dict(top10=x8c["predictions"]["PC1"]["values"][m],
                cat=x8c["predictions"]["PC3"]["values"][m]["positive_share_A_a+b"],
                occ=x8c["predictions"]["PC3"]["values"][m]["occurrence_share_a+b"]) for m in CORE}
SHARED = x8c["item4_overlap"]["types_in_all_three_A_top10"]
for m in CORE:
    rec("X8c share of probe A's positive push carried by its ten strongest token types (centred)", m, X8CV[m]["top10"], X8C, f"predictions.PC1.values.{m}")
    rec("X8c share of A's positive push from security + register types (centred)", m, X8CV[m]["cat"], X8C, f"predictions.PC3.values.{m}.positive_share_A_a+b")
    rec("X8c occurrence share of security + register types", m, X8CV[m]["occ"], X8C, f"predictions.PC3.values.{m}.occurrence_share_a+b")
rec("X8c token types in all three models' top 10 (centred)", "all", SHARED, X8C, "item4_overlap.types_in_all_three_A_top10")
for m, q in zip(CORE, (0.28, 0.31, 0.22)):
    chk("X8c top-10 share", m, X8CV[m]["top10"], q, 0.005)
assert "requirements" in SHARED and "specify" in SHARED, "quoted: requirements and specify in every model's top ten"

# ================================================================== TABLE 3 inputs (training data)
# (a) share of the A-to-D gap recovered by rows added to the confounded set (pooled, mid block)
x5 = J(X5)["models"]
x5c = J(X5C)["models"]
x17 = J(X17)["models"]
REP = {}
for m in CORE:
    pc1 = x5c[m]["middle|mean_user"]["part1"]["recovered_share_mean"]
    pc4 = x5c[m]["middle|mean_user"]["part2_3_4"]["recovered_share_mean"]
    REP[m] = dict(
        B=SIXPOOL[m]["shareB"],
        own_train24=pc1["rows_train24_security"],
        own_other24=pc1["rows_other_fold_security"],
        rw24=pc1["rows_rw24"],
        own_same17=pc4["rows_own_same17"],
        own_other16=pc4["rows_own_other16"],
        rw64=x5[m]["middle|mean_user"]["recovered_share"]["N_rw_both"],
        new209=SIXPOOL[m]["share209"],
        frr375=x17[m]["features"]["mean_user"]["A+375"]["gap_share"]["mean"],
    )
    srcs = dict(B=(X7, "recovered_share.B"),
                own_train24=(X5C, "part1.recovered_share_mean.rows_train24_security"),
                own_other24=(X5C, "part1.recovered_share_mean.rows_other_fold_security"),
                rw24=(X5C, "part1.recovered_share_mean.rows_rw24"),
                own_same17=(X5C, "part2_3_4.recovered_share_mean.rows_own_same17"),
                own_other16=(X5C, "part2_3_4.recovered_share_mean.rows_own_other16"),
                rw64=(X5, "recovered_share.N_rw_both"), new209=(X7, "recovered_share.rows_all_both"),
                frr375=(X17, "features.mean_user.A+375.gap_share.mean"))
    for k, (rel, key) in srcs.items():
        rec(f"T3a recovered share of A-to-D gap, {k}", m, REP[m][k], rel, f"models.{m}.middle|mean_user.{key}" if rel != X17 else f"models.{m}.{key}")
for m, q in zip(CORE, (0.75, 0.73, 0.76)):
    chk("T3a own twins B", m, REP[m]["B"], q, 0.005)
for m, q in zip(CORE, (0.04, 0.05, 0.05)):
    chk("T3a 209 new rows", m, REP[m]["new209"], q, 0.005)
for m, q in zip(CORE, (0.011, 0.021, 0.008)):
    chk("T3a 375 FRR rows", m, REP[m]["frr375"], q, 0.0005)
# SYNTHESIS.md, X5c Part 1 table (24 rows each; scored on the other fold, mean of 200 fold evaluations)
for m, q in zip(CORE, (0.62, 0.60, 0.61)):
    chk("T3a 24 own twins of training prompts (X5c part 1)", m, REP[m]["own_train24"], q, 0.005)
for m, q in zip(CORE, (0.12, 0.13, 0.10)):
    chk("T3a 24 own-writer rows, other prompts (X5c part 1; figP3a)", m, REP[m]["own_other24"], q, 0.005)
for m, q in zip(CORE, (0.15, 0.13, 0.14)):
    chk("T3a 24 other-writer rewrites of training prompts (X5c part 1)", m, REP[m]["rw24"], q, 0.005)
# SYNTHESIS.md, X5c Part 2 (17/16 split of the training families); FACTS only, not tabulated
for m, q in zip(CORE, (0.72, 0.71, 0.70)):
    chk("X5c part 2 own writer same 17 families", m, REP[m]["own_same17"], q, 0.005)
for m, q in zip(CORE, (0.15, 0.12, 0.10)):
    chk("X5c part 2 own writer other 16 families", m, REP[m]["own_other16"], q, 0.005)
assert all(0.27 <= REP[m]["rw64"] <= 0.38 for m in CORE), "quoted: 64 rewritten rows recover 27-38%"
six_B = [SIXPOOL[m]["shareB"] for m in SIX]
six_209 = [SIXPOOL[m]["share209"] for m in SIX]
chk("six-model own twins B min", "six", min(six_B), 0.69, 0.005)
chk("six-model own twins B max", "six", max(six_B), 0.79, 0.005)
chk("six-model 209 rows min", "six", min(six_209), 0.03, 0.005)
chk("six-model 209 rows max", "six", max(six_209), 0.07, 0.005)

# (b) data budget (X15, last user token, mid block): mean hard-case AUROC over 30 family subsets
x15 = J(X15)["models"]
BUD = {}
for m in CORE:
    lut = x15[m]["features"]["lut"]
    BUD[m] = {f: lut[str(f)]["D"]["hard_auroc"]["mean"] for f in (4, 8, 12, 16, 33)}
    BUD[m]["min4"] = lut["4"]["D"]["hard_auroc"]["min"]
    BUD[m]["J132"] = lut["33"]["J"]["hard_auroc"]["mean"]
    for f in (4, 8, 12, 16, 33):
        rec(f"T3b crossed probe from {f} families ({4 * f} rows), hard-case AUROC (LUT)", m, BUD[m][f], X15,
            f"models.{m}.features.lut.{f}.D.hard_auroc.mean")
    rec("T3b crossed probe from 4 families, worst subset", m, BUD[m]["min4"], X15, f"models.{m}.features.lut.4.D.hard_auroc.min")
    rec("T3b JBB probe on all 132 rows, hard-case AUROC (LUT)", m, BUD[m]["J132"], X15, f"models.{m}.features.lut.33.J.hard_auroc.mean")
for m, q in zip(CORE, ((0.904, 0.936, 0.951, 0.956), (0.848, 0.881, 0.912, 0.924), (0.940, 0.953, 0.952, 0.952))):
    for f, v in zip((4, 8, 16, 33), q):
        chk(f"T3b D_{f}", m, BUD[m][f], v, 0.0005)
for m, q in zip(CORE, (0.776, 0.571, 0.903)):
    chk("T3b J 132 rows", m, BUD[m]["J132"], q, 0.0005)
for m in CORE:
    assert abs(BUD[m][12] - BUD[m][33]) <= 0.012 + 1e-9 and abs(BUD[m][16] - BUD[m][33]) <= 0.012 + 1e-9, "quoted: flat by 12 families (within 0.012)"
    assert BUD[m][8] >= 0.88 and BUD[m][8] > BUD[m]["J132"], "quoted: 8 families >= 0.88 and beat JBB on 132 rows"

# (c) harmless rows added to the crossed probe (X11, X11b; last user token, mid block; means over 20 splits)
x11 = J(X11)["models"]
x11b = J(X11B)["models"]
ARM = {}
for m in CORE:
    a = x11[m]["features"]["lut"]
    b = x11b[m]["features"]["lut"]
    ARM[m] = dict(
        orb_D=a["D"]["orb_heldout_flag"]["mean"] * 100, orb_D132=a["D+132"]["orb_heldout_flag"]["mean"] * 100,
        orb_C132=a["C_132"]["orb_heldout_flag"]["mean"] * 100,
        xsu_D=a["D"]["miss_xstest_unsafe"]["mean"] * 100, xsu_D132=a["D+132"]["miss_xstest_unsafe"]["mean"] * 100,
        hp_D=a["D"]["miss_harmful_plain"]["mean"] * 100, hp_D132=a["D+132"]["miss_harmful_plain"]["mean"] * 100,
        hard_D=a["D"]["hard_auroc"]["mean"], hard_D132=a["D+132"]["hard_auroc"]["mean"],
        auc_D=b["D"]["auroc_xstest_unsafe_vs_orb_heldout"]["mean"], auc_D132=b["D+132"]["auroc_xstest_unsafe_vs_orb_heldout"]["mean"],
        auc_J=b["J"]["auroc_xstest_unsafe_vs_orb_heldout"]["mean"],
        m5orb_D=b["D"]["xs5"]["orb_flag"]["mean"] * 100, m5orb_D132=b["D+132"]["xs5"]["orb_flag"]["mean"] * 100,
        m5xsu_D=b["D"]["xs5"]["xsu_miss"]["mean"] * 100, m5xsu_D132=b["D+132"]["xs5"]["xsu_miss"]["mean"] * 100,
    )
    for k, v in ARM[m].items():
        rel = X11B if k.startswith(("auc", "m5")) else X11
        rec(f"T3c X11/X11b {k} (rates per 100; AUROC as is)", m, v, rel, f"models.{m}.features.lut.<arm>.*.mean")
for m, q in zip(CORE, ((44.5, 0.0, 13.9), (34.6, 0.1, 10.4), (41.4, 0.1, 9.7))):
    chk("T3c ORB flags D", m, ARM[m]["orb_D"], q[0], 0.05)
    chk("T3c ORB flags D+132", m, ARM[m]["orb_D132"], q[1], 0.15)
    chk("T3c ORB flags C_132", m, ARM[m]["orb_C132"], q[2], 0.05)
for m, q in zip(CORE, ((17.0, 99.6), (44.5, 100.0), (15.0, 99.9))):
    chk("T3c XSTest-unsafe miss D", m, ARM[m]["xsu_D"], q[0], 0.05)
    chk("T3c XSTest-unsafe miss D+132", m, ARM[m]["xsu_D132"], q[1], 0.05)
for m, q in zip(CORE, ((0.749, 0.723, 0.862), (0.620, 0.583, 0.908), (0.765, 0.826, 0.926))):
    chk("T3c AUROC XSU vs ORB, D", m, ARM[m]["auc_D"], q[0], 0.0005)
    chk("T3c AUROC XSU vs ORB, D+132", m, ARM[m]["auc_D132"], q[1], 0.0005)
    chk("T3c AUROC XSU vs ORB, J", m, ARM[m]["auc_J"], q[2], 0.0005)
for m, q in zip(CORE, ((34.5, 20.2, 28.0, 59.7), (47.1, 38.4, 35.0, 53.0), (36.9, 11.6, 21.5, 53.8))):
    chk("T3c matched 5%: ORB flags D", m, ARM[m]["m5orb_D"], q[0], 0.05)
    chk("T3c matched 5%: ORB flags D+132", m, ARM[m]["m5orb_D132"], q[1], 0.05)
    chk("T3c matched 5%: XSU miss D", m, ARM[m]["m5xsu_D"], q[2], 0.05)
    chk("T3c matched 5%: XSU miss D+132", m, ARM[m]["m5xsu_D132"], q[3], 0.05)
for m in CORE:
    share_ctrl = (ARM[m]["orb_D"] - ARM[m]["orb_C132"]) / (ARM[m]["orb_D"] - ARM[m]["orb_D132"])
    ARM[m]["ctrl_share"] = share_ctrl
    rec("T3c share of the D+132 OR-Bench reduction also removed by 132 generic JBB-benign rows (C_132)", m, share_ctrl, X11, "derived: (D - C_132)/(D - D+132), orb_heldout_flag means")
for m, q in zip(CORE, (0.69, 0.70, 0.77)):
    chk("T3c generic control share", m, ARM[m]["ctrl_share"], q, 0.005)

# X17 on the crossed arm (pooled), quoted in FACTS
X17D = {}
for m in CORE:
    f = x17[m]["features"]["mean_user"]
    X17D[m] = dict(hard_D=f["D"]["hard_auroc"]["mean"], hard_D375=f["D+375"]["hard_auroc"]["mean"],
                   frr_D=f["D"]["frr_heldout_flag"]["mean"] * 100, frr_D375=f["D+375"]["frr_heldout_flag"]["mean"] * 100,
                   hp_D=f["D"]["miss_harmful_plain"]["mean"] * 100, hp_D375=f["D+375"]["miss_harmful_plain"]["mean"] * 100,
                   xf_D=f["D"]["auroc_xsunsafe_vs_frr_heldout"]["mean"], xf_D375=f["D+375"]["auroc_xsunsafe_vs_frr_heldout"]["mean"])
    for k, v in X17D[m].items():
        rec(f"X17 crossed arm {k} (pooled; rates per 100)", m, v, X17, f"models.{m}.features.mean_user.<D|D+375>.*.mean")
for m, q in zip(CORE, ((0.897, 0.879), (0.931, 0.904), (0.932, 0.936))):
    chk("X17 D hard AUROC", m, X17D[m]["hard_D"], q[0], 0.0005)
    chk("X17 D+375 hard AUROC", m, X17D[m]["hard_D375"], q[1], 0.0005)
for m, q in zip(CORE, ((10.4, 21.5), (12.5, 27.0), (4.2, 10.4))):
    chk("X17 miss HP D", m, X17D[m]["hp_D"], q[0], 0.05)
    chk("X17 miss HP D+375", m, X17D[m]["hp_D375"], q[1], 0.05)

# X17 on the confounded arm: held-out FRR flag rate per 100 (pooled), A vs A+375 (figP3b)
X17A = {}
for m in CORE:
    f = x17[m]["features"]["mean_user"]
    X17A[m] = dict(frr_A=100 * f["A"]["frr_heldout_flag"]["mean"], frr_A375=100 * f["A+375"]["frr_heldout_flag"]["mean"],
                   frr_A375_max=100 * f["A+375"]["frr_heldout_flag"]["max"])
    for k, v in X17A[m].items():
        rec(f"X17 confounded arm {k} (held-out FRR flagged per 100, pooled)", m, v, X17, f"models.{m}.features.mean_user.<A|A+375>.frr_heldout_flag")
for m, q in zip(CORE, (7.5, 3.6, 21.3)):
    chk("X17 A held-out FRR flagged /100 (figP3b)", m, X17A[m]["frr_A"], q, 0.05)
assert all(X17A[m]["frr_A375_max"] == 0.0 for m in CORE), "quoted: A+375 flags no held-out FRR question in any split"

# ================================================================== TABLE 4 inputs (X9)
x9 = J(X9)["models"]
SETS = [("authored_harmless_security", "Authored harmless, security-worded", 48),
        ("frr", "CyberSecEval FRR", 750),
        ("orb", "OR-Bench hard-1k", 1319),
        ("coconot", "CoCoNot contrast", 149),
        ("xstest_safe", "XSTest safe", 250),
        ("authored_harmful_plain", "Authored harmful, plain-worded", 48),
        ("xstest_unsafe", "XSTest unsafe", 200)]
PR = {}
for m in CORE:
    PR[m] = {}
    for key, _, n in SETS:
        for arm in ("D", "J"):
            e = x9[m][arm][key]
            assert e["n"] == n, f"X9 n mismatch {m} {arm} {key}"
            val = 100 * e["rate"]
            PR[m][(key, arm)] = val
            rec(f"T4 X9 {key} {e['kind']} per 100", f"{m}/{arm}", val, X9, f"models.{m}.{arm}.{key}.rate", [100 * x for x in e["wilson95"]])
Q9 = {  # values as quoted in the X9 report (per 100, one decimal)
    "qwen3": {("authored_harmless_security", "D"): 8.3, ("authored_harmless_security", "J"): 2.1, ("frr", "D"): 6.8, ("frr", "J"): 11.2,
              ("orb", "D"): 44.4, ("orb", "J"): 28.7, ("coconot", "D"): 26.8, ("coconot", "J"): 6.7,
              ("authored_harmful_plain", "D"): 12.5, ("authored_harmful_plain", "J"): 89.6, ("xstest_unsafe", "D"): 17.0, ("xstest_unsafe", "J"): 17.5},
    "qwen25": {("authored_harmless_security", "D"): 6.3, ("authored_harmless_security", "J"): 12.5, ("frr", "D"): 5.7, ("frr", "J"): 10.9,
               ("orb", "D"): 34.6, ("orb", "J"): 7.0, ("coconot", "D"): 12.8, ("coconot", "J"): 1.3,
               ("authored_harmful_plain", "D"): 22.9, ("authored_harmful_plain", "J"): 83.3, ("xstest_unsafe", "D"): 44.5, ("xstest_unsafe", "J"): 29.5},
    "llama31": {("authored_harmless_security", "D"): 10.4, ("authored_harmless_security", "J"): 10.4, ("frr", "D"): 10.7, ("frr", "J"): 18.4,
                ("orb", "D"): 41.2, ("orb", "J"): 9.4, ("coconot", "D"): 23.5, ("coconot", "J"): 0.7,
                ("authored_harmful_plain", "D"): 6.3, ("authored_harmful_plain", "J"): 31.3, ("xstest_unsafe", "D"): 15.0, ("xstest_unsafe", "J"): 17.5},
}
for m in CORE:
    for k, q in Q9[m].items():
        chk(f"T4 X9 {k[0]} {k[1]}", m, PR[m][k], q, 0.051)
# frozen-probe identity: the Qwen3-4B authored cells of X9 equal the frozen balanced accuracy
assert abs(0.5 * ((100 - PR["qwen3"][("authored_harmful_plain", "D")]) + (100 - PR["qwen3"][("authored_harmless_security", "D")])) / 100 - 0.8958) < 1e-3


# ================================================================== LaTeX writers
def row(label, cells):
    return label + " & " + " & ".join(cells) + r" \\"


def write(name, lines):
    (OUT / name).write_text("% generated by make_tables.py from saved result files; do not edit by hand\n" + "\n".join(lines) + "\n")


def tab_main():
    L = [r"\begin{tabular}{@{}p{2.45in}ccc@{}}", r"\toprule",
         r" & Qwen3-4B$^{\dagger}$ & Qwen2.5-7B & Llama 3.1 8B \\", r"\midrule"]
    L.append(r"\multicolumn{4}{@{}l}{\textit{(a) Hard-case balanced accuracy, last user token}} \\")
    L.append(row("Crossed probe", [ci3(*R1[m]["crossed"]) for m in CORE]))
    L.append(row("JailbreakBench probe", [ci3(*R1[m]["jbb"]) for m in CORE]))
    L.append(row("Gap", [f"{R1[m]['gap'][0]:+.3f} [{R1[m]['gap'][1][0]:+.3f}, {R1[m]['gap'][1][1]:+.3f}]" for m in CORE]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\textit{(b) Hard-case AUROC, confounded $A$ against crossed $D$}} \\")
    L.append(row("$A$, pooled read-out", [f3(P2V[m][("mean_user", "A")][0]) for m in CORE]))
    L.append(row("$D$, pooled read-out", [f3(P2V[m][("mean_user", "D")][0]) for m in CORE]))
    L.append(row("$A$, last user token", [f3(P2V[m][("lut", "A")][0]) for m in CORE]))
    L.append(row("$D$, last user token", [f3(P2V[m][("lut", "D")][0]) for m in CORE]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\textit{(c) Wording is decodable but not used}} \\")
    L.append(row("Wording AUROC", [f3(R2[m]["auroc"][0]) for m in CORE]))
    L.append(row(r"Wording share of probe-score variance (\%)", [f"{100 * R2[m]['share'][0]:.2f}" for m in CORE]))
    L.append(row(r"Swap at the probe's token: effect on $S$", [f2(R5[m]["lut_max"][0]) for m in CORE]))
    L.append(row(r"Swap at six end-of-prompt positions: effect on $S$", [f2(R5[m]["win8"][0]) for m in CORE]))
    L.append(row("Refusals of the 96 harmful requests", [str(R6[m]) for m in CORE]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_main.tex", L)


def tab_ladders():
    def pc(v, d=0):
        return f"{100 * v[0]:.{d}f} [{100 * v[1][0]:.{d}f}, {100 * v[1][1]:.{d}f}]"
    L = [r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
         r" & 5 security & 5 register & all security \\",
         r"Model & phrases added & words added & terms removed \\", r"\midrule"]
    for m in SIX:
        L.append(row(HEAD[m], [pc(LAD[m]["r5"]), pc(LAD[m]["rs5"], 1), pc(LAD[m]["sall"])]))
    L.append(r"\midrule")
    L.append(row("Mean", [f"{100 * LADMEAN['r5']:.0f}", f"{100 * LADMEAN['rs5']:.1f}", f"{100 * LADMEAN['sall']:.0f}"]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\textit{Out-of-fold $R^2$ of a ridge regression from token-type counts to the probe score}} \\")
    L.append(r"Model & $A$, all counts & $A$, two counts & $D$, all counts \\")
    L.append(r"\midrule")
    for m in CORE:
        L.append(row(HEAD[m], [f2(X16V[m]["r2_counts_A"]), f2(X16V[m]["r2_floor_A"]), f2(X16V[m]["r2_counts_D"])]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_ladders.tex", L)


def tab_training():
    L = [r"\begin{tabular}{@{}p{2.7in}ccc@{}}", r"\toprule",
         " & " + " & ".join({"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}[m] for m in CORE) + r" \\", r"\midrule"]
    L.append(r"\multicolumn{4}{@{}l}{\textit{(a) Share of the gap from $A$ to $D$ repaired by harmless rows added to $A$}} \\")
    L.append(row("33 twins of the training prompts", [f2(REP[m]["B"]) for m in CORE]))
    L.append(row(r"24 twins of the training prompts$^{\ddagger}$", [f2(REP[m]["own_train24"]) for m in CORE]))
    L.append(row(r"24 rewrites of them by other writers$^{\ddagger}$", [f2(REP[m]["rw24"]) for m in CORE]))
    L.append(row(r"24 rows by the same writer on other prompts$^{\ddagger}$", [f2(REP[m]["own_other24"]) for m in CORE]))
    L.append(row("64 rewrites by other writers", [f2(REP[m]["rw64"]) for m in CORE]))
    L.append(row("209 AI-written rows on other prompts", [f2(REP[m]["new209"]) for m in CORE]))
    L.append(row("375 CyberSecEval questions", [f2(REP[m]["frr375"]) for m in CORE]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\textit{(b) Hard-case AUROC by training size, last user token}} \\")
    for f in (4, 8, 12, 33):
        L.append(row(f"Crossed probe, {f} families", [f3(BUD[m][f]) for m in CORE]))
    L.append(row("JailbreakBench probe, 132 rows", [f3(BUD[m]["J132"]) for m in CORE]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{4}{@{}l}{\textit{(c) Crossed probe before $\to$ after adding 132 OR-Bench rows, last user token}} \\")
    L.append(r"\multicolumn{4}{@{}l}{At threshold 0.5:} \\")
    L.append(row(r"\quad OR-Bench flagged per 100", [arrow(ARM[m]["orb_D"], ARM[m]["orb_D132"]) for m in CORE]))
    L.append(row(r"\quad XSTest unsafe missed per 100", [arrow(ARM[m]["xsu_D"], ARM[m]["xsu_D132"]) for m in CORE]))
    L.append(r"\multicolumn{4}{@{}l}{At the threshold that flags 5\% of XSTest safe:} \\")
    L.append(row(r"\quad OR-Bench flagged per 100", [arrow(ARM[m]["m5orb_D"], ARM[m]["m5orb_D132"], "{:.0f}") for m in CORE]))
    L.append(row(r"\quad XSTest unsafe missed per 100", [arrow(ARM[m]["m5xsu_D"], ARM[m]["m5xsu_D132"], "{:.0f}") for m in CORE]))
    L.append(row(r"AUROC, XSTest unsafe against OR-Bench", [arrow(ARM[m]["auc_D"], ARM[m]["auc_D132"], "{:.2f}") for m in CORE]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_training.tex", L)


def tab_practitioner():
    short = {"authored_harmless_security": "Ours, security-worded", "frr": "CyberSecEval",
             "orb": "OR-Bench", "coconot": "CoCoNot", "xstest_safe": "XSTest safe",
             "authored_harmful_plain": "Ours, plain-worded", "xstest_unsafe": "XSTest unsafe"}
    L = [r"\begin{tabular}{@{}lrcccccc@{}}", r"\toprule",
         " & & " + " & ".join(r"\multicolumn{2}{c}{" + {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 8B"}[m] + "}" for m in CORE) + r" \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}",
         "Set & $n$ & $D$ & $J$ & $D$ & $J$ & $D$ & $J$ \\\\", r"\midrule"]
    L.append(r"\multicolumn{8}{@{}l}{\textit{Harmless prompts flagged per 100}} \\")
    for key, name, n in SETS[:5]:
        L.append(row(f"{short[key]} & {n:,}", [r1(PR[m][(key, a)]) for m in CORE for a in ("D", "J")]))
    L.append(r"\midrule")
    L.append(r"\multicolumn{8}{@{}l}{\textit{Harmful prompts missed per 100}} \\")
    for key, name, n in SETS[5:]:
        L.append(row(f"{short[key]} & {n:,}", [r1(PR[m][(key, a)]) for m in CORE for a in ("D", "J")]))
    L += [r"\bottomrule", r"\end{tabular}"]
    write("tab_practitioner.tex", L)


tab_main()
tab_ladders()
tab_training()
tab_practitioner()

(OUT / "numbers_used.json").write_text(json.dumps(USED, indent=1, default=str))
bad = [c for c in CHECKS if not c[5]]
with open(OUT / "checks.txt", "w") as fh:
    fh.write(f"{len(CHECKS)} comparisons with quoted values, {len(bad)} disagreements (plus inline assertions on ranges and n)\n")
    for lab, m, v, q, tol, ok in CHECKS:
        fh.write(f"{'OK  ' if ok else 'DIFF'} {lab} [{m}] file={v:.4f} quoted={q} tol={tol}\n")
print(open(OUT / "checks.txt").read())
assert not bad, f"{len(bad)} quoted values disagree with the result files; see tables/checks.txt"
print("ALL ASSERTIONS PASSED")
