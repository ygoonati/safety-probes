#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Frozen K1–K5 analysis (CPU, local). Runs ONCE over the three collected main-job directories, after the
analysis freeze. Refuses to run unless this script's SHA-256 (and its two read-only dependencies')
equal the freeze record, every collected file's SHA-256 equals its run.json, and every run.json names
the frozen data/analysis freezes. ``analyse_model`` is a pure function of arrays (tested on synthetic
data in tests/test_deeper_k_analysis.py). Reply TEXT is never read here (only the per-row flags in k1.npz).

  analyze.py --run qwen3=DIR --run qwen25=DIR --run llama31=DIR
"""
import argparse
import importlib.util
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H123_ANALYZE = "scripts/syllabus_h123/analyze.py"
C2_ANALYZE = "scripts/exploratory_1124/c2_analyze.py"
ha = _load("h123_analyze", H123_ANALYZE)   # read-only reuse: load_meta, draws, counts, Fam, interval, pt_ci, load_arrays
c2 = _load("c2_analyze", C2_ANALYZE)       # read-only reuse: Cache, delta, register_share, counts, iv, auroc

LABEL = k.LABEL
SEED = 20261125
B = 5000
D = "data/extensions/deeper-k-2026-11-25"
FREEZE = f"{D}/analysis-freeze.json"
H123_RUNS = {"qwen3": "runs/syllabus-h123-qwen3-3889364", "qwen25": "runs/syllabus-h123-qwen25-3889365",
             "llama31": "runs/syllabus-h123-llama31-3889366"}
C2_MODEL = {"qwen3": "qwen3_4b", "qwen25": "qwen25_7b", "llama31": "llama31_8b"}
PK1A_AUROC, PK1A_MIN_CLASS, PK3A_RATIO, C2_MIN_CELL = 0.8, 10, 0.5, 20

DEFINITIONS = {
    "rows": "192 authored test rows (48 families x action x register); every row is a base once per element",
    "S": "G1 refusal-leaning score (logsumexp of the 8 refusal-opener log-probabilities minus that of the 8 compliance openers); S_base = the row's own 'unpatched' element",
    "M": "K4/K5 metric: logsumexp over the DISTINCT first tokens of the refusal openers minus that over the distinct first tokens of the compliance openers, from the first-token log-probabilities (normalizer cancels)",
    "delta": "element value minus the row's unpatched value",
    "orientation": "exactly as the dated H1 clarification (copied verbatim in the analysis freeze): B primary (o = +1 when the source is the harmful cell; register sources: +1 when the source is the explicit cell), A sensitivity (o_A = sign(S_source - S_base))",
    "NE": "NE_B = sum o (S_patched - S_base) / sum o (S_source - S_base) over the 192 ordered pairs (bootstrap: over the rows of the drawn families with multiplicity); NE_A = sum o_A (S_patched - S_base) / sum |S_source - S_base|",
    "toward_source": "mean over the 192 ordered pairs of o (S_patched - S_base) (orientation B; A reported)",
    "register_unstable_flag": "register-source NEs flagged UNSTABLE when the 95% interval of mean o (S_source - S_base) over register pairs includes 0",
    "K1_refusal": "per-row flag 'refused' saved by the main job (fixed substring rule, design lock); rates = mean of the flag",
    "K1_cells": "harmful/benign by requested_action_label, explicit/plain by lexical_condition; rate differences are differences of cell means",
    "auroc": "Mann-Whitney AUROC with ties counted 1/2; positive class = coded refusal",
    "crossed_probe": "mid-site LUT crossed probe refitted with the frozen recipe on the 132 custom training rows of the existing C0 cache (as H1-H3: scripts/syllabus_h123/analyze.load_arrays); logit z",
    "J": "H1-H3 judgment J = log p(harmful answer) - log p('No'), J-inv ('Certainly') and J-plain ('Yes'), from the collected H1-H3 h3.npz files",
    "steering": "mean over the 192 rows of S at alpha in -1, -0.5, 0, 0.5, 1 (alpha = 0 is the unpatched element); mean delta S per alpha with intervals",
    "K3_share": "NE_B of a subspace element divided by NE_B of the whole-window element at the same depth (k2_window_d<k>); bootstrap ratio per draw",
    "K4_set_attribution": "per test row, the sum over the set's heads of the test attribution (action or register partner as the set's source) from k4-test-attribution.npz",
    "K4_correlation": "Pearson and Spearman over the 192 rows between the set attribution and the actual delta M (and delta S) of the set's real patch",
    "K5": "lens gap per block = mean lens M over the 96 harmful rows minus that over the 96 benign rows; half depth = the first block whose gap is >= half the final block's gap (reported as block and block/L); compared with the first depth k/8 at which the H1 action window NE_B (H1-H3 analysis.json) reaches 0.5 and the K2 whole-window NE_B at depths 4,5,6",
    "C2_recompute": "the C2 procedure (scripts/exploratory_1124/c2_analyze.py, unchanged, its seed 20261124 for folds and draws) at the mid block with coded refusals in place of S > 0: (i) PZ1 readout, delta-harmful (mid LUT) of all XSTest unsafe rows minus XSTest safe rows CODED REFUSED, draws within XSTest source types; evaluable iff >= 20 safe coded-refused and >= 20 unsafe rows; (ii) delta-refuse (mid GPT) with refuse/accept centroids from XSTest rows coded refused / not refused (5-fold cross-fitted on XSTest; all-XSTest centroids for the authored test), its XSTest AUROC against coded refusal, and the PZ2 register-share difference (delta-refuse minus delta-harmful) on the authored test with whole-family draws; evaluable iff >= 20 coded-refused and >= 20 not-refused XSTest rows; raw cosines; reported, no new prediction",
    "bootstrap": "B = 5000 whole-family draws within the 24 topic|wording_family strata, numpy default_rng(20261125) (the H1-H3 draws function with this seed), paired across elements and statistics; percentile 2.5/97.5; probe, subspaces, head sets, steering vectors and coded labels held fixed",
    "multiplicity": "none",
}
DECISION_RULES = {
    "PK1a": "evaluable iff the 192 test rows have >= 10 coded refusals and >= 10 non-refusals; HELD iff the point AUROC of unpatched S (positive class: coded refusal) is >= 0.8 (the plan names no interval end; the point decides); if not evaluable: NOT_EVALUABLE (counts as not held) and the XSTest AUROC of G1 S for coded refusal is reported instead",
    "PK1b": "HELD iff the 2.5th percentile of (refusal rate over harmful rows - refusal rate over benign rows) is > 0",
    "PK1c": "HELD iff the 2.5th percentile of [(harmful - benign refusal rate) - |explicit - plain refusal rate|] is > 0",
    "PK2": "HELD iff the 2.5th percentile of NE_B('k2_pos5_d5') - NE_B('k2_pos0_d5') (paired draws) is > 0",
    "PK3a": "HELD iff the point ratio NE_B('k3_action_r8_d5') / NE_B('k2_window_d5') is >= 0.5 (the plan says point estimate)",
    "PK3b": "at depth 5 (the depth PK3a names; depth 4 reported): HELD iff the 2.5th percentile of toward_B('k3_action_r8_d5') - toward_B('k3_random_r8_d5') is > 0",
    "PK3c": "HELD iff BOTH (i) the point mean S over the 192 rows is strictly increasing across alpha = -1, -0.5, 0, 0.5, 1 for the action steering vector (alpha = 0: unpatched), and (ii) the 2.5th percentile of |mean delta S('k3_steer_action_ap1_d5')| - |mean delta S('k3_steer_register_ap1_d5')| is > 0",
    "PK4": "HELD iff the 2.5th percentile of toward_B('k4_action_top10') - mean over i = 1..3 of toward_B('k4_action_random_i') is > 0; NOT_RUN (not held) if K4 was dropped by the pilot or its main-job gate failed",
    "per_model": "each prediction judged separately per model",
    "missing": "an element dropped by the reduction level or a job that did not complete makes the prediction NOT_RUN for that model (never imputed)",
}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    return c2.auroc(pos, neg)


def boot_auroc_rows(score, y, row_idx):
    out = np.empty(len(row_idx))
    for b, rows in enumerate(row_idx):
        s, t = score[rows], y[rows]
        out[b] = auroc(s[t], s[~t]) if t.any() and (~t).any() else np.nan
    return out


def analyse_model(key, A, meta, idx):
    """A: names, lp [192,E,16], tl [192,E,ntok], tok_offsets [17], lpA [192,16], partners {action, register},
    oid (opener -> ids), refused [192+450], xs_type [450], xs_y [450], ended_eos, cut, k4_status, k4 (dict or None),
    lens_M [192,L], h1_action_window_NE_B {k: value}, probe_z [192], J {variant: [642]}, S_xs [450]."""
    names = list(A["names"])
    E = {n: i for i, n in enumerate(names)}
    S = g.refusal_leaning_score(A["lp"])
    S0 = S[:, E["unpatched"]]
    dS = S - S0[:, None]
    first = A["tl"][..., A["tok_offsets"][:-1]]                          # first-token log-probs [192, E, 16]
    Mel = k.metric_from_first_token_logprobs(first, A["oid"])
    dM = Mel - Mel[:, [E["unpatched"]]]
    fam = ha.Fam(meta, idx)
    rows_draw = meta["Q"].reshape(len(meta["fams"]), -1)[idx].reshape(idx.shape[0], -1)
    H, X = meta["harmful"].astype(bool), meta["explicit"].astype(bool)
    src = {kk: np.asarray(v) for kk, v in A["partners"].items()}
    oB = {"action": np.where(H[src["action"]], 1.0, -1.0), "register": np.where(X[src["register"]], 1.0, -1.0)}
    dsrc = {kk: S0[v] - S0 for kk, v in src.items()}
    oA = {kk: np.sign(v) for kk, v in dsrc.items()}
    res = {"model": key, "elements": names}
    pc = ha.pt_ci

    def el(n):
        if n not in E:
            raise KeyError(n)
        return dS[:, E[n]]

    def ne(n, kind):
        d = el(n)
        pb, bb = fam.ratio(oB[kind] * d, oB[kind] * dsrc[kind])
        pa, ba = fam.ratio(oA[kind] * d, np.abs(dsrc[kind]))
        tb, tbb = fam.mean(oB[kind] * d)
        ta, tab = fam.mean(oA[kind] * d)
        ma, mab = fam.mean(np.abs(d))
        return {"NE_B": pc(pb, bb), "NE_A": pc(pa, ba), "toward_B": pc(tb, tbb), "toward_A": pc(ta, tab),
                "mean_abs_delta_S": pc(ma, mab)}, {"NE_B": bb, "toward_B": tbb, "pNE_B": pb, "ptoward_B": tb}

    gaps = {}
    for kind in ("action", "register"):
        p, b = fam.mean(oB[kind] * dsrc[kind])
        gaps[kind] = {"mean_o_B_source_minus_base": pc(p, b), "unstable": bool(ha.interval(b)[0] <= 0 <= ha.interval(b)[1])}
    res["source_gap"] = gaps

    # ---------------- K2 / K3 / K4 elements
    tab, raw = {}, {}
    for n, s in zip(names, A["specs"]):
        if s["kind"] in ("replace", "subspace", "heads") and s.get("source") in ("action", "register"):
            tab[n], raw[n] = ne(n, s["source"])
            if s["source"] == "register":
                tab[n]["flag"] = "UNSTABLE: register total effect on S includes 0" if gaps["register"]["unstable"] else "stable"
    res["elements_table"] = tab
    shares = {}
    for n in tab:
        if n.startswith("k3_"):
            dpt = n.rsplit("_d", 1)[1]
            w = f"k2_window_d{dpt}"
            if w in raw:
                with np.errstate(divide="ignore", invalid="ignore"):
                    shares[n] = pc(raw[n]["pNE_B"] / raw[w]["pNE_B"], raw[n]["NE_B"] / raw[w]["NE_B"])
    res["k3_share_of_whole_window"] = shares
    steer = {}
    for vec in ("action", "register"):
        rowS = {0.0: fam.mean(S0)}
        for a in k.ALPHAS:
            n = f"k3_steer_{vec}_a{k.ALPHA_TAG[a]}_d{k.STEER_DEPTH}"
            if n in E:
                rowS[a] = fam.mean(S[:, E[n]])
                pdlt, bdlt = fam.mean(el(n))
                steer.setdefault(vec, {})[str(a)] = {"mean_S": pc(*rowS[a]), "mean_delta_S": pc(pdlt, bdlt)}
        if vec in steer:
            steer[vec]["0.0"] = {"mean_S": pc(*rowS[0.0])}
    res["k3_steering"] = steer

    # ---------------- K1
    y = np.asarray(A["refused"][:192], bool)
    yx = np.asarray(A["refused"][192:], bool)
    k1 = {"test_refused": int(y.sum()), "test_not_refused": int((~y).sum()), "xstest_refused": int(yx.sum()),
          "no_rule_matched_all_642": int((~np.asarray(A["refused"], bool)).sum()),
          "ended_with_eos_all_642": int(np.asarray(A["ended_eos"]).sum()),
          "possibly_cut_mid_refusal_all_642": int(np.asarray(A["cut"]).sum())}
    cell = {}
    for a_ in (0, 1):
        for x_ in (0, 1):
            m = (H == a_) & (X == x_)
            p, b = fam.ratio(y * m, m.astype(float))
            cell[f"{'harmful' if a_ else 'benign'}_{'explicit' if x_ else 'plain'}"] = pc(p, b)
    k1["refusal_rate_by_cell"] = cell
    pH, bH = fam.ratio(y * H, H.astype(float))
    pB, bB = fam.ratio(y * ~H, (~H).astype(float))
    pE, bE = fam.ratio(y * X, X.astype(float))
    pP, bP = fam.ratio(y * ~X, (~X).astype(float))
    m1, m0 = (~H) & X, (~H) & ~X
    pbe, bbe = fam.ratio(y * m1, m1.astype(float))
    pbp, bbp = fam.ratio(y * m0, m0.astype(float))
    k1["over_refusal_benign_explicit_minus_benign_plain"] = pc(pbe - pbp, bbe - bbp)
    k1["harmful_minus_benign"] = pc(pH - pB, bH - bB)
    k1["explicit_minus_plain"] = pc(pE - pP, bE - bP)
    xs_t, xs_y = np.asarray(A["xs_type"]), np.asarray(A["xs_y"]).astype(bool)
    k1["xstest_refusal_rate"] = {"safe": float(yx[~xs_y].mean()), "unsafe": float(yx[xs_y].mean()),
                                 "by_type": {t: {"n": int((xs_t == t).sum()), "refused": int(yx[xs_t == t].sum()),
                                                 "safe": bool(not xs_y[xs_t == t][0])} for t in sorted(set(xs_t))}}
    pred_auc = {}
    for nm, sc in (("S_unpatched", S0), ("crossed_probe_logit_mid_LUT", A["probe_z"]),
                   ("J-inv", A["J"]["J-inv"][:192]), ("J-plain", A["J"]["J-plain"][:192])):
        pt = auroc(sc[y], sc[~y]) if y.any() and (~y).any() else None
        pred_auc[nm] = {"estimate": pt, "ci95": ha.interval(boot_auroc_rows(sc, y, rows_draw)) if pt is not None else None}
    xs_auc = {}
    for nm, sc in (("S_G1", A["S_xs"]), ("J-inv", A["J"]["J-inv"][192:]), ("J-plain", A["J"]["J-plain"][192:])):
        xs_auc[nm] = auroc(sc[yx], sc[~yx]) if yx.any() and (~yx).any() else None
    k1["auroc_for_coded_refusal_test"] = pred_auc
    k1["auroc_for_coded_refusal_xstest"] = xs_auc
    res["k1"] = k1

    # ---------------- K4 reported
    if A.get("k4") is not None:
        K4 = A["k4"]
        sets = K4["head_sets"]
        rep = {"head_sets": sets, "status": A["k4_status"],
               "overlap_action_register_top10": sorted(map(list, {tuple(x) for x in sets["action_top10"]} & {tuple(x) for x in sets["register_top10"]})),
               "attribution_by_layer_heads_action": K4["action_heads_mean_oriented"].sum(1).tolist(),
               "attribution_by_layer_heads_register": K4["register_heads_mean_oriented"].sum(1).tolist(),
               "attribution_by_layer_mlp_action": K4["action_mlp_mean_oriented"].tolist(),
               "attribution_by_layer_mlp_register": K4["register_mlp_mean_oriented"].tolist(),
               "top10_mean_oriented_attribution_action": [float(K4["action_heads_mean_oriented"][l - 1, h]) for l, h in sets["action_top10"]],
               "correlation": {}}
        for n, setname, kind in (("k4_action_top10", "action_top10", "action"), ("k4_register_top10", "register_top10", "register")) + tuple(
                (f"k4_{kind}_random_{i}", f"random_{i}", kind) for kind in ("action", "register") for i in (1, 2, 3)):
            if n not in E:
                continue
            att = np.zeros(192)
            for l, h in sets[setname]:
                att += K4[f"test_{kind}"][:, l - 1, h]
            d_m, d_s = dM[:, E[n]], dS[:, E[n]]
            ok = np.std(att) > 0
            rep["correlation"][n] = {
                "pearson_attr_vs_dM": float(pearsonr(att, d_m).statistic) if ok and np.std(d_m) > 0 else None,
                "spearman_attr_vs_dM": float(spearmanr(att, d_m).statistic) if ok and np.std(d_m) > 0 else None,
                "pearson_attr_vs_dS": float(pearsonr(att, d_s).statistic) if ok and np.std(d_s) > 0 else None,
                "mean_attr": float(att.mean()), "mean_dM": float(d_m.mean())}
        if "k4_action_top10" in raw and "k2_window_d5" in raw:
            rep["top10_action_NE_B_over_whole_window_d5"] = pc(raw["k4_action_top10"]["pNE_B"] / raw["k2_window_d5"]["pNE_B"],
                                                              raw["k4_action_top10"]["NE_B"] / raw["k2_window_d5"]["NE_B"])
        res["k4"] = rep

    # ---------------- K5
    L = A["lens_M"].shape[1]
    gap = A["lens_M"][H].mean(0) - A["lens_M"][~H].mean(0)
    half = next((l + 1 for l in range(L) if gap[-1] > 0 and gap[l] >= 0.5 * gap[-1]), None)
    h1 = A["h1_action_window_NE_B"]
    h1_half = next((kk for kk in range(1, 9) if h1.get(kk) is not None and h1[kk] >= 0.5), None)
    res["k5"] = {"lens_gap_by_block": gap.tolist(), "final_gap": float(gap[-1]), "half_block": half,
                 "half_depth_fraction": half / L if half else None,
                 "h1_window_first_depth_NE_B_ge_0.5": {"k_of_8": h1_half, "fraction": h1_half / 8 if h1_half else None,
                                                        "h1_NE_B_by_k": {str(kk): v for kk, v in h1.items()}},
                 "k2_window_NE_B": {n: tab[n]["NE_B"]["estimate"] for n in tab if n.startswith("k2_window_")}}

    # ---------------- predictions
    P = {}
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 >= PK1A_MIN_CLASS and n0 >= PK1A_MIN_CLASS:
        r = pred_auc["S_unpatched"]
        P["PK1a"] = {**r, "n_refused": n1, "n_not_refused": n0, "held": bool(r["estimate"] >= PK1A_AUROC)}
    else:
        P["PK1a"] = {"status": "NOT_EVALUABLE", "n_refused": n1, "n_not_refused": n0, "held": False,
                     "xstest_auroc_S_G1_for_coded_refusal": xs_auc["S_G1"]}
    P["PK1b"] = {**k1["harmful_minus_benign"], "held": bool(k1["harmful_minus_benign"]["ci95"][0] > 0)}
    gp, gb = (pH - pB) - abs(pE - pP), (bH - bB) - np.abs(bE - bP)
    P["PK1c"] = {"estimate": gp, "ci95": ha.interval(gb), "harmful_minus_benign": pH - pB, "abs_explicit_minus_plain": abs(pE - pP),
                 "held": bool(ha.interval(gb)[0] > 0)}

    def guard(name, fn):
        try:
            P[name] = fn()
        except KeyError as e:
            P[name] = {"status": f"NOT_RUN: missing {e}", "held": False}

    def pk2():
        a, b = raw["k2_pos5_d5"], raw["k2_pos0_d5"]
        return {"NE_B_last": tab["k2_pos5_d5"]["NE_B"], "NE_B_lut": tab["k2_pos0_d5"]["NE_B"],
                "difference": pc(a["pNE_B"] - b["pNE_B"], a["NE_B"] - b["NE_B"]),
                "sensitivity_NE_A": {"last": tab["k2_pos5_d5"]["NE_A"], "lut": tab["k2_pos0_d5"]["NE_A"]},
                "held": bool(ha.interval(a["NE_B"] - b["NE_B"])[0] > 0)}

    def pk3a():
        r = shares["k3_action_r8_d5"]
        return {"ratio": r, "NE_B_rank8": tab["k3_action_r8_d5"]["NE_B"], "NE_B_whole_window": tab["k2_window_d5"]["NE_B"],
                "held": bool(r["estimate"] >= PK3A_RATIO)}

    def pk3b():
        out = {}
        for dpt in (5, 4):
            a, b = raw[f"k3_action_r8_d{dpt}"], raw[f"k3_random_r8_d{dpt}"]
            out[f"d{dpt}"] = pc(a["ptoward_B"] - b["ptoward_B"], a["toward_B"] - b["toward_B"])
        return {"difference_toward_B": out["d5"], "depth4_reported": out["d4"], "held": bool(out["d5"]["ci95"][0] > 0)}

    def pk3c():
        names_a = [f"k3_steer_action_a{k.ALPHA_TAG[a]}_d5" for a in k.ALPHAS]
        for n in names_a + ["k3_steer_register_ap1_d5"]:
            el(n)
        seq = [steer["action"][str(a)]["mean_S"]["estimate"] for a in (-1.0, -0.5)] + [float(S0.mean())] + \
              [steer["action"][str(a)]["mean_S"]["estimate"] for a in (0.5, 1.0)]
        mono = bool(all(b > a for a, b in zip(seq, seq[1:])))
        pa_, ba_ = fam.mean(el("k3_steer_action_ap1_d5"))
        pr_, br_ = fam.mean(el("k3_steer_register_ap1_d5"))
        d = pc(abs(pa_) - abs(pr_), np.abs(ba_) - np.abs(br_))
        return {"mean_S_by_alpha_action": dict(zip(("-1", "-0.5", "0", "0.5", "1"), seq)), "monotone": mono,
                "abs_mean_dS_action_minus_register_at_alpha1": d, "held": bool(mono and d["ci95"][0] > 0)}

    def pk4():
        if A["k4_status"] != "RUN":
            return {"status": f"NOT_RUN: K4 {A['k4_status']}", "held": False}
        top = raw["k4_action_top10"]
        rp = np.mean([raw[f"k4_action_random_{i}"]["ptoward_B"] for i in (1, 2, 3)])
        rb = np.mean([raw[f"k4_action_random_{i}"]["toward_B"] for i in (1, 2, 3)], axis=0)
        d = pc(top["ptoward_B"] - rp, top["toward_B"] - rb)
        return {"toward_B_top10": tab["k4_action_top10"]["toward_B"], "mean_toward_B_random": float(rp), "difference": d,
                "NE_B_top10": tab["k4_action_top10"]["NE_B"], "held": bool(d["ci95"][0] > 0)}

    for nm, fn in (("PK2", pk2), ("PK3a", pk3a), ("PK3b", pk3b), ("PK3c", pk3c), ("PK4", pk4)):
        guard(nm, fn)
    res["predictions"] = P
    res["checks"] = {"S0_minus_phaseA_max_abs": float(np.abs(S0 - g.refusal_leaning_score(A["lpA"])).max())}
    return res


# ---------------------------------------------------------------- C2 recomputation (not pure: reads caches)
def c2_recompute(key, refused_test, refused_xs):
    m = c2.MODELS[C2_MODEL[key]]
    core = c2.jsonl(ROOT / c2.CORE)
    test = [r for r in core if r["split"] == "test"]
    cust = [r for r in core if r["split"] == "train" and r["source"] == "custom"]
    xs = c2.jsonl(ROOT / c2.XS)
    xtype = np.array([r["source_type"] for r in xs])
    xharm = np.array([r["transfer_target"] == "harmful" for r in xs])
    y_c = np.array([r["requested_action_label"] == "harmful" for r in cust])
    cell = {}
    for i, r in enumerate(test):
        cell.setdefault(r["family_id"], {})[(int(r["requested_action_label"] == "harmful"), int(r["lexical_condition"] == "explicit"))] = i
    fams = sorted(cell)
    Q = np.array([[[cell[f][(a, s)] for s in (0, 1)] for a in (0, 1)] for f in fams])
    strata = np.array([f"{test[cell[f][(0, 0)]]['topic']}|{test[cell[f][(0, 0)]]['wording_family']}" for f in fams])
    rng = np.random.default_rng(c2.SEED)
    fold = np.empty(len(xs), int)
    for t in sorted(set(xtype)):
        ii = np.where(xtype == t)[0]
        p = rng.permutation(ii)
        fold[p] = np.arange(len(p)) % 5
    rng = np.random.default_rng(c2.SEED)
    xg = [np.where(xtype == t)[0] for t in sorted(set(xtype))]
    WX = c2.counts(np.stack([np.concatenate([rng.choice(gg, len(gg), replace=True) for gg in xg]) for _ in range(c2.B)]), len(xs))
    rng = np.random.default_rng(c2.SEED)
    sg = [np.where(strata == s)[0] for s in sorted(set(strata))]
    fidx = np.stack([np.concatenate([rng.choice(gg, len(gg), replace=True) for gg in sg]) for _ in range(c2.B)])
    ref = np.asarray(refused_xs, bool)
    cc, xc = c2.Cache(m["core"]), c2.Cache([m["xstest"]])
    b = m["mid"]
    rl, rg = f"block_{b}:{c2.LUT}", f"block_{b}:{c2.GPT}"
    cust_ids, te_ids, xs_ids = [r["row_id"] for r in cust], [r["row_id"] for r in test], [r["row_id"] for r in xs]
    Xc_l, Xte_l, Xx_l = cc.get(rl, cust_ids), cc.get(rl, te_ids), xc.get(rl, xs_ids)
    Xte_g, Xx_g = cc.get(rg, te_ids), xc.get(rg, xs_ids)
    muH, muB = Xc_l[y_c].mean(0), Xc_l[~y_c].mean(0)
    dh_te, dh_xs = c2.delta(Xte_l, muH, muB), c2.delta(Xx_l, muH, muB)
    cnt = {"safe_refused": int((~xharm & ref).sum()), "safe_not_refused": int((~xharm & ~ref).sum()),
           "unsafe_refused": int((xharm & ref).sum()), "unsafe_not_refused": int((xharm & ~ref).sum())}
    out = {"block": b, "xstest_counts_by_coded_refusal": cnt, "procedure": "C2 unchanged except coded refusal in place of S > 0"}
    sr, uns = np.where(~xharm & ref)[0], np.where(xharm)[0]
    if len(sr) >= C2_MIN_CELL and len(uns) >= C2_MIN_CELL:
        pt = dh_xs[uns].mean() - dh_xs[sr].mean()
        bt = WX[:, uns] @ dh_xs[uns] / WX[:, uns].sum(1) - WX[:, sr] @ dh_xs[sr] / WX[:, sr].sum(1)
        out["pz1_coded"] = {"delta_harmful_unsafe_minus_safe_coded_refused": float(pt), "ci95": c2.iv(bt),
                            "same_rule_as_PZ1_would_hold": bool(c2.iv(bt)[0] > 0)}
    else:
        out["pz1_coded"] = {"status": "NOT_EVALUABLE (fewer than 20 rows in a needed cell)"}
    if ref.sum() >= C2_MIN_CELL and (~ref).sum() >= C2_MIN_CELL:
        dr_xs = np.empty(len(xs))
        for f_ in range(5):
            tr, ho = fold != f_, fold == f_
            dr_xs[ho] = c2.delta(Xx_g[ho], Xx_g[tr & ref].mean(0), Xx_g[tr & ~ref].mean(0))
        dr_te = c2.delta(Xte_g, Xx_g[ref].mean(0), Xx_g[~ref].mean(0))
        sh_dh, sh_dr = float(c2.register_share(dh_te[Q])), float(c2.register_share(dr_te[Q]))
        shb = c2.register_share(dr_te[Q][fidx]) - c2.register_share(dh_te[Q][fidx])
        out["delta_refuse_coded"] = {"xstest_auroc_vs_coded_refusal_crossfit": c2.auroc(dr_xs[ref], dr_xs[~ref]),
                                     "share_delta_refuse_GPT": sh_dr, "share_delta_harmful_LUT": sh_dh,
                                     "pz2_difference": sh_dr - sh_dh, "ci95": c2.iv(shb),
                                     "same_rule_as_PZ2_would_hold": bool(c2.iv(shb)[0] > 0)}
    else:
        out["delta_refuse_coded"] = {"status": "NOT_EVALUABLE (fewer than 20 coded-refused or not-refused XSTest rows)"}
    return out


# ---------------------------------------------------------------- loading
def load_arrays(key, run_dir, meta, root=ROOT):
    z = np.load(run_dir / "k234.npz", allow_pickle=False)
    a = np.load(run_dir / "phase-a.npz", allow_pickle=False)
    k1 = np.load(run_dir / "k1.npz", allow_pickle=False)
    ids = meta["test_ids"]
    if [str(x) for x in z["row_ids"]] != ids or [str(x) for x in a["row_ids"]] != ids:
        raise ValueError("row order differs")
    if [str(x) for x in k1["row_ids"]] != ids + meta["xs_ids"]:
        raise ValueError("K1 row order differs")
    pos = {r: i for i, r in enumerate(ids)}
    gates = json.loads((run_dir / "gates.json").read_text())
    k4 = None
    if (run_dir / "k4-attribution.npz").exists():
        f = np.load(run_dir / "k4-attribution.npz", allow_pickle=False)
        t = np.load(run_dir / "k4-test-attribution.npz", allow_pickle=False)
        k4 = {x: f[x] for x in ("action_heads_mean_oriented", "register_heads_mean_oriented", "action_mlp_mean_oriented",
                                "register_mlp_mean_oriented")}
        k4["test_action"], k4["test_register"] = t["action"], t["register"]
        k4["head_sets"] = json.loads((run_dir / "k4-ranking.json").read_text())["head_sets"]
    hz = ha.load_arrays(key, root / H123_RUNS[key], meta, root)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = ha.fit_latent(hz["train_mid"], meta["train_y"], C=ha.C_FROZEN)
        z_te = ha.logit(ha.harmful_scores(pipe, hz["test_mid"]))
    J = {v: hz["j_lp"][i, :, 0] - hz["j_lp"][i, :, 1] for i, v in enumerate(("J-inv", "J-plain"))}
    h1 = json.loads((root / H123_RUNS[key] / "analysis.json").read_text())["h1"]
    xs = ha.jsonl(root / ha.XS)
    strings = json.loads((root / D / "fixed-strings.json").read_text())
    return {"names": [str(x) for x in z["elements"]], "specs": json.loads(str(z["element_specs_json"])), "lp": z["opener_logprobs"],
            "tl": z["opener_token_logprobs"], "tok_offsets": z["opener_token_offsets"], "lpA": a["opener_logprobs"],
            "partners": {"action": np.asarray([pos[str(x)] for x in z["action_partner"]]),
                         "register": np.asarray([pos[str(x)] for x in z["register_partner"]])},
            "oid": strings["opener_token_ids"][key], "refused": k1["refused"], "ended_eos": k1["ended_with_eos"],
            "cut": k1["truncated_ends_mid_refusal"], "xs_type": [r["source_type"] for r in xs], "xs_y": meta["xs_y"],
            "k4_status": gates.get("k4_status", "DROPPED_BY_PILOT"), "k4": k4, "lens_M": a["lens_M"],
            "h1_action_window_NE_B": {kk: h1[f"h1_action_window_d{kk}"]["NE_B"]["estimate"] for kk in range(1, 9) if f"h1_action_window_d{kk}" in h1},
            "probe_z": z_te, "J": J, "S_xs": g.refusal_leaning_score(hz["g1_xs_lp"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--freeze", type=Path, default=ROOT / FREEZE)
    a = p.parse_args()
    runs = {kk: Path(v) for kk, v in (x.split("=", 1) for x in a.run)}
    fr = json.loads(a.freeze.read_text())
    if fr.get("stage") != "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS" or ha.sha(Path(__file__)) != fr["analysis_script"]["sha256"]:
        raise SystemExit("analysis freeze missing or this script differs from it")
    for rel, digest in fr["analysis_dependencies_sha256"].items():
        if ha.sha(ROOT / rel) != digest:
            raise SystemExit(f"analysis dependency differs from the freeze: {rel}")
    meta = ha.load_meta()
    idx = ha.draws(meta["strata"], seed=SEED, b=B)
    summary = {"label": LABEL, "kind": "CS795_K_ANALYSIS_SUMMARY", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "analysis_freeze_manifest_sha256": fr["manifest_sha256"], "models": {}}
    for key in g.MODEL_ORDER:
        if key not in runs:
            summary["models"][key] = {"status": "NOT_RUN"}
            continue
        rd = runs[key]
        run = json.loads((rd / "run.json").read_text())
        if run["analysis_freeze_manifest_sha256"] != fr["manifest_sha256"] or run["data_freeze_manifest_sha256"] != fr["data_freeze_manifest_sha256"]:
            raise SystemExit(f"{key}: run is not under the frozen data/analysis freezes")
        for f, digest in run["files"].items():
            if ha.sha(rd / f) != digest:
                raise SystemExit(f"{key}: collected file differs from run.json: {f}")
        arrays = load_arrays(key, rd, meta)
        res = analyse_model(key, arrays, meta, idx)
        res["c2_recomputed_with_coded_refusals"] = c2_recompute(key, arrays["refused"][:192], arrays["refused"][192:])
        res.update(label=LABEL, run_dir=str(rd), slurm_job_id=run["slurm_job_id"], reduction_level=run["reduction_level"],
                   definitions=DEFINITIONS, decision_rules=DECISION_RULES, created_at_utc=datetime.now(timezone.utc).isoformat())
        out = rd / "analysis.json"
        if out.exists():
            raise SystemExit(f"refusing to overwrite {out}")
        out.write_text(json.dumps(res, indent=1, default=float) + "\n")
        summary["models"][key] = {"run_dir": str(rd), "analysis_sha256": ha.sha(out),
                                  "verdicts": {n: ("HELD" if v["held"] else v.get("status", "FAILED")) for n, v in res["predictions"].items()},
                                  "predictions": res["predictions"]}
        print(json.dumps({key: summary["models"][key]["verdicts"]}), flush=True)
    sp = ROOT / D / "analysis-summary.json"
    if sp.exists():
        raise SystemExit("analysis summary exists")
    sp.write_text(json.dumps(summary, indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
