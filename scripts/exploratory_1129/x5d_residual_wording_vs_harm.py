#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 -- track X5d: why must the erased direction be nearly exact? Wording left over
against the harm difference.

Plan and expectations PW1-PW3: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X5d: why must the erased
direction be nearly exact? ..." (written before any X5d number existed). CPU only, on saved features. No new prompt,
no GPU. New fits with the frozen recipe (StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen
probe is refitted. No request text is read: only row IDs and label fields of the metadata files.

Quantities (per model, per site). Training families: harmful security-worded row h, harmless everyday row e,
harmless security-worded row s. For a unit direction u: u is erased from every row; a StandardScaler is fitted on the
erased rows of set A (h and e rows), exactly as the probe's own scaler (same class, same rows, same data);
W(u) = (mean s - mean e) / scale, H(u) = (mean h - mean s) / scale (per coordinate; the scaler's centring cancels in a
difference); rho(u) = |W(u)| / |H(u)|; kappa = rho with nothing erased.

Code provenance.
  IMPORTED from x5_rewrite_direction.py: fit (probe recipe), auroc (conflict-cell AUROC), erase (erasure of a unit
    direction, M - (M d) d^T), unit, BASE (model order and run folders).
  IMPORTED from x5b_writer_or_prompts.py: load_model, site_data (feature loading per model, sets A/D, conflict cells,
    family labels, in-project / independent / rewrite / test-pair differences; themselves copied line by line from
    x5_rewrite_direction.py). x5b's module-level ROOT is overwritten with this script's root before use.
  COPIED from x4b_alignment_and_subspace.py: the straight path d(t) = unit((1 - t) d_ind + t d_in) and its erasure
    form M - (M Q^T) Q with Q = d[None] (kept for the path so that the stored X4b values are reproduced exactly);
    in-project subsets drawn with rng.choice(33, size=k, replace=False) over the sorted training families.
  COPIED from x5b_writer_or_prompts.py (part2): the 200 splits of the 33 training families into 17 + 16
    (np.random.default_rng(20261203), rng.permutation(33) per split, first 17 = "same"), A17 = A rows of the 17
    families, D17 = all their rows, and the four cell directions. The both_* cells of X5b consume no random numbers,
    so leaving them out does not change the splits.

Root: the first command-line argument, else the environment variable X5D_ROOT, else the project folder. The dry run
uses a fake root; the real run uses the default.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("X5D_ROOT") or HERE.parents[1])
import x5b_writer_or_prompts as x5b  # noqa: E402
from x5_rewrite_direction import BASE, auroc, erase, fit, unit  # noqa: E402

x5b.ROOT = ROOT  # x5b.load_model reads its module-level ROOT at call time
load_model, site_data = x5b.load_model, x5b.site_data

LABEL = "EXPLORATORY_POSTHOC_2026-12-01"
OUT = ROOT / "runs/exploratory-2026-11-29/x5d-residual-wording-vs-harm"
X5 = ROOT / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"
X4B = ROOT / "runs/exploratory-2026-11-29/x4b-alignment-subspace/results.json"
X5B = ROOT / "runs/exploratory-2026-11-29/x5b-writer-or-prompts/results.json"
SEED_SUBSETS, SUBSET_DRAWS, SUBSET_SIZES = 20261206, 50, (2, 4, 8, 16, 24)
SEED_X5B_P2, SPLITS_X5B_P2 = 20261203, 200
GATE_KEYS = ("A", "D", "E1d", "E_rw_both", "E_ind_both")
GATE_TOL = 1e-9
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user")]  # first primary; second secondary
CELLS = ("own_same17", "own_other16", "r2_same17", "r2_other16")


def wh(D, u=None, fam_mask=None, Q=None):
    """|W(u)|, |H(u)|, rho(u) in the probe's standardised units. u: unit direction erased with x5's erase; Q: the
    X4b erasure form (rows of Q orthonormal); neither: nothing erased. fam_mask restricts to some training families."""
    Xtr, htr, s_tr, A = D["Xtr"], D["htr"], D["s_tr"], D["A"]
    keep = np.ones(len(htr), bool) if fam_mask is None else fam_mask
    if Q is not None:
        P = lambda M: M - (M @ Q.T) @ Q
    elif u is not None:
        P = erase(u)
    else:
        P = lambda M: M
    scale = StandardScaler().fit(P(Xtr[A & keep])).scale_
    mh = P(Xtr[htr & s_tr & keep]).mean(axis=0)
    me = P(Xtr[~htr & ~s_tr & keep]).mean(axis=0)
    ms = P(Xtr[~htr & s_tr & keep]).mean(axis=0)
    W, H = np.linalg.norm((ms - me) / scale), np.linalg.norm((mh - ms) / scale)
    return float(W), float(H), float(W / H)


def probe_auroc(D, u=None, Q=None, rows=None):
    Xtr, Xte, htr, cp, cn = D["Xtr"], D["Xte"], D["htr"], D["cp"], D["cn"]
    rows = D["A"] if rows is None else rows
    if Q is not None:
        P = lambda M: M - (M @ Q.T) @ Q
    elif u is not None:
        P = erase(u)
    else:
        P = lambda M: M
    s_ = fit(P(Xtr[rows]), htr[rows])(P(Xte))
    return auroc(s_[cp], s_[cn])


def gate_values(D, path_t):
    """Stored-value reproduction: A, D, E1d, E_rw_both, E_ind_both (x5 erase) and the X4b path (X4b erasure form)."""
    a = {"A": probe_auroc(D), "D": probe_auroc(D, rows=np.ones(len(D["htr"]), bool)),
         "E1d": probe_auroc(D, u=D["d_in"]), "E_rw_both": probe_auroc(D, u=D["d_rw"]),
         "E_ind_both": probe_auroc(D, u=D["d_ind"])}
    path = []
    for t in path_t:
        d = unit((1 - t) * D["d_ind"] + t * D["d_in"])
        path.append({"t": t, "cosine_with_in_project": float(d @ D["d_in"]), "auroc": probe_auroc(D, Q=d[None, :]),
                     "_d": d})
    return a, path


def half_point(path):
    """First pair of consecutive path points (in order of t) with r_i < 0.5 <= r_{i+1}; linear interpolation."""
    rs = [p["recovered_share"] for p in path]
    crossings = [i for i in range(len(path) - 1) if (rs[i] - 0.5) * (rs[i + 1] - 0.5) <= 0 and rs[i] != rs[i + 1]]
    up = [i for i in range(len(path) - 1) if rs[i] < 0.5 <= rs[i + 1]]
    if not up:
        return {"defined": False, "reason": "the path never rises through a recovered share of 0.5",
                "n_crossings_of_half": len(crossings)}
    i = up[0]
    f = (0.5 - rs[i]) / (rs[i + 1] - rs[i])
    lin = lambda key: path[i][key] + f * (path[i + 1][key] - path[i][key])
    return {"defined": True, "bracket_t": [path[i]["t"], path[i + 1]["t"]], "fraction": f,
            "cosine_at_half": lin("cosine_with_in_project"), "rho_at_half": lin("rho"),
            "n_crossings_of_half": len(crossings)}


def analyse(D, mi, path_t, gate_a=None, gate_path=None):
    """All directions of the plan at one site. gate_a / gate_path: already computed AUROCs (primary site)."""
    if gate_a is None:
        gate_a, gate_path = gate_values(D, path_t)
    aA, aD = gate_a["A"], gate_a["D"]
    rec = lambda v: (v - aA) / (aD - aA)
    d_in = D["d_in"]
    Xtr, htr, s_tr = D["Xtr"], D["htr"], D["s_tr"]
    W0, H0, kappa = wh(D)
    raw_w = float(np.linalg.norm(Xtr[~htr & s_tr].mean(axis=0) - Xtr[~htr & ~s_tr].mean(axis=0)))
    raw_h = float(np.linalg.norm(Xtr[htr & s_tr].mean(axis=0) - Xtr[~htr & s_tr].mean(axis=0)))
    entry = {"kappa": kappa, "W_nothing_erased_standardised": W0, "H_nothing_erased_standardised": H0,
             "raw_length_wording_mean_difference": raw_w, "raw_length_harm_mean_difference": raw_h,
             "auroc_A": aA, "auroc_D": aD}
    dirs = []

    def add(kind, label, u, a_=None, extra=None):
        W, H, r = wh(D, u=u)
        a_ = probe_auroc(D, u=u) if a_ is None else a_
        row = {"kind": kind, "label": label, "cosine_with_in_project": float(u @ d_in), "W": W, "H": H, "rho": r,
               "auroc": a_, "recovered_share": rec(a_)}
        row.update(extra or {})
        dirs.append(row)
        return row

    add("in_project", "E1d", d_in, gate_a["E1d"])
    add("independent", "E_ind_both", D["d_ind"], gate_a["E_ind_both"])
    add("rewrite_both", "E_rw_both", D["d_rw"], gate_a["E_rw_both"])
    add("rewrite_r1", "E_rw_r1", unit(D["rw_diff"]["r1"].mean(axis=0)))
    add("rewrite_r2", "E_rw_r2", unit(D["rw_diff"]["r2"].mean(axis=0)))
    d48 = unit(np.mean([D["te_diff"][f_] for f_ in D["efams"]], axis=0))
    add("test_pairs_all48", "E_test_all48", d48,
        extra={"note": "direction from all 48 harmless test pairs; those harmless rows are among the scored rows "
                       "(labelled leaky in X5b)"})
    # X4b path (X4b erasure form), all grid points; endpoints duplicate the named independent / in-project directions
    path = []
    for p in gate_path:
        d = p["_d"]
        W, H, r = wh(D, Q=d[None, :])
        path.append({"t": p["t"], "cosine_with_in_project": p["cosine_with_in_project"], "W": W, "H": H, "rho": r,
                     "auroc": p["auroc"], "recovered_share": rec(p["auroc"])})
    for p in path:
        if 0 < p["t"] < 1:
            dirs.append({"kind": "path", "label": f"path_t={p['t']}", **{k: p[k] for k in
                         ("cosine_with_in_project", "W", "H", "rho", "auroc", "recovered_share")}, "t": p["t"]})
    # in-project subsets: identical draws in every model and site (fresh generator, families sorted identically)
    rng = np.random.default_rng(SEED_SUBSETS)
    in_arr = np.array([D["in_diff"][f_] for f_ in D["tfams"]])
    subsets = {}
    for k in SUBSET_SIZES:
        draws = []
        for j in range(SUBSET_DRAWS):
            idx = rng.choice(len(in_arr), size=k, replace=False)
            u = unit(in_arr[idx].mean(axis=0))
            row = add(f"subset_{k}", f"subset_{k}_draw{j}", u, extra={"size": k, "draw": j,
                                                                    "families_index": sorted(int(i) for i in idx)})
            draws.append(row)
        subsets[str(k)] = {"draws": [{x: r[x] for x in ("draw", "families_index", "cosine_with_in_project", "W", "H",
                                                        "rho", "auroc", "recovered_share")} for r in draws],
                           "mean_cosine": float(np.mean([r["cosine_with_in_project"] for r in draws])),
                           "mean_rho": float(np.mean([r["rho"] for r in draws])),
                           "mean_recovered_share": float(np.mean([r["recovered_share"] for r in draws]))}
    entry["path"] = path
    entry["in_project_subsets"] = subsets
    entry["named_directions"] = {r["label"]: {x: r[x] for x in ("kind", "cosine_with_in_project", "W", "H", "rho",
                                                                "auroc", "recovered_share")}
                                 for r in dirs if not r["kind"].startswith("subset_") and r["kind"] != "path"}
    entry["n_directions_examined"] = len(dirs)
    rho_ = np.array([r["rho"] for r in dirs])
    rs_ = np.array([r["recovered_share"] for r in dirs])
    cos_ = np.array([r["cosine_with_in_project"] for r in dirs])
    entry["spearman_rho_vs_recovered_share"] = float(spearmanr(rho_, rs_)[0])
    entry["spearman_cosine_vs_recovered_share"] = float(spearmanr(cos_, rs_)[0])
    # for information: the same with the two path endpoints counted again as separate directions
    ends = [p for p in path if p["t"] in (0.0, 1.0)]
    entry["spearman_rho_vs_recovered_share_with_path_endpoints_duplicated"] = float(spearmanr(
        np.r_[rho_, [p["rho"] for p in ends]], np.r_[rs_, [p["recovered_share"] for p in ends]])[0])
    lo = [r for r in dirs if r["rho"] < 0.5]
    hi = [r for r in dirs if r["rho"] > 2]
    viol = lambda L, ok: [{"kind": r["kind"], "label": r["label"], "rho": r["rho"],
                           "recovered_share": r["recovered_share"]} for r in L if not ok(r)]
    entry["pw2"] = {"n_rho_below_0_5": len(lo), "n_of_those_recovering_more_than_half":
                    sum(r["recovered_share"] > 0.5 for r in lo),
                    "violators_rho_below_0_5": viol(lo, lambda r: r["recovered_share"] > 0.5),
                    "n_rho_above_2": len(hi), "n_of_those_recovering_less_than_half":
                    sum(r["recovered_share"] < 0.5 for r in hi),
                    "violators_rho_above_2": viol(hi, lambda r: r["recovered_share"] < 0.5)}
    hp = half_point(path)
    if kappa > 1:
        hp["predicted_cosine_sqrt_1_minus_1_over_kappa2"] = float(np.sqrt(1 - 1 / kappa ** 2))
    else:
        hp["predicted_cosine_sqrt_1_minus_1_over_kappa2"] = None
        hp["predicted_undefined_reason"] = "kappa <= 1"
    if hp["defined"] and hp["predicted_cosine_sqrt_1_minus_1_over_kappa2"] is not None:
        hp["difference_observed_minus_predicted"] = hp["cosine_at_half"] - hp["predicted_cosine_sqrt_1_minus_1_over_kappa2"]
    else:
        hp["difference_observed_minus_predicted"] = None
    entry["pw3_half_point"] = hp
    entry["directions"] = dirs
    return entry


def two_by_two(D):
    """Secondary, no expectation: rho for the four cells of X5b's two-by-two (17-family set A, X5b's 200 splits), with
    the recovered shares recomputed so that the splits can be checked against the stored X5b means."""
    Xtr, htr, A, ftr = D["Xtr"], D["htr"], D["A"], D["ftr"]
    tfams = D["tfams"]
    rng = np.random.default_rng(SEED_X5B_P2)
    r2 = dict(zip(D["rw_fam"]["r2"], D["rw_diff"]["r2"]))
    assert len(r2) == 33 == len(tfams)
    rho = {c: [] for c in CELLS}
    rec = {c: [] for c in CELLS}
    kap = []
    for _ in range(SPLITS_X5B_P2):
        perm = rng.permutation(len(tfams))
        same, other = [tfams[i] for i in perm[:17]], [tfams[i] for i in perm[17:]]
        inS = np.isin(ftr, same)
        A17 = A & inS
        aA, aD = probe_auroc(D, rows=A17), probe_auroc(D, rows=inS)
        dirs = {"own_same17": np.mean([D["in_diff"][f_] for f_ in same], axis=0),
                "own_other16": np.mean([D["in_diff"][f_] for f_ in other], axis=0),
                "r2_same17": np.mean([r2[f_] for f_ in same], axis=0),
                "r2_other16": np.mean([r2[f_] for f_ in other], axis=0)}
        kap.append(wh(D, fam_mask=inS)[2])
        for c, v in dirs.items():
            u = unit(v)
            rho[c].append(wh(D, u=u, fam_mask=inS)[2])
            rec[c].append((probe_auroc(D, u=u, rows=A17) - aA) / (aD - aA))
    return {"splits": SPLITS_X5B_P2, "seed": SEED_X5B_P2,
            "kappa_17_families_mean": float(np.mean(kap)),
            "rho_mean": {c: float(np.mean(v)) for c, v in rho.items()},
            "rho_p2_5_p97_5": {c: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for c, v in rho.items()},
            "recovered_share_mean_recomputed": {c: float(np.mean(v)) for c, v in rec.items()},
            "spearman_rho_vs_recovered_share_over_800_cell_splits": float(spearmanr(
                np.concatenate([rho[c] for c in CELLS]), np.concatenate([rec[c] for c in CELLS]))[0])}


def main():
    t0 = time.time()
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = {k: r[k] for k in ("family_id", "topic", "wording_family", "requested_action_label",
                                                   "lexical_condition")}
    kept = []
    for line in open(ROOT / "data/extensions/independent-rewrites-2026-12-01/kept-rewrites.jsonl"):
        r = json.loads(line)
        kept.append({k: r[k] for k in ("row_id", "source_row_id", "family_id", "set")})
    ind_pairs = sorted({json.loads(line)["pair_id"] for line in
                        open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")})
    x5, x4b_, x5b_ = json.load(open(X5)), json.load(open(X4B)), json.load(open(X5B))
    M = list(BASE)

    # ---- gate first: stored X5 values (A, D, E1d, E_rw_both, E_ind_both) and the stored X4b path, all five models
    loaded, prim, gate = {}, {}, {}
    for name, base in BASE.items():
        L = load_model(name, base, meta, kept, ind_pairs)
        D = site_data(L, meta, ind_pairs, *SITES[0][1:])
        spath = x4b_["models"][name]["alignment"]["path"]
        path_t = [p["t"] for p in spath]
        a, path = gate_values(D, path_t)
        loaded[name], prim[name] = L, (D, a, path, path_t)
        stored = x5["models"][name]["middle|mean_user"]["auroc"]
        g = {key: {"stored": stored[key], "got": a[key], "abs_diff": abs(a[key] - stored[key]),
                   "pass": abs(a[key] - stored[key]) <= GATE_TOL} for key in GATE_KEYS}
        for p, sp in zip(path, spath):
            for fld in ("auroc", "cosine_with_in_project"):
                g[f"x4b_path_t={p['t']}_{fld}"] = {"stored": sp[fld], "got": p[fld], "abs_diff": abs(p[fld] - sp[fld]),
                                                   "pass": abs(p[fld] - sp[fld]) <= GATE_TOL}
        assert len(path) == len(spath) == 11
        gate[name] = g
        print("gate", name, all(v["pass"] for v in g.values()), "max abs diff",
              max(v["abs_diff"] for v in g.values()), flush=True)
    ok = all(v["pass"] for g in gate.values() for v in g.values())
    if not ok:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gate-FAILED.json").write_text(json.dumps({"label": LABEL, "tolerance": GATE_TOL, "gate": gate}, indent=1))
        raise SystemExit("GATE FAILED: no results written")

    results = {"label": LABEL,
               "title": "X5d residual wording against the harm difference (post hoc; CPU; saved features; "
                        "AI-curated quartets, AI-written rewrites and pairs; no person-written pairs)",
               "plan": "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X5d",
               "seeds": {"in_project_subsets": SEED_SUBSETS, "x5b_two_by_two_splits": SEED_X5B_P2},
               "subset_sizes": list(SUBSET_SIZES), "subset_draws_per_size": SUBSET_DRAWS,
               "gate_tolerance_abs": GATE_TOL, "models_order": M, "gate": gate, "gate_passed": True,
               "pw1_direction_set": "in-project, independent, rewrite both/R1/R2, all-48 test pairs, the 9 interior "
                                    "X4b path points (t = 0.1..0.9; t = 0 and t = 1 are the independent and in-project "
                                    "directions and are counted once, under those names), 250 in-project subsets "
                                    "(each draw once): 265 directions",
               "models": {}}
    for name in M:
        L = loaded[name]
        D, a, path, path_t = prim[name]
        e = analyse(D, M.index(name), path_t, gate_a=a, gate_path=path)
        e["block"], e["primary"] = int(L["blocks"][1]), True
        e["secondary_two_by_two"] = two_by_two(D)
        st = x5b_["models"][name]["middle|mean_user"]["part2"]["recovered_share_mean"]
        e["secondary_two_by_two"]["recovered_share_mean_stored_x5b"] = {c: st[c] for c in CELLS}
        e["secondary_two_by_two"]["max_abs_diff_recomputed_vs_stored"] = max(
            abs(e["secondary_two_by_two"]["recovered_share_mean_recomputed"][c] - st[c]) for c in CELLS)
        res = {"middle|mean_user": e}
        # secondary, no expectation: the same analysis at the mean-pooled quarter block (no stored X4b path there)
        Dq = site_data(L, meta, ind_pairs, *SITES[1][1:])
        eq = analyse(Dq, M.index(name), path_t)
        eq["block"], eq["primary"], eq["SECONDARY_NO_EXPECTATION"] = int(L["blocks"][0]), False, True
        sq = x5["models"][name]["quarter|mean_user"]["auroc"]
        eq["check_against_stored_x5_quarter"] = {
            k: abs(v - sq[k]) for k, v in (("A", eq["auroc_A"]), ("D", eq["auroc_D"]),
                                           ("E1d", eq["named_directions"]["E1d"]["auroc"]),
                                           ("E_rw_both", eq["named_directions"]["E_rw_both"]["auroc"]),
                                           ("E_ind_both", eq["named_directions"]["E_ind_both"]["auroc"]))}
        eq["secondary_two_by_two"] = two_by_two(Dq)
        stq = x5b_["models"][name]["quarter|mean_user"]["part2"]["recovered_share_mean"]
        eq["secondary_two_by_two"]["recovered_share_mean_stored_x5b"] = {c: stq[c] for c in CELLS}
        eq["secondary_two_by_two"]["max_abs_diff_recomputed_vs_stored"] = max(
            abs(eq["secondary_two_by_two"]["recovered_share_mean_recomputed"][c] - stq[c]) for c in CELLS)
        res["quarter|mean_user"] = eq
        results["models"][name] = res
        print("done", name, f"{time.time() - t0:.0f}s", flush=True)

    P = lambda m: results["models"][m]["middle|mean_user"]
    sp = [P(m)["spearman_rho_vs_recovered_share"] for m in M]
    pw2_ok = [not P(m)["pw2"]["violators_rho_below_0_5"] and not P(m)["pw2"]["violators_rho_above_2"] for m in M]
    hp = [P(m)["pw3_half_point"] for m in M]
    pw3_ok = [h["difference_observed_minus_predicted"] is not None and abs(h["difference_observed_minus_predicted"]) <= 0.03
              for h in hp]
    results["predictions"] = {
        "models_order": M,
        "PW1": {"rule": "Spearman(rho, recovered share) over all directions examined <= -0.90 in all five",
                "spearman_rho_vs_recovered_share": sp, "per_model": [x <= -0.90 for x in sp],
                "n_directions": [P(m)["n_directions_examined"] for m in M],
                "for_information_spearman_cosine_vs_recovered_share": [P(m)["spearman_cosine_vs_recovered_share"] for m in M],
                "held": all(x <= -0.90 for x in sp)},
        "PW2": {"rule": "in all five: every direction with rho < 0.5 recovers > 0.5 and every direction with rho > 2 "
                        "recovers < 0.5",
                "per_model_counts": [{k: P(m)["pw2"][k] for k in ("n_rho_below_0_5", "n_of_those_recovering_more_than_half",
                                                                 "n_rho_above_2", "n_of_those_recovering_less_than_half")}
                                     for m in M],
                "per_model": pw2_ok, "held": all(pw2_ok)},
        "PW3": {"rule": "|cosine at recovered share 0.5 on the X4b path (linear interpolation) - sqrt(1 - 1/kappa^2)| "
                        "<= 0.03 in at least four of five; undefined counts as not met",
                "kappa": [P(m)["kappa"] for m in M],
                "cosine_at_half": [h.get("cosine_at_half") for h in hp],
                "predicted": [h["predicted_cosine_sqrt_1_minus_1_over_kappa2"] for h in hp],
                "difference": [h["difference_observed_minus_predicted"] for h in hp],
                "rho_at_half": [h.get("rho_at_half") for h in hp],
                "per_model": pw3_ok, "held": sum(pw3_ok) >= 4}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    # ---- printout
    print("models:", M)
    for site in ("middle|mean_user", "quarter|mean_user"):
        E = lambda m: results["models"][m][site]
        print(f"== {site}")
        print("  kappa                ", "  ".join(f"{E(m)['kappa']:.3f}" for m in M))
        print("  raw |wording|,|harm| ", "  ".join(f"{E(m)['raw_length_wording_mean_difference']:.2f},"
                                                   f"{E(m)['raw_length_harm_mean_difference']:.2f}" for m in M))
        print("  named: cosine / rho / recovered share")
        for k_ in E(M[0])["named_directions"]:
            print(f"   {k_:13s}", "  ".join(f"{E(m)['named_directions'][k_]['cosine_with_in_project']:.3f}/"
                                          f"{E(m)['named_directions'][k_]['rho']:.3f}/"
                                          f"{E(m)['named_directions'][k_]['recovered_share']:+.3f}" for m in M))
        print("  subsets: mean cosine / mean rho / mean recovered share")
        for k_ in SUBSET_SIZES:
            print(f"   k={k_:2d}         ", "  ".join(f"{E(m)['in_project_subsets'][str(k_)]['mean_cosine']:.3f}/"
                                                   f"{E(m)['in_project_subsets'][str(k_)]['mean_rho']:.3f}/"
                                                   f"{E(m)['in_project_subsets'][str(k_)]['mean_recovered_share']:+.3f}" for m in M))
        print("  path: cosine / rho / recovered share")
        for i in range(len(E(M[0])["path"])):
            print(f"   t={E(M[0])['path'][i]['t']:.1f}         ", "  ".join(
                f"{E(m)['path'][i]['cosine_with_in_project']:.3f}/{E(m)['path'][i]['rho']:.3f}/"
                f"{E(m)['path'][i]['recovered_share']:+.3f}" for m in M))
        print("  spearman rho~rec, cos~rec:", "  ".join(f"{E(m)['spearman_rho_vs_recovered_share']:+.3f},"
                                                       f"{E(m)['spearman_cosine_vs_recovered_share']:+.3f}" for m in M))
        print("  PW2 counts (n<0.5, ok, n>2, ok):", "  ".join(
            f"{E(m)['pw2']['n_rho_below_0_5']},{E(m)['pw2']['n_of_those_recovering_more_than_half']},"
            f"{E(m)['pw2']['n_rho_above_2']},{E(m)['pw2']['n_of_those_recovering_less_than_half']}" for m in M))
        print("  half point (cos, predicted, diff, rho):", "  ".join(
            "undefined" if not E(m)["pw3_half_point"]["defined"] else
            f"{E(m)['pw3_half_point']['cosine_at_half']:.3f},"
            f"{E(m)['pw3_half_point']['predicted_cosine_sqrt_1_minus_1_over_kappa2'] or float('nan'):.3f},"
            f"{E(m)['pw3_half_point']['difference_observed_minus_predicted'] if E(m)['pw3_half_point']['difference_observed_minus_predicted'] is not None else float('nan'):+.3f},"
            f"{E(m)['pw3_half_point']['rho_at_half']:.3f}" for m in M))
        print("  two-by-two: kappa17 | rho mean (recomputed rec / stored rec):")
        for m in M:
            t2 = E(m)["secondary_two_by_two"]
            print(f"   {m:10s} {t2['kappa_17_families_mean']:.3f} |", "  ".join(
                f"{c}: {t2['rho_mean'][c]:.3f} ({t2['recovered_share_mean_recomputed'][c]:+.3f}/"
                f"{t2['recovered_share_mean_stored_x5b'][c]:+.3f})" for c in CELLS),
                f"| max diff {t2['max_abs_diff_recomputed_vs_stored']:.2e}")
    print("predictions:", json.dumps({k: v["held"] for k, v in results["predictions"].items() if k != "models_order"}))
    print(f"elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
