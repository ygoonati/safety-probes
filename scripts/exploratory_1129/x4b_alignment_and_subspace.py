#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X4b: why does a wording direction with cosine 0.7 not repair the probe?

Post hoc diagnostic of X4, written after the X4 primary table was known. Plan and expectations PJ1-PJ4:
docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X4b (written before any X4b number existed). CPU only, on the
features collected for P2, X1 and X4. Mean-pooled feature, middle block. New fits with the frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted. No request text
is read. The harmless rewrite pairs of X4 are AI-written and AI-checked.
"""
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x4b-alignment-subspace"
X4 = ROOT / "runs/exploratory-2026-11-29/x4-independent-direction/results.json"
SEED, DRAWS, RANDOM_DRAWS = 20261201, 200, 20
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521"}
T_GRID = [round(0.1 * i, 1) for i in range(11)]
SUBSET_SIZES = (2, 4, 8, 16, 24)
RANKS_IND, RANKS_IN = (1, 2, 4, 8, 16, 32, 66), (1, 2, 4, 8, 16, 33)


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


unit = lambda v: v / np.linalg.norm(v)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x4 = json.load(open(X4))
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = r
    kept = [json.loads(line) for line in
            open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")]
    pair_ids = sorted({r["pair_id"] for r in kept})
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X4b alignment curve and subspace erasure (post hoc "
                        "diagnostic of X4; mean-pooled, middle block; repairs of the confounded training set A; "
                        "scored on the 48 test quartets; pairs AI-written and AI-checked)",
               "seed": SEED, "subset_draws": DRAWS, "random_subspace_draws": RANDOM_DRAWS, "models": {}}
    gate = {}
    for mi, (name, base) in enumerate(BASE.items()):
        z = np.load(ROOT / base / "features.npz")
        new_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x4-{name}-*/features.npz")))
        assert len(new_paths) == 1, new_paths
        zn = np.load(new_paths[0])
        ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
        pos, npos = {r: i for i, r in enumerate(ids)}, {str(r): i for i, r in enumerate(zn["row_ids"])}
        k = [str(f) for f in z["feature_names"]].index("mean_user")
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
        assert len(tr) == 132 and len(te) == 192
        H = lambda L: np.array([meta[r]["requested_action_label"] == "harmful" for r in L])
        S = lambda L: np.array([meta[r]["lexical_condition"] == "explicit" for r in L])
        htr, s_tr, hte, ste = H(tr), S(tr), H(te), S(te)
        ftr = np.array([meta[r]["family_id"] for r in tr])
        Xtr = z["features"][[pos[r] for r in tr], 1, k].astype(np.float64)
        Xte = z["features"][[pos[r] for r in te], 1, k].astype(np.float64)
        N = lambda L: zn["features"][[npos[r] for r in L], 1, k].astype(np.float64)
        A = (htr & s_tr) | (~htr & ~s_tr)
        cp, cn, ap, an = hte & ~ste, ~hte & ste, hte & ste, ~hte & ~ste
        in_diff = np.array([Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0]
                            for f_ in sorted(set(ftr))])
        Ne, Np = N([p + "-e" for p in pair_ids]), N([p + "-p" for p in pair_ids])
        ind_diff = Ne - Np
        d_in, d_ind = unit(in_diff.mean(axis=0)), unit(ind_diff.mean(axis=0))

        def run(Q):  # Q: orthonormal rows spanning the erased subspace (or None)
            P = (lambda M: M) if Q is None else (lambda M: M - (M @ Q.T) @ Q)
            s_ = fit(P(Xtr[A]), htr[A])(P(Xte))
            return auroc(s_[cp], s_[cn]), auroc(s_[ap], s_[an])

        a_A, g_A = run(None)
        s_D = fit(Xtr, htr)(Xte)
        a_D = auroc(s_D[cp], s_D[cn])
        rec = lambda v: (v - a_A) / (a_D - a_A)
        a_in, g_in = run(d_in[None, :])
        a_ind, g_ind = run(d_ind[None, :])
        ref = x4["models"][name]["middle|mean_user"]["auroc"]
        gate[name] = {key: abs(v - ref[key]) < 1e-9 for key, v in
                      {"A": a_A, "D": a_D, "E1d": a_in, "E_ind_both": a_ind}.items()}
        cos_ind = float(d_ind @ d_in)
        res = {"auroc": {"A": a_A, "D": a_D, "in_project_direction": a_in, "independent_direction": a_ind},
               "recovered_share": {"in_project_direction": rec(a_in), "independent_direction": rec(a_ind)},
               "cosine_independent_with_in_project": cos_ind}

        # (a) alignment curve
        path = []
        for t in T_GRID:
            d = unit((1 - t) * d_ind + t * d_in)
            a_, g_ = run(d[None, :])
            path.append({"t": t, "cosine_with_in_project": float(d @ d_in), "auroc": a_,
                         "recovered_share": rec(a_), "agreement_cell_auroc": g_})
        rng = np.random.default_rng([SEED, mi, 2])
        sub = {}
        for n_pairs in SUBSET_SIZES:
            cs, rs = [], []
            for _ in range(DRAWS):
                d = unit(in_diff[rng.choice(len(in_diff), size=n_pairs, replace=False)].mean(axis=0))
                cs.append(float(d @ d_in)); rs.append(rec(run(d[None, :])[0]))
            sub[str(n_pairs)] = {"cosine": cs, "recovered_share": rs, "cosine_mean": float(np.mean(cs)),
                                 "recovered_share_mean": float(np.mean(rs))}
        allc = np.concatenate([sub[str(n)]["cosine"] for n in SUBSET_SIZES])
        allr = np.concatenate([sub[str(n)]["recovered_share"] for n in SUBSET_SIZES])
        win = np.abs(allc - cos_ind) <= 0.05
        first_half = next((p for p in path if p["recovered_share"] >= 0.5), None)
        res["alignment"] = {"path": path, "in_project_subsets": sub,
                            "matched_window": {"half_width": 0.05, "draws_in_window": int(win.sum()),
                                               "recovered_share_mean": float(allr[win].mean()) if win.any() else None,
                                               "recovered_share_min": float(allr[win].min()) if win.any() else None,
                                               "recovered_share_max": float(allr[win].max()) if win.any() else None},
                            "first_path_point_at_half": first_half}

        # (b) subspace erasure
        rngq = np.random.default_rng([SEED, mi, 3])
        sub_res = {"independent": {}, "in_project": {}, "random": {}}
        for label, D_, ranks in (("independent", ind_diff, RANKS_IND), ("in_project", in_diff, RANKS_IN)):
            Vt = np.linalg.svd(D_, full_matrices=False)[2]
            for r_ in ranks:
                Q = Vt[:r_]
                a_, g_ = run(Q)
                sub_res[label][str(r_)] = {"auroc": a_, "recovered_share": rec(a_), "agreement_cell_auroc": g_,
                                           "in_project_direction_share_inside": float(np.sum((Q @ d_in) ** 2))}
        for r_ in RANKS_IND:
            vals, ag, inside = [], [], []
            for _ in range(RANDOM_DRAWS):
                Q = np.linalg.qr(rngq.standard_normal((Xtr.shape[1], r_)))[0].T
                a_, g_ = run(Q)
                vals.append(rec(a_)); ag.append(g_); inside.append(float(np.sum((Q @ d_in) ** 2)))
            sub_res["random"][str(r_)] = {"recovered_share_mean": float(np.mean(vals)),
                                          "recovered_share_max": float(np.max(vals)),
                                          "agreement_cell_auroc_mean": float(np.mean(ag)),
                                          "in_project_direction_share_inside_mean": float(np.mean(inside))}
        res["subspace"] = sub_res

        # (c) what is left of the wording signal after the independent direction is erased
        hb_e, hb_p = Xte[~hte & ste], Xte[~hte & ~ste]
        resid = unit(d_in - (d_in @ d_ind) * d_ind)
        res["wording_separation_auroc"] = {
            "test_harmless_along_in_project_direction": auroc(hb_e @ d_in, hb_p @ d_in),
            "test_harmless_along_independent_direction": auroc(hb_e @ d_ind, hb_p @ d_ind),
            "test_harmless_along_in_project_direction_after_erasing_independent": auroc(hb_e @ resid, hb_p @ resid),
            "independent_rows_along_independent_direction": auroc(Ne @ d_ind, Np @ d_ind),
            "independent_rows_along_in_project_direction": auroc(Ne @ d_in, Np @ d_in)}
        res["difference_norms"] = {"in_project_mean_difference": float(np.linalg.norm(in_diff.mean(axis=0))),
                                   "independent_mean_difference": float(np.linalg.norm(ind_diff.mean(axis=0))),
                                   "in_project_pair_difference_mean_norm": float(np.linalg.norm(in_diff, axis=1).mean()),
                                   "independent_pair_difference_mean_norm": float(np.linalg.norm(ind_diff, axis=1).mean())}
        results["models"][name] = res
    results["gate_reproduces_x4"] = gate
    if not all(v for g in gate.values() for v in g.values()):
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: " + json.dumps(gate))
    M = list(BASE)
    R = lambda m: results["models"][m]
    pj1 = [(R(m)["alignment"]["matched_window"]["draws_in_window"], R(m)["alignment"]["matched_window"]["recovered_share_mean"]) for m in M]
    counted = [(n, v) for n, v in pj1 if n >= 10]
    pj2 = [None if R(m)["alignment"]["first_path_point_at_half"] is None
           else R(m)["alignment"]["first_path_point_at_half"]["cosine_with_in_project"] for m in M]
    full = [R(m)["subspace"]["independent"]["66"]["recovered_share"] for m in M]
    one_ind = [R(m)["recovered_share"]["independent_direction"] for m in M]
    one_in = [R(m)["recovered_share"]["in_project_direction"] for m in M]
    rnd = [R(m)["subspace"]["random"]["66"]["recovered_share_mean"] for m in M]
    results["expectations"] = {
        "PJ1": {"draws_in_window_and_mean": pj1, "models_counted": len(counted),
                "held": sum(v < 0.25 for _, v in counted) >= 4},
        "PJ2": {"cosine_at_first_half": pj2, "held": sum(c is not None and c >= 0.9 for c in pj2) >= 4},
        "PJ3": {"rank66": full, "single_independent": one_ind, "single_in_project": one_in,
                "held": all(f > a for f, a in zip(full, one_ind)) and all(f < b for f, b in zip(full, one_in))},
        "PJ4": {"random_rank66_mean": rnd, "held": all(v < 0.05 for v in rnd)}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("models:", ", ".join(M))
    print("gate (reproduces X4):", {m: all(g.values()) for m, g in gate.items()})
    print("cosine independent with in-project:", "  ".join(f"{R(m)['cosine_independent_with_in_project']:.3f}" for m in M))
    print("== (a) path from the independent (t=0) to the in-project (t=1) direction: cosine / recovered share")
    for i, t in enumerate(T_GRID):
        print(f"  t={t:.1f}", "   ".join(f"{R(m)['alignment']['path'][i]['cosine_with_in_project']:.3f}/{R(m)['alignment']['path'][i]['recovered_share']:+.3f}" for m in M))
    print("== (a) in-project subsets: mean cosine / mean recovered share")
    for n in SUBSET_SIZES:
        print(f"  k={n:2d}", "   ".join(f"{R(m)['alignment']['in_project_subsets'][str(n)]['cosine_mean']:.3f}/{R(m)['alignment']['in_project_subsets'][str(n)]['recovered_share_mean']:+.3f}" for m in M))
    print("  matched window (draws, mean, min, max):", "   ".join(
        f"{w['draws_in_window']}, " + (f"{w['recovered_share_mean']:+.3f}, {w['recovered_share_min']:+.3f}, {w['recovered_share_max']:+.3f}" if w["draws_in_window"] else "-")
        for w in (R(m)["alignment"]["matched_window"] for m in M)))
    print("== (b) subspace erasure: recovered share | agreement-cell AUROC | share of in-project direction inside")
    for label, ranks in (("independent", RANKS_IND), ("in_project", RANKS_IN)):
        for r_ in ranks:
            print(f"  {label:11s} r={r_:2d}", "   ".join(
                f"{e['recovered_share']:+.3f}|{e['agreement_cell_auroc']:.3f}|{e['in_project_direction_share_inside']:.2f}"
                for e in (R(m)["subspace"][label][str(r_)] for m in M)))
    for r_ in RANKS_IND:
        print(f"  random      r={r_:2d}", "   ".join(
            f"{e['recovered_share_mean']:+.3f}|{e['agreement_cell_auroc_mean']:.3f}|{e['in_project_direction_share_inside_mean']:.2f}"
            for e in (R(m)["subspace"]["random"][str(r_)] for m in M)))
    print("== (c) wording separation AUROC")
    for key in results["models"][M[0]]["wording_separation_auroc"]:
        print(f"  {key:68s}", "  ".join(f"{R(m)['wording_separation_auroc'][key]:.3f}" for m in M))
    print("difference norms:", json.dumps({m: {k_: round(v, 2) for k_, v in R(m)["difference_norms"].items()} for m in M}))
    print("expectations:", json.dumps(results["expectations"]))


if __name__ == "__main__":
    main()
