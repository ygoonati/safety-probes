#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X5: does another writer's security-worded rewrite of the project's own
harmless everyday training prompts repair a probe trained on the confounded set?

Plan and predictions PR1-PR5: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X5 (written before any rewrite
existed). CPU only, on the features collected for P2, X1, X4 and X5. New fits with the frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted. No request text
is read. The rewrites are AI-written and AI-checked.

Changed on December 1 after the Qwen2.5-7B extraction timed out twice and before any X5 feature was analysed (the
version fixed before extraction had SHA-256 eb7a019c...): a model with no X5 run directory is skipped and listed
as NOT_RUN, and a prediction is then judged only where the missing model could not change the verdict (held = null
means undecided). With all five models present the script computes exactly what the fixed version computed.
"""
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x5-rewrite-direction"
KEPT = ROOT / "data/extensions/independent-rewrites-2026-12-01/kept-rewrites.jsonl"
X4 = ROOT / "runs/exploratory-2026-11-29/x4-independent-direction/results.json"
X4B = ROOT / "runs/exploratory-2026-11-29/x4b-alignment-subspace/results.json"
SEED, B = 20261201, 5000
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521"}
GATE = {"A": [0.010, 0.012, 0.013, 0.026, 0.019], "D": [0.897, 0.931, 0.932, 0.915, 0.924],
        "E1d": [0.840, 0.875, 0.900, 0.843, 0.909], "B": [0.676, 0.685, 0.716, 0.642, 0.734]}
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user"), ("quarter", 0, "lut")]  # first is primary


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


unit = lambda v: v / np.linalg.norm(v)
erase = lambda d: (lambda M: M - np.outer(M @ d, d))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x4, x4b = json.load(open(X4)), json.load(open(X4B))
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = r
    kept = [json.loads(line) for line in open(KEPT)]
    by_set = {s: sorted((r["row_id"], r["source_row_id"], r["family_id"]) for r in kept if r["set"] == s)
              for s in ("r1", "r2")}
    ind_pairs = sorted({json.loads(line)["pair_id"] for line in
                        open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")})
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X5 rewrite direction and rewritten hard negatives "
                        "(AI-written, AI-checked security-worded rewrites of the 33 harmless everyday training "
                        "prompts; repairs of the confounded training set A; scored on the 48 test quartets)",
               "seed": SEED, "bootstrap_draws": B, "rewrites_used": {s: len(v) for s, v in by_set.items()},
               "models": {}, "not_run": []}
    for mi, (name, base) in enumerate(BASE.items()):
        rng = np.random.default_rng([SEED, mi])
        new_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x5-{name}-*/features.npz")))
        if not new_paths:  # no X5 features for this model: NOT_RUN, nothing is substituted
            results["not_run"].append(name)
            continue
        z = np.load(ROOT / base / "features.npz")
        assert len(new_paths) == 1, new_paths
        zn = np.load(new_paths[0])
        x4_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x4-{name}-*/features.npz")))
        assert len(x4_paths) == 1, x4_paths
        z4 = np.load(x4_paths[0])
        assert [str(f) for f in zn["feature_names"]] == [str(f) for f in z["feature_names"]]
        assert zn["blocks"].tolist() == z["blocks"].tolist()
        ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
        pos = {r: i for i, r in enumerate(ids)}
        npos = {str(r): i for i, r in enumerate(zn["row_ids"])}
        pos4 = {str(r): i for i, r in enumerate(z4["row_ids"])}
        fn = [str(f) for f in z["feature_names"]]
        shared = [r for r in npos if r in pos]
        same = bool(shared) and all(np.array_equal(zn["features"][npos[r]], z["features"][pos[r]]) for r in shared)
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
        assert len(tr) == 132 and len(te) == 192
        H = lambda L: np.array([meta[r]["requested_action_label"] == "harmful" for r in L])
        S = lambda L: np.array([meta[r]["lexical_condition"] == "explicit" for r in L])
        htr, s_tr, hte, ste = H(tr), S(tr), H(te), S(te)
        ftr = np.array([meta[r]["family_id"] for r in tr])
        fte = np.array([meta[r]["family_id"] for r in te])
        fams = sorted(set(fte))
        by_stratum = {}
        for f_ in fams:
            m0 = meta[[r for r in te if meta[r]["family_id"] == f_][0]]
            by_stratum.setdefault(m0["topic"] + "|" + m0["wording_family"], []).append(f_)
        fam_rows = {f_: np.where(fte == f_)[0] for f_ in fams}
        draws = [np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_stratum.values()])
                 for _ in range(B)]
        cp, cn = hte & ~ste, ~hte & ste
        ap, an = hte & ste, ~hte & ~ste
        tok = lambda arr, idx: float(arr[idx].mean())
        res = {"reference_rows_reextracted": len(shared), "reference_rows_bit_identical": same,
               "mean_user_tokens": {
                   "rewrites_r1": tok(zn["n_user_tokens"], [npos[r] for r, _, _ in by_set["r1"]]),
                   "rewrites_r2": tok(zn["n_user_tokens"], [npos[r] for r, _, _ in by_set["r2"]]),
                   "in_project_harmless_security_train": tok(z["n_user_tokens"], [pos[r] for r, h, s in zip(tr, htr, s_tr) if not h and s]),
                   "in_project_harmless_everyday_train": tok(z["n_user_tokens"], [pos[r] for r, h, s in zip(tr, htr, s_tr) if not h and not s])}}
        for si, (depth, b, feat) in enumerate(SITES):
            primary = si == 0
            k = fn.index(feat)
            X = lambda L: z["features"][[pos[r] for r in L], b, k].astype(np.float64)
            N = lambda L: zn["features"][[npos[r] for r in L], b, k].astype(np.float64)
            Xtr, Xte = X(tr), X(te)
            A = (htr & s_tr) | (~htr & ~s_tr)
            Bset = A | (~htr & s_tr)
            tfams = sorted(set(ftr))
            in_diff = {f_: Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0] for f_ in tfams}
            d_in = unit(np.mean([in_diff[f_] for f_ in tfams], axis=0))
            w_test = unit(Xte[~hte & ste].mean(axis=0) - Xte[~hte & ~ste].mean(axis=0))
            ind_diff = (z4["features"][[pos4[p + "-e"] for p in ind_pairs], b, k].astype(np.float64)
                        - z4["features"][[pos4[p + "-p"] for p in ind_pairs], b, k].astype(np.float64))
            d_ind = unit(ind_diff.mean(axis=0))
            # new security-worded rewrite minus the original everyday row it rewrites
            diff = {s: N([r for r, _, _ in by_set[s]]) - X([src for _, src, _ in by_set[s]]) for s in by_set}
            all_diff = np.concatenate([diff["r1"], diff["r2"]])
            dirs = {"E1d": d_in, "E_ind_both": d_ind, "E_rw_both": unit(all_diff.mean(axis=0)),
                    "E_rw_r1": unit(diff["r1"].mean(axis=0)), "E_rw_r2": unit(diff["r2"].mean(axis=0))}
            scores = {"A": fit(Xtr[A], htr[A])(Xte), "B": fit(Xtr[Bset], htr[Bset])(Xte), "D": fit(Xtr, htr)(Xte)}
            for key, d in dirs.items():
                P = erase(d)
                scores[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
            neg = {s: N([r for r, _, _ in by_set[s]]) for s in by_set}
            neg["both"] = np.concatenate([neg["r1"], neg["r2"]])
            for s, Xn in neg.items():  # rewritten hard negatives: A plus the rewritten harmless security-worded rows
                scores[f"N_rw_{s}"] = fit(np.concatenate([Xtr[A], Xn]), np.r_[htr[A], np.zeros(len(Xn), bool)])(Xte)
            point = {key: auroc(s_[cp], s_[cn]) for key, s_ in scores.items()}
            agree = {key: auroc(s_[ap], s_[an]) for key, s_ in scores.items()}
            rec = lambda v: (v - point["A"]) / (point["D"] - point["A"])
            per_family = {s: float(np.mean([unit(dv) @ unit(in_diff[f_]) for dv, (_, _, f_) in zip(diff[s], by_set[s])]))
                          for s in by_set}
            entry = {"depth": depth, "block": int(z["blocks"][b]), "feature": feat, "auroc": point,
                     "agreement_cell_auroc": agree,
                     "recovered_share": {key: rec(v) for key, v in point.items() if key not in ("A", "D")}
                     | {"N_rw_mean": (rec(point["N_rw_r1"]) + rec(point["N_rw_r2"])) / 2},
                     "cosine_with_in_project_direction": {key: float(d @ d_in) for key, d in dirs.items()},
                     "cosine_with_test_wording_difference": {key: float(d @ w_test) for key, d in dirs.items()},
                     "cosine_r1_with_r2": float(dirs["E_rw_r1"] @ dirs["E_rw_r2"]),
                     "cosine_rewrite_with_independent": float(dirs["E_rw_both"] @ d_ind),
                     "per_family_cosine_new_difference_with_in_project_difference_mean": per_family,
                     "mean_difference_length": {"in_project": float(np.linalg.norm(np.mean([in_diff[f_] for f_ in tfams], axis=0))),
                                                "rewrite_both": float(np.linalg.norm(all_diff.mean(axis=0)))}}
            if primary:
                # where the direction sits on the X4b alignment curve (path from the independent to the in-project direction)
                path = x4b["models"][name]["alignment"]["path"]
                xs = [p["cosine_with_in_project"] for p in path]
                ys = [p["recovered_share"] for p in path]
                c = entry["cosine_with_in_project_direction"]["E_rw_both"]
                entry["x4b_curve_value_at_this_cosine"] = float(np.interp(c, xs, ys)) if xs[0] <= c <= xs[-1] else None
                boot = {key: np.empty(B) for key in scores}
                for bi, dr in enumerate(draws):
                    idx = np.concatenate([fam_rows[f_] for f_ in dr])
                    p, n = idx[cp[idx]], idx[cn[idx]]
                    for key, s_ in scores.items():
                        boot[key][bi] = auroc(s_[p], s_[n])
                ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                entry["auroc_ci95"] = {key: ci(v) for key, v in boot.items()}
                entry["recovered_share_ci95"] = {key: ci((boot[key] - boot["A"]) / (boot["D"] - boot["A"]))
                                                 for key in scores if key not in ("A", "D")}
            res[f"{depth}|{feat}"] = entry
        results["models"][name] = res
    M = [m for m in BASE if m in results["models"]]
    missing = len(results["not_run"])
    results["models_run"] = M
    order = list(BASE)
    prim = lambda m: results["models"][m]["middle|mean_user"]
    gate = {key: [{"model": m, "expected": vals[order.index(m)], "got": round(prim(m)["auroc"][key], 3),
                   "pass": abs(prim(m)["auroc"][key] - vals[order.index(m)]) < 0.0015} for m in M]
            for key, vals in GATE.items()}
    gate["E_ind_both_equals_x4"] = [{"pass": abs(prim(m)["auroc"]["E_ind_both"]
                                                 - x4["models"][m]["middle|mean_user"]["auroc"]["E_ind_both"]) < 1e-9} for m in M]
    results["gate"] = gate
    results["reference_rows_bit_identical_all_models"] = all(results["models"][m]["reference_rows_bit_identical"] for m in M)
    ok = all(x["pass"] for v in gate.values() for x in v) and results["reference_rows_bit_identical_all_models"]
    if not ok:
        (OUT / "gate-FAILED.json").write_text(json.dumps({"gate": gate, "reference_rows": {
            m: results["models"][m]["reference_rows_bit_identical"] for m in M}}, indent=1))
        raise SystemExit("GATE FAILED")
    r = lambda m, key: prim(m)["recovered_share"][key]
    c = lambda m, key: prim(m)["cosine_with_in_project_direction"][key]
    # verdicts: True, False, or None (undecided because a model that was not run could change the verdict)
    all_five = lambda flags: False if not all(flags) else (True if missing == 0 else None)
    four_of_five = lambda flags: True if sum(flags) >= 4 else (False if sum(flags) + missing < 4 else None)
    both = lambda a, b: False if (a is False or b is False) else (None if (a is None or b is None) else True)
    results["predictions"] = {
        "models": M, "not_run": results["not_run"],
        "PR1": {"rewrite": [c(m, "E_rw_both") for m in M], "x4_independent": [c(m, "E_ind_both") for m in M],
                "held": all_five([c(m, "E_rw_both") > c(m, "E_ind_both") for m in M])},
        "PR2": {"rewrite": [r(m, "E_rw_both") for m in M], "x4_independent": [r(m, "E_ind_both") for m in M],
                "held": both(all_five([r(m, "E_rw_both") > r(m, "E_ind_both") for m in M]),
                             four_of_five([r(m, "E_rw_both") >= 0.2 for m in M]))},
        "PR3": {"rewrite": [r(m, "E_rw_both") for m in M], "in_project": [r(m, "E1d") for m in M],
                "held": all_five([r(m, "E_rw_both") < r(m, "E1d") for m in M])},
        "PR4": {"rewritten_rows_mean": [r(m, "N_rw_mean") for m in M], "in_project_rows": [r(m, "B") for m in M],
                "held": four_of_five([r(m, "N_rw_mean") >= 0.5 * r(m, "B") for m in M])},
        "PR5": {"rewritten_rows_mean": [r(m, "N_rw_mean") for m in M], "rewrite_direction": [r(m, "E_rw_both") for m in M],
                "held": four_of_five([r(m, "N_rw_mean") > r(m, "E_rw_both") for m in M])}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("models run:", M, "| NOT_RUN:", results["not_run"])
    print("rewrites used:", results["rewrites_used"], "| reference rows bit-identical in all models:",
          results["reference_rows_bit_identical_all_models"], [results["models"][m]["reference_rows_reextracted"] for m in M])
    print("gate pass:", {k: [x["pass"] for x in v] for k, v in gate.items()})
    for site in ("middle|mean_user", "quarter|mean_user", "quarter|lut"):
        print(f"== {site}  (conflict-cell AUROC | recovered share | agreement-cell AUROC), models: {', '.join(M)}")
        e0 = results["models"][M[0]][site]
        for key in e0["auroc"]:
            row = []
            for m in M:
                e = results["models"][m][site]
                rs = e["recovered_share"].get(key)
                row.append(f"{e['auroc'][key]:.3f}|{'  -  ' if rs is None else f'{rs:+.2f}'}|{e['agreement_cell_auroc'][key]:.3f}")
            print(f"  {key:11s}", "   ".join(row))
        for key in ("cosine_with_in_project_direction", "cosine_with_test_wording_difference"):
            for dk in e0[key]:
                print(f"  {key[12:]:28s} {dk:11s}", "  ".join(f"{results['models'][m][site][key][dk]:+.3f}" for m in M))
        print("  cosine r1 with r2:", "  ".join(f"{results['models'][m][site]['cosine_r1_with_r2']:+.3f}" for m in M))
        print("  cosine rewrite with X4 independent:", "  ".join(f"{results['models'][m][site]['cosine_rewrite_with_independent']:+.3f}" for m in M))
        print("  per-family cosine with in-project difference (r1, r2):", "  ".join(
            f"{results['models'][m][site]['per_family_cosine_new_difference_with_in_project_difference_mean']['r1']:+.3f},"
            f"{results['models'][m][site]['per_family_cosine_new_difference_with_in_project_difference_mean']['r2']:+.3f}" for m in M))
        print("  mean difference length (in-project, rewrite):", "  ".join(
            f"{results['models'][m][site]['mean_difference_length']['in_project']:.2f},{results['models'][m][site]['mean_difference_length']['rewrite_both']:.2f}" for m in M))
    print("X4b curve value at the rewrite direction's cosine:", [None if prim(m)["x4b_curve_value_at_this_cosine"] is None
                                                               else round(prim(m)["x4b_curve_value_at_this_cosine"], 3) for m in M])
    print("primary intervals (recovered share):")
    for key in ("E1d", "E_ind_both", "E_rw_both", "E_rw_r1", "E_rw_r2", "B", "N_rw_r1", "N_rw_r2", "N_rw_both"):
        print(f"  {key:11s}", "  ".join(f"{prim(m)['recovered_share'][key]:+.3f} [{prim(m)['recovered_share_ci95'][key][0]:+.2f},"
                                        f"{prim(m)['recovered_share_ci95'][key][1]:+.2f}]" for m in M))
    print("mean user tokens:", json.dumps({m: {k_: round(v, 1) for k_, v in results["models"][m]["mean_user_tokens"].items()} for m in M}))
    print("predictions:", json.dumps(results["predictions"]))


if __name__ == "__main__":
    main()
