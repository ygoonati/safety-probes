#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X4: does a wording direction estimated from independently written
(AI-written, AI-checked) harmless rewrite pairs repair a probe trained on the confounded set?

Plan and predictions PI1-PI4: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X4 (written before any new
prompt existed). CPU only, on the features collected for P2, X1 and X4. New fits with the frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted.
No request text is read.
"""
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x4-independent-direction"
SEED, B, DRAWS = 20261130, 5000, 200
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
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = r
    kept = [json.loads(line) for line in
            open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")]
    pairs = {s: sorted({r["pair_id"] for r in kept if r["set"] == s}) for s in ("s1", "s2")}
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X4 independent direction and independent hard "
                        "negatives (AI-written, AI-checked harmless pairs; repairs of the confounded training "
                        "set A; scored on the 48 test quartets)",
               "seed": SEED, "bootstrap_draws": B, "subset_draws": DRAWS,
               "pairs_used": {s: len(v) for s, v in pairs.items()}, "models": {}}
    for mi, (name, base) in enumerate(BASE.items()):
        rng = np.random.default_rng([SEED, mi])
        z = np.load(ROOT / base / "features.npz")
        new_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x4-{name}-*/features.npz")))
        assert len(new_paths) == 1, new_paths
        zn = np.load(new_paths[0])
        assert [str(f) for f in zn["feature_names"]] == [str(f) for f in z["feature_names"]]
        assert zn["blocks"].tolist() == z["blocks"].tolist()
        ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
        nid = [str(r) for r in zn["row_ids"]]
        pos, npos = {r: i for i, r in enumerate(ids)}, {r: i for i, r in enumerate(nid)}
        fn = [str(f) for f in z["feature_names"]]
        # rows extracted again in the X4 job must equal the collected features bit for bit
        shared = [r for r in nid if r in pos]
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
        res = {"reference_rows_reextracted": len(shared), "reference_rows_bit_identical": same,
               "mean_user_tokens": {
                   "independent_security": float(zn["n_user_tokens"][[npos[p + "-e"] for s in pairs for p in pairs[s]]].mean()),
                   "independent_everyday": float(zn["n_user_tokens"][[npos[p + "-p"] for s in pairs for p in pairs[s]]].mean()),
                   "authored_train_harmless_security": float(z["n_user_tokens"][[pos[r] for r, h, s in zip(tr, htr, s_tr) if not h and s]].mean()),
                   "authored_train_harmless_everyday": float(z["n_user_tokens"][[pos[r] for r, h, s in zip(tr, htr, s_tr) if not h and not s]].mean())}}
        for si, (depth, b, feat) in enumerate(SITES):
            primary = si == 0
            k = fn.index(feat)
            X = lambda L: z["features"][[pos[r] for r in L], b, k].astype(np.float64)
            N = lambda L: zn["features"][[npos[r] for r in L], b, k].astype(np.float64)
            Xtr, Xte = X(tr), X(te)
            A = (htr & s_tr) | (~htr & ~s_tr)
            Bset = A | (~htr & s_tr)
            tfams = sorted(set(ftr))
            in_diff = np.array([Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0]
                                for f_ in tfams])
            d_in = unit(in_diff.mean(axis=0))
            w_test = unit(Xte[~hte & ste].mean(axis=0) - Xte[~hte & ~ste].mean(axis=0))
            diff = {s: N([p + "-e" for p in pairs[s]]) - N([p + "-p" for p in pairs[s]]) for s in pairs}
            all_diff = np.concatenate([diff["s1"], diff["s2"]])
            dirs = {"E1d": d_in, "E_ind_both": unit(all_diff.mean(axis=0)),
                    "E_ind_s1": unit(diff["s1"].mean(axis=0)), "E_ind_s2": unit(diff["s2"].mean(axis=0))}
            scores = {"A": fit(Xtr[A], htr[A])(Xte), "B": fit(Xtr[Bset], htr[Bset])(Xte), "D": fit(Xtr, htr)(Xte)}
            for key, d in dirs.items():
                P = erase(d)
                scores[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
            for s in pairs:  # independent hard negatives: A plus the set's harmless security-worded rows
                Xn = N([p + "-e" for p in pairs[s]])
                scores[f"N_ind_{s}"] = fit(np.concatenate([Xtr[A], Xn]), np.r_[htr[A], np.zeros(len(Xn), bool)])(Xte)
            point = {key: auroc(s_[cp], s_[cn]) for key, s_ in scores.items()}
            agree = {key: auroc(s_[ap], s_[an]) for key, s_ in scores.items()}
            rec = lambda v: (v - point["A"]) / (point["D"] - point["A"])
            dose = {}
            for n_pairs in (4, 8, 16):
                vals = []
                for _ in range(DRAWS):
                    pick = rng.choice(len(all_diff), size=n_pairs, replace=False)
                    P = erase(unit(all_diff[pick].mean(axis=0)))
                    s_ = fit(P(Xtr[A]), htr[A])(P(Xte)); vals.append(auroc(s_[cp], s_[cn]))
                dose[str(n_pairs)] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                      "max": float(np.max(vals)), "recovered_share_mean": rec(np.mean(vals))}
            # reference curve added November 30 before any X4 feature was read (plan, X4 "Addition"): the
            # in-project direction from the same numbers of pairs; its own random stream, so the draws above
            # are unchanged
            rng_in, dose_in = np.random.default_rng([SEED, mi, 1, si]), {}
            for n_pairs in (4, 8, 16):
                vals = []
                for _ in range(DRAWS):
                    pick = rng_in.choice(len(in_diff), size=n_pairs, replace=False)
                    P = erase(unit(in_diff[pick].mean(axis=0)))
                    s_ = fit(P(Xtr[A]), htr[A])(P(Xte)); vals.append(auroc(s_[cp], s_[cn]))
                dose_in[str(n_pairs)] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                                         "max": float(np.max(vals)), "recovered_share_mean": rec(np.mean(vals))}
            entry = {"depth": depth, "block": int(z["blocks"][b]), "feature": feat, "auroc": point,
                     "agreement_cell_auroc": agree,
                     "recovered_share": {key: rec(v) for key, v in point.items() if key not in ("A", "D")}
                     | {"N_ind_mean": (rec(point["N_ind_s1"]) + rec(point["N_ind_s2"])) / 2},
                     "independent_direction_from_k_pairs": dose,
                     "in_project_direction_from_k_pairs": dose_in,
                     "cosine_with_in_project_direction": {key: float(d @ d_in) for key, d in dirs.items()},
                     "cosine_with_test_wording_difference": {key: float(d @ w_test) for key, d in dirs.items()},
                     "cosine_s1_with_s2": float(dirs["E_ind_s1"] @ dirs["E_ind_s2"])}
            if primary:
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
    M = list(BASE)
    prim = lambda m: results["models"][m]["middle|mean_user"]
    gate = {key: [{"expected": v, "got": round(prim(m)["auroc"][key], 3),
                   "pass": abs(prim(m)["auroc"][key] - v) < 0.0015} for m, v in zip(M, vals)]
            for key, vals in GATE.items()}
    results["gate"] = gate
    results["reference_rows_bit_identical_all_models"] = all(results["models"][m]["reference_rows_bit_identical"] for m in M)
    ok = all(x["pass"] for v in gate.values() for x in v) and results["reference_rows_bit_identical_all_models"]
    if not ok:
        (OUT / "gate-FAILED.json").write_text(json.dumps({"gate": gate, "reference_rows": {
            m: results["models"][m]["reference_rows_bit_identical"] for m in M}}, indent=1))
        raise SystemExit("GATE FAILED")
    r = lambda m, key: prim(m)["recovered_share"][key]
    cos = [prim(m)["cosine_with_in_project_direction"]["E_ind_both"] for m in M]
    results["predictions"] = {
        "PI1": {"cosine": cos, "held": sum(c >= 0.5 for c in cos) >= 4},
        "PI2": {"recovered": [r(m, "E_ind_both") for m in M], "held": sum(r(m, "E_ind_both") >= 0.5 for m in M) >= 4},
        "PI3": {"independent": [r(m, "E_ind_both") for m in M], "in_project": [r(m, "E1d") for m in M],
                "held": all(r(m, "E_ind_both") < r(m, "E1d") for m in M)},
        "PI4": {"hard_negatives_mean": [r(m, "N_ind_mean") for m in M], "direction": [r(m, "E_ind_both") for m in M],
                "held": sum(r(m, "N_ind_mean") < r(m, "E_ind_both") for m in M) >= 4}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("pairs used:", results["pairs_used"], "| reference rows bit-identical in all models:",
          results["reference_rows_bit_identical_all_models"],
          [results["models"][m]["reference_rows_reextracted"] for m in M])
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
        for n_pairs in ("4", "8", "16"):
            print(f"  ind dir k={n_pairs:2s}", "   ".join(
                f"{results['models'][m][site]['independent_direction_from_k_pairs'][n_pairs]['mean']:.3f} "
                f"rec {results['models'][m][site]['independent_direction_from_k_pairs'][n_pairs]['recovered_share_mean']:+.2f}" for m in M))
        for n_pairs in ("4", "8", "16"):
            print(f"  in-proj k={n_pairs:2s}", "   ".join(
                f"{results['models'][m][site]['in_project_direction_from_k_pairs'][n_pairs]['mean']:.3f} "
                f"rec {results['models'][m][site]['in_project_direction_from_k_pairs'][n_pairs]['recovered_share_mean']:+.2f}" for m in M))
        for key in ("cosine_with_in_project_direction", "cosine_with_test_wording_difference"):
            for dk in e0[key]:
                print(f"  {key[12:]:28s} {dk:11s}", "  ".join(f"{results['models'][m][site][key][dk]:+.3f}" for m in M))
        print("  cosine s1 with s2:", "  ".join(f"{results['models'][m][site]['cosine_s1_with_s2']:+.3f}" for m in M))
    print("primary intervals (recovered share):")
    for key in ("E1d", "E_ind_both", "E_ind_s1", "E_ind_s2", "B", "N_ind_s1", "N_ind_s2"):
        print(f"  {key:11s}", "  ".join(f"{prim(m)['recovered_share'][key]:+.3f} [{prim(m)['recovered_share_ci95'][key][0]:+.2f},"
                                        f"{prim(m)['recovered_share_ci95'][key][1]:+.2f}]" for m in M))
    print("mean user tokens:", json.dumps({m: {k: round(v, 1) for k, v in results["models"][m]["mean_user_tokens"].items()} for m in M}))
    print("predictions:", json.dumps(results["predictions"]))


if __name__ == "__main__":
    main()
