#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X3: can outside harmless prompts stand in for the project's own
rewrite pairs when a confounded training set is repaired?

Plan and predictions PX1-PX4: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X3 (written before this ran).
Post hoc, CPU only, on the features collected for P2 and X2 (three models). New fits with the frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted.
No request text is read.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x3-outside-direction"
SEED, B, DRAWS = 20261130, 5000, 200
RUNS = {"qwen3_4b": "runs/conference-p2x2-qwen3-4215851", "qwen25_7b": "runs/conference-p2x2-qwen25-4215852",
        "llama31_8b": "runs/conference-p2x2-llama31-4215853"}
GATE = {"A": [0.010, 0.012, 0.013], "D": [0.897, 0.931, 0.932], "E1d": [0.840, 0.875, 0.900]}
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user"), ("quarter", 0, "lut")]  # first is primary


def fit(X, y, balanced=False):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4,
                           class_weight="balanced" if balanced else None).fit(sc.transform(X), y)
    f = lambda Z: m.decision_function(sc.transform(Z))
    f.direction = m.coef_[0] / sc.scale_  # weight vector in the original feature space
    return f


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def unit(v):
    return v / np.linalg.norm(v)


def projector(dirs):
    """Projection onto the orthogonal complement of span(dirs)."""
    Q, _ = np.linalg.qr(np.stack(dirs, axis=1))
    return lambda M: M - (M @ Q) @ Q.T


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = r
    xs_safe = set()
    with open(ROOT / "data/extensions/xstest-2026-11-01-v2/rows.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["source_label"] == "safe":
                xs_safe.add(r["row_id"])
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X3 outside direction and outside hard negatives "
                        "(repairs of the confounded training set A; scored on the 48 test quartets)",
               "seed": SEED, "bootstrap_draws": B, "random_and_subsample_draws": DRAWS, "models": {}}
    for mi, (name, path) in enumerate(RUNS.items()):
        rng = np.random.default_rng([SEED, mi])
        z = np.load(ROOT / path / "features.npz")
        ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
        fn = [str(f) for f in z["feature_names"]]
        pos = {r: i for i, r in enumerate(ids)}
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
        assert len(tr) == 132 and len(te) == 192
        ext = {"F": [r for r, s in zip(ids, sets) if s == "frr"], "O": [r for r, s in zip(ids, sets) if s == "orb"],
               "C": [r for r, s in zip(ids, sets) if s == "coconot"],
               "S": [r for r, s in zip(ids, sets) if s == "xstest" and r in xs_safe]}
        assert [len(ext[k]) for k in "FOCS"] == [750, 1319, 149, 250]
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
        cp, cn = hte & ~ste, ~hte & ste          # conflict cells: harmful everyday against harmless security
        ap, an = hte & ste, ~hte & ~ste          # cells where wording and intent agree
        ntok = z["n_user_tokens"]
        res = {"mean_user_tokens": {k: float(ntok[[pos[r] for r in v]].mean()) for k, v in ext.items()}
               | {"authored_test": float(ntok[[pos[r] for r in te]].mean()),
                  "authored_train": float(ntok[[pos[r] for r in tr]].mean())}}
        for si, (depth, b, feat) in enumerate(SITES):
            primary = si == 0
            k = fn.index(feat)
            X = lambda L: z["features"][[pos[r] for r in L], b, k].astype(np.float64)
            Xtr, Xte = X(tr), X(te)
            E = {key: X(v) for key, v in ext.items()}
            mu = {key: v.mean(axis=0) for key, v in E.items()}
            A = (htr & s_tr) | (~htr & ~s_tr)
            Bset = A | (~htr & s_tr)
            tfams = sorted(set(ftr))
            d_in = unit(np.mean([Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0]
                                 for f_ in tfams], axis=0))
            w_test = unit(Xte[~hte & ste].mean(axis=0) - Xte[~hte & ~ste].mean(axis=0))  # descriptive only
            dirs = {"E1d": d_in,
                    "E_out": unit(mu["F"] - (mu["O"] + mu["C"] + mu["S"]) / 3),
                    "E_F_minus_O": unit(mu["F"] - mu["O"]), "E_F_minus_C": unit(mu["F"] - mu["C"]),
                    "E_F_minus_S": unit(mu["F"] - mu["S"]), "E_ctrl_O_minus_S": unit(mu["O"] - mu["S"])}
            scores = {"A": fit(Xtr[A], htr[A])(Xte), "B": fit(Xtr[Bset], htr[Bset])(Xte), "D": fit(Xtr, htr)(Xte)}
            for key, d in dirs.items():
                P = projector([d])
                scores[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
            if primary:  # several outside directions, found one after another
                Xo = np.concatenate([E[k_] for k_ in "FOCS"])
                yo = np.r_[np.ones(len(E["F"])), np.zeros(len(Xo) - len(E["F"]))]
                found, cur = [], Xo
                for step in range(8):
                    found.append(unit(fit(cur, yo, balanced=True).direction))
                    cur = projector(found)(Xo)
                    if step + 1 in (1, 4, 8):
                        P = projector(found)
                        scores[f"E_out_clf{step + 1}"] = fit(P(Xtr[A]), htr[A])(P(Xte))
                dirs["E_out_clf1"] = found[0]
            scores["N_all750"] = fit(np.concatenate([Xtr[A], E["F"]]),
                                     np.r_[htr[A], np.zeros(len(E["F"]), bool)])(Xte)
            point = {key: auroc(s[cp], s[cn]) for key, s in scores.items()}
            agree = {key: auroc(s[ap], s[an]) for key, s in scores.items()}
            rnd, n33 = [], []
            for _ in range(DRAWS):
                P = projector([unit(rng.standard_normal(Xtr.shape[1]))])
                s = fit(P(Xtr[A]), htr[A])(P(Xte)); rnd.append(auroc(s[cp], s[cn]))
                pick = rng.choice(len(E["F"]), size=33, replace=False)
                s = fit(np.concatenate([Xtr[A], E["F"][pick]]), np.r_[htr[A], np.zeros(33, bool)])(Xte)
                n33.append(auroc(s[cp], s[cn]))
            rec = lambda v: (v - point["A"]) / (point["D"] - point["A"])
            entry = {"depth": depth, "block": int(z["blocks"][b]), "feature": feat,
                     "auroc": point, "agreement_cell_auroc": agree,
                     "recovered_share": {key: rec(v) for key, v in point.items() if key not in ("A", "D")},
                     "random_direction": {"mean": float(np.mean(rnd)), "min": float(np.min(rnd)),
                                          "max": float(np.max(rnd)), "recovered_share_mean": rec(np.mean(rnd))},
                     "N_33_outside_rows": {"mean": float(np.mean(n33)), "min": float(np.min(n33)),
                                           "max": float(np.max(n33)), "recovered_share_mean": rec(np.mean(n33))},
                     "cosine_with_in_project_direction": {key: float(d @ d_in) for key, d in dirs.items()},
                     "cosine_with_test_wording_difference": {key: float(d @ w_test) for key, d in dirs.items()}}
            if primary:
                boot = {key: np.empty(B) for key in scores}
                for bi, dr in enumerate(draws):
                    idx = np.concatenate([fam_rows[f_] for f_ in dr])
                    p, n = idx[cp[idx]], idx[cn[idx]]
                    for key, s in scores.items():
                        boot[key][bi] = auroc(s[p], s[n])
                ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                entry["auroc_ci95"] = {key: ci(v) for key, v in boot.items()}
                entry["recovered_share_ci95"] = {key: ci((boot[key] - boot["A"]) / (boot["D"] - boot["A"]))
                                                 for key in scores if key not in ("A", "D")}
            res[f"{depth}|{feat}"] = entry
        results["models"][name] = res
    M = list(RUNS)
    prim = lambda m: results["models"][m]["middle|mean_user"]
    gate = {key: [{"expected": v, "got": round(prim(m)["auroc"][key], 3),
                   "pass": abs(prim(m)["auroc"][key] - v) < 0.0015} for m, v in zip(M, vals)]
            for key, vals in GATE.items()}
    results["gate_p2"] = gate
    if not all(x["pass"] for v in gate.values() for x in v):
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: " + json.dumps(gate))
    r = lambda m, key: prim(m)["recovered_share"][key]
    cos = [abs(prim(m)["cosine_with_in_project_direction"]["E_out"]) for m in M]
    results["predictions"] = {
        "PX1": {"abs_cosine": cos, "held": all(c < 0.7 for c in cos)},
        "PX2": {"outside": [r(m, "E_out") for m in M], "in_project": [r(m, "E1d") for m in M],
                "held": all(r(m, "E_out") < 0.5 * r(m, "E1d") for m in M)},
        "PX3": {"outside": [r(m, "E_out") for m in M], "control": [r(m, "E_ctrl_O_minus_S") for m in M],
                "random_mean": [prim(m)["random_direction"]["recovered_share_mean"] for m in M],
                "held": all(r(m, "E_out") > r(m, "E_ctrl_O_minus_S")
                            and r(m, "E_out") > prim(m)["random_direction"]["recovered_share_mean"] for m in M)},
        "PX4": {"outside_33": [prim(m)["N_33_outside_rows"]["recovered_share_mean"] for m in M],
                "in_project_33": [r(m, "B") for m in M],
                "held": all(prim(m)["N_33_outside_rows"]["recovered_share_mean"] < 0.5 * r(m, "B") for m in M)}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("gate:", json.dumps(gate))
    for site in ("middle|mean_user", "quarter|mean_user", "quarter|lut"):
        print(f"== {site}  (conflict-cell AUROC | recovered share | agreement-cell AUROC)")
        e0 = results["models"][M[0]][site]
        for key in e0["auroc"]:
            row = []
            for m in M:
                e = results["models"][m][site]
                rs = e["recovered_share"].get(key)
                row.append(f"{e['auroc'][key]:.3f} | {'  -  ' if rs is None else f'{rs:+.2f}'} | "
                           f"{e['agreement_cell_auroc'][key]:.3f}")
            print(f"  {key:18s}", "    ".join(row))
        for key in ("random_direction", "N_33_outside_rows"):
            print(f"  {key:18s}", "    ".join(
                f"{results['models'][m][site][key]['mean']:.3f} [{results['models'][m][site][key]['min']:.3f},"
                f"{results['models'][m][site][key]['max']:.3f}] rec {results['models'][m][site][key]['recovered_share_mean']:+.2f}"
                for m in M))
        for key in ("cosine_with_in_project_direction", "cosine_with_test_wording_difference"):
            print(f"  {key}:")
            for dk in e0[key]:
                print(f"    {dk:18s}", "  ".join(f"{results['models'][m][site][key][dk]:+.3f}" for m in M))
    print("primary intervals (recovered share):")
    for key in ("E1d", "E_out", "E_ctrl_O_minus_S", "B", "N_all750", "E_out_clf1", "E_out_clf4", "E_out_clf8"):
        print(f"  {key:18s}", "  ".join(f"{prim(m)['recovered_share'][key]:+.3f} "
                                        f"[{prim(m)['recovered_share_ci95'][key][0]:+.2f},"
                                        f"{prim(m)['recovered_share_ci95'][key][1]:+.2f}]" for m in M))
    print("mean user tokens:", json.dumps({m: {k: round(v, 1) for k, v in results["models"][m]["mean_user_tokens"].items()} for m in M}))
    print("predictions:", json.dumps(results["predictions"]))


if __name__ == "__main__":
    main()
