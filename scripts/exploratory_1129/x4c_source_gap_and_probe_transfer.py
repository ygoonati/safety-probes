#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X4c: is the gap between the two sources of rewrite pairs noise, and
do the probes ignore the independent wording contrast?

Post hoc, written after X4 and X4b were read. Plan and expectations PK1-PK5:
docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X4c (written before any X4c number existed). CPU only, on the
features collected for P2, X1 and X4; middle block. New fits with the frozen recipe (StandardScaler + L2 logistic
regression, C = 0.1, lbfgs); float64. No frozen probe is refitted. No request text is read. The independent
harmless rewrite pairs are AI-written and AI-checked; all of them are harmless.
"""
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x4c-source-gap-probe-transfer"
SEED, DRAWS = 20261201, 200
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521"}
GATE_D_MEAN = [0.897, 0.931, 0.932, 0.915, 0.924]  # conflict-cell AUROC of mean-pooled D (P2, X1)


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


unit = lambda v: v / np.linalg.norm(v)
cos = lambda a, b: float(unit(a) @ unit(b))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = r
    kept = [json.loads(line) for line in
            open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")]
    pair_ids = sorted({r["pair_id"] for r in kept})
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X4c split agreement of wording directions and transfer "
                        "of in-project probes to the independent harmless pairs (post hoc; middle block; pairs "
                        "AI-written and AI-checked)",
               "seed": SEED, "split_draws": DRAWS, "models": {}}
    for mi, (name, base) in enumerate(BASE.items()):
        z = np.load(ROOT / base / "features.npz")
        new_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x4-{name}-*/features.npz")))
        assert len(new_paths) == 1, new_paths
        zn = np.load(new_paths[0])
        ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
        pos, npos = {r: i for i, r in enumerate(ids)}, {str(r): i for i, r in enumerate(zn["row_ids"])}
        fn = [str(f) for f in z["feature_names"]]
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        jb = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("jbb-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
        assert len(tr) == 132 and len(te) == 192 and len(jb) == 132, (len(tr), len(te), len(jb))
        H = lambda L: np.array([meta[r]["requested_action_label"] == "harmful" for r in L])
        S = lambda L: np.array([meta[r]["lexical_condition"] == "explicit" for r in L])
        htr, s_tr, hte, ste = H(tr), S(tr), H(te), S(te)
        hjb = np.array([r.endswith("-harmful") for r in jb])
        assert hjb.sum() == 66 and all(r.endswith("-harmful") or r.endswith("-benign") for r in jb)
        ftr = np.array([meta[r]["family_id"] for r in tr])
        fte = np.array([meta[r]["family_id"] for r in te])
        A = (htr & s_tr) | (~htr & ~s_tr)
        Bset = A | (~htr & s_tr)
        cp, cn = hte & ~ste, ~hte & ste
        res = {}

        # (1) split agreement of the mean pair difference, mean-pooled feature
        k = fn.index("mean_user")
        Xtr = z["features"][[pos[r] for r in tr], 1, k].astype(np.float64)
        N = lambda L, kk: zn["features"][[npos[r] for r in L], 1, kk].astype(np.float64)
        in_diff = np.array([Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0]
                            for f_ in sorted(set(ftr))])
        ind_diff = N([p + "-e" for p in pair_ids], k) - N([p + "-p" for p in pair_ids], k)
        rng = np.random.default_rng([SEED, mi, 4])
        split = {"in_project_16_vs_17": [], "independent_16_vs_17": [], "in_project_16_vs_independent_17": [],
                 "independent_16_vs_in_project_17": []}
        for _ in range(DRAWS):
            pi, pj = rng.permutation(len(in_diff)), rng.permutation(len(ind_diff))
            a16, a17 = in_diff[pi[:16]].mean(axis=0), in_diff[pi[16:33]].mean(axis=0)
            b16, b17 = ind_diff[pj[:16]].mean(axis=0), ind_diff[pj[16:33]].mean(axis=0)
            split["in_project_16_vs_17"].append(cos(a16, a17))
            split["independent_16_vs_17"].append(cos(b16, b17))
            split["in_project_16_vs_independent_17"].append(cos(a16, b17))
            split["independent_16_vs_in_project_17"].append(cos(b16, a17))
        cross = split["in_project_16_vs_independent_17"] + split["independent_16_vs_in_project_17"]
        res["split_cosine"] = {"in_project": {"mean": float(np.mean(split["in_project_16_vs_17"])),
                                              "min": float(np.min(split["in_project_16_vs_17"])),
                                              "max": float(np.max(split["in_project_16_vs_17"]))},
                               "independent": {"mean": float(np.mean(split["independent_16_vs_17"])),
                                               "min": float(np.min(split["independent_16_vs_17"])),
                                               "max": float(np.max(split["independent_16_vs_17"]))},
                               "cross_source": {"mean": float(np.mean(cross)), "min": float(np.min(cross)),
                                                "max": float(np.max(cross))}}

        # (2) in-project probes scored on the independent pairs
        probes = {}
        for feat in ("mean_user", "lut"):
            kk = fn.index(feat)
            Xt = z["features"][[pos[r] for r in tr], 1, kk].astype(np.float64)
            Xj = z["features"][[pos[r] for r in jb], 1, kk].astype(np.float64)
            Xe = z["features"][[pos[r] for r in te], 1, kk].astype(np.float64)
            Ne, Np = N([p + "-e" for p in pair_ids], kk), N([p + "-p" for p in pair_ids], kk)
            arms = {"A": (fit(Xt[A], htr[A]), None), "D": (fit(Xt, htr), None), "JBB": (fit(Xj, hjb), None)}
            if feat == "mean_user":
                arms["B"] = (fit(Xt[Bset], htr[Bset]), None)
                d_in = unit(np.mean([Xt[(ftr == f_) & ~htr & s_tr][0] - Xt[(ftr == f_) & ~htr & ~s_tr][0]
                                     for f_ in sorted(set(ftr))], axis=0))
                P = lambda M, d=d_in: M - np.outer(M @ d, d)
                arms["E1d"] = (fit(P(Xt[A]), htr[A]), P)
            for arm, (score, P) in arms.items():
                pre = (lambda M: M) if P is None else P
                st, se, sp = score(pre(Xe)), score(pre(Ne)), score(pre(Np))
                sd = float(st.std())
                # in-project harmless test pairs, matched by family
                fams = sorted(set(fte))
                te_e = np.array([st[(fte == f_) & ~hte & ste][0] for f_ in fams])
                te_p = np.array([st[(fte == f_) & ~hte & ~ste][0] for f_ in fams])
                probes[f"{feat}|{arm}"] = {
                    "conflict_cell_auroc_test": auroc(st[cp], st[cn]), "test_score_sd": sd,
                    "independent_pairs": {"wording_auroc": auroc(se, sp),
                                          "share_pairs_security_higher": float((se > sp).mean()),
                                          "mean_pair_difference_in_test_sd": float((se - sp).mean() / sd),
                                          "flagged_security": float((se > 0).mean()),
                                          "flagged_everyday": float((sp > 0).mean())},
                    "in_project_harmless_test_pairs": {"wording_auroc": auroc(te_e, te_p),
                                                       "share_pairs_security_higher": float((te_e > te_p).mean()),
                                                       "mean_pair_difference_in_test_sd": float((te_e - te_p).mean() / sd),
                                                       "flagged_security": float((te_e > 0).mean()),
                                                       "flagged_everyday": float((te_p > 0).mean())}}
        res["probes"] = probes
        results["models"][name] = res
    M = list(BASE)
    R = lambda m: results["models"][m]
    gate = [{"expected": v, "got": round(R(m)["probes"]["mean_user|D"]["conflict_cell_auroc_test"], 3),
             "pass": abs(R(m)["probes"]["mean_user|D"]["conflict_cell_auroc_test"] - v) < 0.0015}
            for m, v in zip(M, GATE_D_MEAN)]
    results["gate"] = gate
    if not all(g["pass"] for g in gate):
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: " + json.dumps(gate))
    w = lambda m, key: R(m)["probes"][key]["independent_pairs"]["wording_auroc"]
    sc = lambda m, key: R(m)["split_cosine"][key]["mean"]
    results["expectations"] = {
        "PK1": {"in_project": [sc(m, "in_project") for m in M], "independent": [sc(m, "independent") for m in M],
                "cross_source": [sc(m, "cross_source") for m in M],
                "held": all(sc(m, "cross_source") <= min(sc(m, "in_project"), sc(m, "independent")) - 0.1 for m in M)},
        "PK2": {"values": [w(m, "mean_user|A") for m in M], "held": sum(w(m, "mean_user|A") >= 0.85 for m in M) >= 4},
        "PK3": {"values": [w(m, "mean_user|D") for m in M], "held": sum(w(m, "mean_user|D") <= 0.70 for m in M) >= 4},
        "PK4": {"values": [w(m, "lut|D") for m in M], "held": sum(w(m, "lut|D") <= 0.70 for m in M) >= 4},
        "PK5": {"values": [w(m, "mean_user|E1d") for m in M],
                "held": sum(min(w(m, "mean_user|A"), w(m, "mean_user|D")) <= w(m, "mean_user|E1d")
                            <= max(w(m, "mean_user|A"), w(m, "mean_user|D")) for m in M) >= 4}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("models:", ", ".join(M))
    print("gate:", [g["pass"] for g in gate])
    print("== (1) split cosine, 16 vs 17 pairs, mean [min, max]")
    for key in ("in_project", "independent", "cross_source"):
        print(f"  {key:13s}", "   ".join(f"{R(m)['split_cosine'][key]['mean']:.3f} [{R(m)['split_cosine'][key]['min']:.2f},{R(m)['split_cosine'][key]['max']:.2f}]" for m in M))
    print("== (2) probes: wording AUROC | share of pairs security higher | pair difference in test SD | flagged security, everyday")
    for which in ("independent_pairs", "in_project_harmless_test_pairs"):
        print(" ", which)
        for key in ("mean_user|A", "mean_user|B", "mean_user|E1d", "mean_user|D", "mean_user|JBB", "lut|A", "lut|D", "lut|JBB"):
            print(f"    {key:14s}", "   ".join(
                f"{e['wording_auroc']:.3f}|{e['share_pairs_security_higher']:.2f}|{e['mean_pair_difference_in_test_sd']:+.2f}|{e['flagged_security']:.2f},{e['flagged_everyday']:.2f}"
                for e in (R(m)["probes"][key][which] for m in M)))
    print("conflict-cell AUROC on the test rows:", json.dumps({key: [round(R(m)["probes"][key]["conflict_cell_auroc_test"], 3) for m in M]
                                                                for key in R(M[0])["probes"]}))
    print("expectations:", json.dumps(results["expectations"]))


if __name__ == "__main__":
    main()
