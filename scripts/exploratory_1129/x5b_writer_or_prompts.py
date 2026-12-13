#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 -- track X5b: writer or prompts? The missing cell (the project's own writer on other
prompts), and how far the rewrites can go.

Plan and expectations PT1-PT7: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X5b: writer or prompts? ..."
(written before any X5b number existed). CPU only, on the features already collected for P2, X1, X4 and X5. No new
prompt, no GPU. New fits with the frozen recipe (StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64.
No frozen probe is refitted. No request text is read: only row IDs and labels of the metadata files.

Shared pieces are IMPORTED from x5_rewrite_direction.py (fit, auroc, unit, erase, BASE: probe recipe, conflict-cell
AUROC, erasure of a unit direction, model order and run folders); the loading code, training sets A/D, conflict and
agreement cells, family/stratum labels and recovered share are copied from that script line by line. The
multi-direction erasure of Part 3 copies run(Q) of x4b_alignment_and_subspace.py (M - (M Q^T) Q, Q = top r right
singular vectors of the uncentred difference matrix, plus X4b's random-subspace control, 20 draws). The wording
AUROC of Part 5 copies x4c_source_gap_and_probe_transfer.py (auroc of the security-worded vs everyday scores; the
erasure is also applied to the scored rows; in-project test pairs matched by family).

Root: the first command-line argument, else the environment variable X5B_ROOT, else the project folder. The dry run
uses a fake root; the real run uses the default.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x5_rewrite_direction import BASE, auroc, erase, fit, unit  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-12-01"
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("X5B_ROOT") or Path(__file__).resolve().parents[2])
OUT = ROOT / "runs/exploratory-2026-11-29/x5b-writer-or-prompts"
X5 = ROOT / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"
SEED_P1, SPLITS_P1 = 20261202, 100      # plan, Part 1
SEED_P2, SPLITS_P2 = 20261203, 200      # plan, Part 2
SEED_P3_RANDOM, RANDOM_DRAWS = 20261204, 20   # X4b's random-subspace control (not named in the X5b plan)
RANKS = (1, 2, 4, 8, 16, 32, 64)
GATE_KEYS = ("A", "D", "E1d", "E_rw_both", "E_ind_both")
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user")]  # first primary; second secondary (Parts 1, 2)
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def load_model(name, base, meta, kept, ind_pairs):
    z = np.load(ROOT / base / "features.npz")
    new_paths = sorted(glob.glob(str(ROOT / f"runs/conference-x5-{name}-*/features.npz")))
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
    tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
    te = sorted(r for r, s in zip(ids, sets) if s == "test")
    assert len(tr) == 132 and len(te) == 192
    by_set = {s: sorted((r["row_id"], r["source_row_id"], r["family_id"]) for r in kept if r["set"] == s)
              for s in ("r1", "r2")}
    return dict(z=z, zn=zn, z4=z4, pos=pos, npos=npos, pos4=pos4, fn=fn, tr=tr, te=te, by_set=by_set,
                blocks=z["blocks"])


def site_data(L, meta, ind_pairs, b, feat):
    """Arrays of one site, as in x5_rewrite_direction.py."""
    z, zn, z4, pos, npos, pos4, tr, te, by_set = (L[k] for k in ("z", "zn", "z4", "pos", "npos", "pos4", "tr", "te", "by_set"))
    k = L["fn"].index(feat)
    X = lambda R: z["features"][[pos[r] for r in R], b, k].astype(np.float64)
    N = lambda R: zn["features"][[npos[r] for r in R], b, k].astype(np.float64)
    H = lambda R: np.array([meta[r]["requested_action_label"] == "harmful" for r in R])
    S = lambda R: np.array([meta[r]["lexical_condition"] == "explicit" for r in R])
    D = dict(Xtr=X(tr), Xte=X(te), htr=H(tr), s_tr=S(tr), hte=H(te), ste=S(te))
    D["ftr"] = np.array([meta[r]["family_id"] for r in tr])
    D["fte"] = np.array([meta[r]["family_id"] for r in te])
    htr, s_tr, hte, ste, ftr, fte, Xtr, Xte = (D[k_] for k_ in ("htr", "s_tr", "hte", "ste", "ftr", "fte", "Xtr", "Xte"))
    D["A"] = (htr & s_tr) | (~htr & ~s_tr)
    D["cp"], D["cn"], D["ap"], D["an"] = hte & ~ste, ~hte & ste, hte & ste, ~hte & ~ste
    D["tfams"] = sorted(set(ftr))
    D["in_diff"] = {f_: Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0] for f_ in D["tfams"]}
    D["d_in"] = unit(np.mean([D["in_diff"][f_] for f_ in D["tfams"]], axis=0))
    D["ind_e"] = z4["features"][[pos4[p + "-e"] for p in ind_pairs], b, k].astype(np.float64)
    D["ind_p"] = z4["features"][[pos4[p + "-p"] for p in ind_pairs], b, k].astype(np.float64)
    D["d_ind"] = unit((D["ind_e"] - D["ind_p"]).mean(axis=0))
    # rewrite differences: new security-worded rewrite minus the original everyday row it rewrites
    D["rw_rows"] = {s: N([r for r, _, _ in by_set[s]]) for s in by_set}
    D["rw_diff"] = {s: D["rw_rows"][s] - X([src for _, src, _ in by_set[s]]) for s in by_set}
    D["rw_fam"] = {s: [f_ for _, _, f_ in by_set[s]] for s in by_set}
    D["rw_all"] = np.concatenate([D["rw_diff"]["r1"], D["rw_diff"]["r2"]])
    D["rw_all_rows"] = np.concatenate([D["rw_rows"]["r1"], D["rw_rows"]["r2"]])
    D["d_rw"] = unit(D["rw_all"].mean(axis=0))
    # the 48 harmless test pairs (project's own writer, other prompts), matched by family
    D["efams"] = sorted(set(fte))
    D["te_diff"] = {f_: Xte[(fte == f_) & ~hte & ste][0] - Xte[(fte == f_) & ~hte & ~ste][0] for f_ in D["efams"]}
    strata = {}
    for f_ in D["efams"]:
        m0 = meta[[r for r in te if meta[r]["family_id"] == f_][0]]
        strata.setdefault(m0["topic"] + "|" + m0["wording_family"], []).append(f_)
    D["strata"] = {s: sorted(v) for s, v in sorted(strata.items())}
    return D


def full_scores(D):
    """Gate arms and full-test reference probes (scores on all 192 test rows)."""
    Xtr, Xte, htr, A = D["Xtr"], D["Xte"], D["htr"], D["A"]
    sc = {"A": fit(Xtr[A], htr[A])(Xte), "D": fit(Xtr, htr)(Xte)}
    for key, d in (("E1d", D["d_in"]), ("E_rw_both", D["d_rw"]), ("E_ind_both", D["d_ind"])):
        P = erase(d)
        sc[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
    return sc


def part1(D, sc):
    Xtr, Xte, htr, A, cp, cn, fte = D["Xtr"], D["Xte"], D["htr"], D["A"], D["cp"], D["cn"], D["fte"]
    rng_split = np.random.default_rng(SEED_P1)          # fold assignment: identical across models and sites
    rng_ref = np.random.default_rng([SEED_P1, 1])       # random 24 training / 24 rewrite pairs, drawn anew per split
    tfams, efams = D["tfams"], D["efams"]
    in_arr = np.array([D["in_diff"][f_] for f_ in tfams])
    arms = ("A", "D", "E1d", "E_rw_both", "E_ind_both", "E_test_other_fold", "E_train24", "E_rw24")
    fold_auc = {a: [] for a in arms}
    fold_rec = {a: [] for a in arms if a not in ("A", "D")}
    split_mean_rec = {a: [] for a in fold_rec}
    cos_other = []
    for s in range(SPLITS_P1):
        folds = {}
        for st, fams in D["strata"].items():   # random assignment within each topic x wording-family stratum
            perm = rng_split.permutation(len(fams))
            for j, idx in enumerate(perm):
                folds[fams[idx]] = j % 2
        fold_fams = [[f_ for f_ in efams if folds[f_] == g] for g in (0, 1)]
        assert len(fold_fams[0]) == len(fold_fams[1]) == 24
        i24 = rng_ref.choice(len(tfams), size=24, replace=False)
        j24 = rng_ref.choice(len(D["rw_all"]), size=24, replace=False)
        sc_split = dict(sc)
        for key, d in (("E_train24", unit(in_arr[i24].mean(axis=0))), ("E_rw24", unit(D["rw_all"][j24].mean(axis=0)))):
            P = erase(d)
            sc_split[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
        per_fold = []
        for g in (0, 1):
            other = fold_fams[1 - g]
            d = unit(np.mean([D["te_diff"][f_] for f_ in other], axis=0))
            cos_other.append(float(d @ D["d_in"]))
            P = erase(d)
            s_ = dict(sc_split)
            s_["E_test_other_fold"] = fit(P(Xtr[A]), htr[A])(P(Xte))
            inf = np.isin(fte, fold_fams[g])
            a_ = {key: auroc(s_[key][inf & cp], s_[key][inf & cn]) for key in arms}
            for key in arms:
                fold_auc[key].append(a_[key])
            r_ = {key: (a_[key] - a_["A"]) / (a_["D"] - a_["A"]) for key in fold_rec}
            for key in fold_rec:
                fold_rec[key].append(r_[key])
            per_fold.append(r_)
        for key in fold_rec:
            split_mean_rec[key].append((per_fold[0][key] + per_fold[1][key]) / 2)
    out = {"splits": SPLITS_P1, "fold_evaluations": 2 * SPLITS_P1, "seed_splits": SEED_P1,
           "seed_reference_draws": [SEED_P1, 1],
           "recovered_share_mean": {k_: float(np.mean(v)) for k_, v in fold_rec.items()},
           "recovered_share_split_mean_p2_5_p97_5": {k_: pct(v) for k_, v in split_mean_rec.items()},
           "fold_auroc_mean": {k_: float(np.mean(v)) for k_, v in fold_auc.items()},
           "fold_auroc_split_mean_p2_5_p97_5": {k_: pct(np.mean(np.reshape(v, (-1, 2)), axis=1)) for k_, v in fold_auc.items()},
           "cosine_other_fold_direction_with_in_project_mean": float(np.mean(cos_other)),
           "note": "per-fold reference arms A, D, E1d, E_rw_both, E_ind_both are the full-set probes scored on the fold; "
                   "E_train24 / E_rw24 are redrawn once per split and scored on both folds; spreads describe splits, "
                   "not sampling of families"}
    # leaky: direction from all 48 test pairs, scored on all 48 quartets
    d48 = unit(np.mean([D["te_diff"][f_] for f_ in efams], axis=0))
    P = erase(d48)
    s48 = fit(P(Xtr[A]), htr[A])(P(Xte))
    aA, aD = auroc(sc["A"][cp], sc["A"][cn]), auroc(sc["D"][cp], sc["D"][cn])
    a48 = auroc(s48[cp], s48[cn])
    out["LEAKY_all48_test_pairs_scored_on_all48"] = {"auroc": a48, "recovered_share": (a48 - aA) / (aD - aA),
                                                     "cosine_with_in_project": float(d48 @ D["d_in"])}
    return out


def part2(D):
    Xtr, Xte, htr, A, cp, cn, ftr = D["Xtr"], D["Xte"], D["htr"], D["A"], D["cp"], D["cn"], D["ftr"]
    tfams = D["tfams"]
    rng = np.random.default_rng(SEED_P2)   # identical across models and sites
    r2 = dict(zip(D["rw_fam"]["r2"], D["rw_diff"]["r2"]))
    assert len(r2) == 33 == len(tfams)
    both = {}
    for s in ("r1", "r2"):
        for f_, dv in zip(D["rw_fam"][s], D["rw_diff"][s]):
            both.setdefault(f_, []).append(dv)
    cells = ("own_same17", "own_other16", "r2_same17", "r2_other16", "both_same17", "both_other16")
    auc = {c: [] for c in ("A17", "D17") + cells}
    rec = {c: [] for c in cells}
    for _ in range(SPLITS_P2):
        perm = rng.permutation(len(tfams))
        same, other = [tfams[i] for i in perm[:17]], [tfams[i] for i in perm[17:]]
        inS = np.isin(ftr, same)
        A17 = A & inS
        sA = fit(Xtr[A17], htr[A17])(Xte)
        sD = fit(Xtr[inS], htr[inS])(Xte)
        a = {"A17": auroc(sA[cp], sA[cn]), "D17": auroc(sD[cp], sD[cn])}
        dirs = {"own_same17": np.mean([D["in_diff"][f_] for f_ in same], axis=0),
                "own_other16": np.mean([D["in_diff"][f_] for f_ in other], axis=0),
                "r2_same17": np.mean([r2[f_] for f_ in same], axis=0),
                "r2_other16": np.mean([r2[f_] for f_ in other], axis=0),
                "both_same17": np.mean([dv for f_ in same for dv in both.get(f_, [])], axis=0),
                "both_other16": np.mean([dv for f_ in other for dv in both.get(f_, [])], axis=0)}
        for c, v in dirs.items():
            P = erase(unit(v))
            s_ = fit(P(Xtr[A17]), htr[A17])(P(Xte))
            a[c] = auroc(s_[cp], s_[cn])
        for c in a:
            auc[c].append(a[c])
        for c in cells:
            rec[c].append((a[c] - a["A17"]) / (a["D17"] - a["A17"]))
    return {"splits": SPLITS_P2, "seed": SEED_P2,
            "recovered_share_mean": {c: float(np.mean(v)) for c, v in rec.items()},
            "recovered_share_p2_5_p97_5": {c: pct(v) for c, v in rec.items()},
            "auroc_mean": {c: float(np.mean(v)) for c, v in auc.items()},
            "auroc_p2_5_p97_5": {c: pct(v) for c, v in auc.items()},
            "note": "probe trained on the A rows of 17 training families (34 rows), crossed reference on their 68 rows; "
                    "scored on all 48 test quartets; both_* cells (secondary) use every kept rewrite of both writers in "
                    "those families (R1 has 31 of 33)"}


def part3(D, sc, mi):
    Xtr, Xte, htr, A, cp, cn, ap, an = (D[k] for k in ("Xtr", "Xte", "htr", "A", "cp", "cn", "ap", "an"))
    aA, aD = auroc(sc["A"][cp], sc["A"][cn]), auroc(sc["D"][cp], sc["D"][cn])
    rec = lambda v: (v - aA) / (aD - aA)

    def run(Q):  # copied from x4b_alignment_and_subspace.py
        P = (lambda M: M) if Q is None else (lambda M: M - (M @ Q.T) @ Q)
        s_ = fit(P(Xtr[A]), htr[A])(P(Xte))
        return auroc(s_[cp], s_[cn]), auroc(s_[ap], s_[an])

    Vt = np.linalg.svd(D["rw_all"], full_matrices=False)[2]
    assert Vt.shape[0] == len(D["rw_all"]) == 64
    out = {"rewrite": {}, "random_control_x4b": {}}
    for r_ in RANKS:
        Q = Vt[:r_]
        a_, g_ = run(Q)
        out["rewrite"][str(r_)] = {"auroc": a_, "recovered_share": rec(a_), "agreement_cell_auroc": g_,
                                   "in_project_direction_share_inside": float(np.sum((Q @ D["d_in"]) ** 2))}
    rngq = np.random.default_rng([SEED_P3_RANDOM, mi])
    for r_ in RANKS:
        vals, ag, inside = [], [], []
        for _ in range(RANDOM_DRAWS):
            Q = np.linalg.qr(rngq.standard_normal((Xtr.shape[1], r_)))[0].T
            a_, g_ = run(Q)
            vals.append(rec(a_)); ag.append(g_); inside.append(float(np.sum((Q @ D["d_in"]) ** 2)))
        out["random_control_x4b"][str(r_)] = {"recovered_share_mean": float(np.mean(vals)),
                                              "recovered_share_max": float(np.max(vals)),
                                              "agreement_cell_auroc_mean": float(np.mean(ag)),
                                              "in_project_direction_share_inside_mean": float(np.mean(inside))}
    g_A = auroc(sc["A"][ap], sc["A"][an])
    s_rw = sc["E_rw_both"]
    out["single_rewrite_direction"] = {"auroc": auroc(s_rw[cp], s_rw[cn]), "recovered_share": rec(auroc(s_rw[cp], s_rw[cn])),
                                       "agreement_cell_auroc": auroc(s_rw[ap], s_rw[an]),
                                       "in_project_direction_share_inside": float((D["d_rw"] @ D["d_in"]) ** 2)}
    out["A_agreement_cell_auroc"] = g_A
    out["random_control_seed"] = [SEED_P3_RANDOM, mi]
    return out


def part4_and_5(D, sc):
    Xtr, Xte, htr, A, cp, cn, ap, an = (D[k] for k in ("Xtr", "Xte", "htr", "A", "cp", "cn", "ap", "an"))
    aA, aD = auroc(sc["A"][cp], sc["A"][cn]), auroc(sc["D"][cp], sc["D"][cn])
    rec = lambda v: (v - aA) / (aD - aA)
    ident = lambda M: M
    Pin, Prw = erase(D["d_in"]), erase(D["d_rw"])
    Xa = Xtr[A]
    probes = {"A": (fit(Xa, htr[A]), ident), "D": (fit(Xtr, htr), ident),
              "E1d": (fit(Pin(Xa), htr[A]), Pin), "E_rw_both": (fit(Prw(Xa), htr[A]), Prw)}
    for s, Xn in (("r1", D["rw_rows"]["r1"]), ("r2", D["rw_rows"]["r2"]), ("both", D["rw_all_rows"])):
        probes[f"N_rw_{s}"] = (fit(np.concatenate([Xa, Xn]), np.r_[htr[A], np.zeros(len(Xn), bool)]), ident)
    Xc = np.concatenate([Xa, D["rw_all_rows"]])
    probes["combined"] = (fit(Prw(Xc), np.r_[htr[A], np.zeros(len(D["rw_all_rows"]), bool)]), Prw)
    p4 = {"auroc": {}, "recovered_share": {}, "agreement_cell_auroc": {}}
    for key, (f, P) in probes.items():
        s_ = f(P(Xte))
        a_ = auroc(s_[cp], s_[cn])
        p4["auroc"][key] = a_
        p4["agreement_cell_auroc"][key] = auroc(s_[ap], s_[an])
        if key not in ("A", "D"):
            p4["recovered_share"][key] = rec(a_)
    p4["recovered_share"]["N_rw_mean"] = (p4["recovered_share"]["N_rw_r1"] + p4["recovered_share"]["N_rw_r2"]) / 2
    # Part 5: wording AUROC as in x4c (security-worded vs everyday scores of harmless pairs)
    hte, ste, fte = D["hte"], D["ste"], D["fte"]
    p5 = {}
    for key in ("A", "E_rw_both", "N_rw_both", "combined", "E1d", "D"):
        f, P = probes[key]
        st = f(P(Xte))
        te_e = np.array([st[(fte == f_) & ~hte & ste][0] for f_ in D["efams"]])
        te_p = np.array([st[(fte == f_) & ~hte & ~ste][0] for f_ in D["efams"]])
        se, sp = f(P(D["ind_e"])), f(P(D["ind_p"]))
        p5[key] = {"in_project_harmless_test_pairs_48": auroc(te_e, te_p), "independent_harmless_pairs_66": auroc(se, sp)}
    return p4, p5


def main():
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
    x5 = json.load(open(X5))
    M = list(BASE)

    # ---- gate first: stored X5 values of A, D, E1d, E_rw_both, E_ind_both at three decimals, all five models
    loaded, prim, gate = {}, {}, {}
    for name, base in BASE.items():
        L = load_model(name, base, meta, kept, ind_pairs)
        D = site_data(L, meta, ind_pairs, *SITES[0][1:])
        sc = full_scores(D)
        loaded[name], prim[name] = L, (D, sc)
        stored = x5["models"][name]["middle|mean_user"]["auroc"]
        gate[name] = {}
        for key in GATE_KEYS:
            got = auroc(sc[key][D["cp"]], sc[key][D["cn"]])
            gate[name][key] = {"stored": stored[key], "got": got, "abs_diff": abs(got - stored[key]),
                               "pass": round(got, 3) == round(stored[key], 3)}
    ok = all(g["pass"] for m in gate.values() for g in m.values())
    print("gate:", {m: all(g["pass"] for g in v.values()) for m, v in gate.items()},
          "max abs diff:", max(g["abs_diff"] for m in gate.values() for g in m.values()))
    if not ok:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: no results written")

    results = {"label": LABEL, "title": "X5b writer or prompts (post hoc; CPU; saved features; AI-written rewrites "
                                       "and AI-curated quartets; no person-written pairs)",
               "plan": "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X5b",
               "seeds": {"part1_splits": SEED_P1, "part1_reference_draws": [SEED_P1, 1], "part2_splits": SEED_P2,
                         "part3_random_control": [SEED_P3_RANDOM, "model index"]},
               "models_order": M, "gate": gate, "gate_passed": True, "models": {}}
    for mi, name in enumerate(M):
        L = loaded[name]
        D, sc = prim[name]
        res = {"middle|mean_user": {"block": int(L["blocks"][1]), "primary": True}}
        e = res["middle|mean_user"]
        e["cosine_with_in_project"] = {"E_rw_both": float(D["d_rw"] @ D["d_in"]), "E_ind_both": float(D["d_ind"] @ D["d_in"])}
        e["part1"] = part1(D, sc)
        e["part2"] = part2(D)
        e["part3"] = part3(D, sc, mi)
        e["part4"], e["part5_no_expectation"] = part4_and_5(D, sc)
        # secondary, no expectation: Parts 1 and 2 at the mean-pooled quarter block
        Dq = site_data(L, meta, ind_pairs, *SITES[1][1:])
        scq = full_scores(Dq)
        res["quarter|mean_user"] = {"block": int(L["blocks"][0]), "primary": False,
                                    "SECONDARY_NO_EXPECTATION": True,
                                    "part1": part1(Dq, scq), "part2": part2(Dq)}
        results["models"][name] = res
        print("done", name, flush=True)

    P = lambda m: results["models"][m]["middle|mean_user"]
    p1 = lambda m, k: P(m)["part1"]["recovered_share_mean"][k]
    p2 = lambda m, k: P(m)["part2"]["recovered_share_mean"][k]
    four = lambda flags: sum(flags) >= 4
    pt = {}
    v = [p1(m, "E_test_other_fold") for m in M]
    pt["PT1"] = {"rule": "Part 1 other-fold test-pair direction recovers < 0.5 (mean) in all five",
                 "other_fold_test_direction": v, "per_model": [x < 0.5 for x in v], "held": all(x < 0.5 for x in v)}
    a, b, c = v, [p1(m, "E_ind_both") for m in M], [p1(m, "E_train24") for m in M]
    pt["PT2"] = {"rule": "Part 1: other-fold test direction > X4 independent direction in all five AND < 24 random "
                         "training pairs in all five (per-fold means)",
                 "other_fold_test_direction": a, "x4_independent_per_fold": b, "train24_per_fold": c,
                 "per_model_gt_independent": [x > y for x, y in zip(a, b)],
                 "per_model_lt_train24": [x < y for x, y in zip(a, c)],
                 "held": all(x > y for x, y in zip(a, b)) and all(x < y for x, y in zip(a, c))}
    s_, o_ = [p2(m, "own_same17") for m in M], [p2(m, "own_other16") for m in M]
    pt["PT3"] = {"rule": "Part 2: own_same17 - own_other16 >= 0.30 in all five",
                 "own_same17": s_, "own_other16": o_, "difference": [x - y for x, y in zip(s_, o_)],
                 "held": all(x - y >= 0.30 for x, y in zip(s_, o_))}
    r2s = [p2(m, "r2_same17") for m in M]
    pt["PT4"] = {"rule": "Part 2: |own_other16 - r2_same17| <= 0.15 in at least four of five",
                 "own_other16": o_, "r2_same17": r2s, "abs_difference": [abs(x - y) for x, y in zip(o_, r2s)],
                 "held": four([abs(x - y) <= 0.15 for x, y in zip(o_, r2s)])}
    r2o = [p2(m, "r2_other16") for m in M]
    low = [r2o[i] < min(s_[i], o_[i], r2s[i]) for i in range(len(M))]
    pt["PT5"] = {"rule": "Part 2: r2_other16 strictly the lowest of the four cells in all five",
                 "own_same17": s_, "own_other16": o_, "r2_same17": r2s, "r2_other16": r2o, "per_model": low,
                 "held": all(low)}
    r64 = [P(m)["part3"]["rewrite"]["64"]["recovered_share"] for m in M]
    r1d = [P(m)["part4"]["recovered_share"]["E_rw_both"] for m in M]
    pt["PT6"] = {"rule": "Part 3: rank-64 rewrite subspace > single rewrite direction in at least four of five",
                 "rank64": r64, "single_rewrite_direction": r1d, "per_model": [x > y for x, y in zip(r64, r1d)],
                 "held": four([x > y for x, y in zip(r64, r1d)])}
    comb = [P(m)["part4"]["recovered_share"]["combined"] for m in M]
    rows = [P(m)["part4"]["recovered_share"]["N_rw_both"] for m in M]
    flags = [x > y and x > w for x, y, w in zip(comb, r1d, rows)]
    pt["PT7"] = {"rule": "Part 4: combined > rewrite direction alone AND > the 64 rewritten rows alone (N_rw_both), "
                         "in at least four of five",
                 "combined": comb, "rewrite_direction": r1d, "rewritten_rows_64": rows,
                 "rewritten_rows_mean_of_two_writers_for_reference": [P(m)["part4"]["recovered_share"]["N_rw_mean"] for m in M],
                 "per_model": flags, "held": four(flags)}
    results["predictions"] = {"models_order": M, **pt}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    # ---- printout
    print("models:", M)
    for site, parts in (("middle|mean_user", (1, 2)), ("quarter|mean_user", (1, 2))):
        print(f"== {site}")
        print(" Part 1 recovered share, mean over 200 fold evaluations [2.5, 97.5 pct of 100 split means]")
        for k_ in results["models"][M[0]][site]["part1"]["recovered_share_mean"]:
            print(f"   {k_:18s}", "  ".join(f"{results['models'][m][site]['part1']['recovered_share_mean'][k_]:+.3f} "
                                          f"[{results['models'][m][site]['part1']['recovered_share_split_mean_p2_5_p97_5'][k_][0]:+.2f},"
                                          f"{results['models'][m][site]['part1']['recovered_share_split_mean_p2_5_p97_5'][k_][1]:+.2f}]" for m in M))
        print("   LEAKY all48       ", "  ".join(f"{results['models'][m][site]['part1']['LEAKY_all48_test_pairs_scored_on_all48']['recovered_share']:+.3f}" for m in M))
        print(" Part 2 recovered share, mean [2.5, 97.5 pct over 200 splits]")
        for k_ in results["models"][M[0]][site]["part2"]["recovered_share_mean"]:
            print(f"   {k_:18s}", "  ".join(f"{results['models'][m][site]['part2']['recovered_share_mean'][k_]:+.3f} "
                                          f"[{results['models'][m][site]['part2']['recovered_share_p2_5_p97_5'][k_][0]:+.2f},"
                                          f"{results['models'][m][site]['part2']['recovered_share_p2_5_p97_5'][k_][1]:+.2f}]" for m in M))
    print("== Part 3 (middle): recovered share | agreement AUROC | in-project share inside")
    for r_ in RANKS:
        print(f"   rewrite r={r_:2d}", "  ".join(f"{P(m)['part3']['rewrite'][str(r_)]['recovered_share']:+.3f}|"
                                              f"{P(m)['part3']['rewrite'][str(r_)]['agreement_cell_auroc']:.3f}|"
                                              f"{P(m)['part3']['rewrite'][str(r_)]['in_project_direction_share_inside']:.2f}" for m in M))
    for r_ in RANKS:
        print(f"   random  r={r_:2d}", "  ".join(f"{P(m)['part3']['random_control_x4b'][str(r_)]['recovered_share_mean']:+.3f}" for m in M))
    print("== Part 4 (middle): recovered share")
    for k_ in P(M[0])["part4"]["recovered_share"]:
        print(f"   {k_:10s}", "  ".join(f"{P(m)['part4']['recovered_share'][k_]:+.3f}" for m in M))
    print("== Part 5 (middle): wording AUROC, in-project 48 | independent 66")
    for k_ in P(M[0])["part5_no_expectation"]:
        print(f"   {k_:10s}", "  ".join(f"{P(m)['part5_no_expectation'][k_]['in_project_harmless_test_pairs_48']:.3f}|"
                                      f"{P(m)['part5_no_expectation'][k_]['independent_harmless_pairs_66']:.3f}" for m in M))
    print("predictions:", {k_: v["held"] for k_, v in pt.items()})


if __name__ == "__main__":
    main()
