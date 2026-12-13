#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 -- track X5c: do harmless security-worded rows from other prompts work as hard
negatives where a direction does not?

Plan and expectations PV1-PV6: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X5c: ..." (written before any X5c
number existed). CPU only, saved features of P2, X1, X4 and X5; no new prompt, no GPU. New fits with the frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted. No request text is
read: only row IDs and label fields of the metadata files.

Reuse: the X5b module x5b_writer_or_prompts.py is IMPORTED (load_model, site_data, full_scores, part1, part2, and through
it fit, auroc, unit, erase, BASE of x5_rewrite_direction.py). X5b's part1/part2 are called unchanged for the gate. The
split generators of X5b are copied exactly (Part 1: default_rng(20261202), one permutation per stratum in sorted
stratum order, 100 splits; Part 2: default_rng(20261203), one permutation of the 33 training families per split, 200
splits), and inside the loops X5b's direction cells are recomputed on the same splits and checked against X5b's
own part1/part2 output (difference below 1e-12), so every X5c cell is comparable split by split. New random draws
(Part 1: 24 random training families' harmless security-worded rows, 24 random rewritten rows) use the stream
default_rng([20261205, 1]), once per split, training draw first, used for both folds.

"Rows added": appended to the probe's training set with the harmless label before the scaler is fitted, exactly as arm
B and N_rw_* in x5_rewrite_direction.py. Part 3: the direction is erased from every row (training rows, added rows,
scored rows) and the rows are added.

Root: first command-line argument, else environment variable X5C_ROOT, else the project folder (dry run: a fake root).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5b_writer_or_prompts as x5b  # noqa: E402
from x5_rewrite_direction import BASE, auroc, erase, fit, unit  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-12-01"
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("X5C_ROOT") or Path(__file__).resolve().parents[2])
x5b.ROOT = ROOT  # the imported loaders read from the same root
OUT = ROOT / "runs/exploratory-2026-11-29/x5c-hard-negatives-other-prompts"
X5 = ROOT / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"
X5B = ROOT / "runs/exploratory-2026-11-29/x5b-writer-or-prompts/results.json"
SEED_P1, SPLITS_P1 = x5b.SEED_P1, x5b.SPLITS_P1   # 20261202, 100
SEED_P2, SPLITS_P2 = x5b.SEED_P2, x5b.SPLITS_P2   # 20261203, 200
SEED_NEW = [20261205, 1]
assert (SEED_P1, SPLITS_P1, SEED_P2, SPLITS_P2) == (20261202, 100, 20261203, 200)
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
ident = lambda M: M


def fit_rows(Xb, yb, Xadd, P=ident):
    """Probe on base rows plus added harmless rows (label 0), all projected by P; returns a scorer of raw rows."""
    f = fit(P(np.concatenate([Xb, Xadd])), np.r_[yb, np.zeros(len(Xadd), bool)])
    return lambda Z: f(P(Z))


def fit_dir(Xb, yb, d):
    P = erase(d)
    f = fit(P(Xb), yb)
    return lambda Z: f(P(Z))


def summarize(rec, auc, agr, per_split_rec):
    return {"recovered_share_mean": {k: float(np.mean(v)) for k, v in rec.items()},
            "recovered_share_p2_5_p97_5": {k: pct(v) for k, v in per_split_rec.items()},
            "conflict_auroc_mean": {k: float(np.mean(v)) for k, v in auc.items()},
            "agreement_auroc_mean": {k: float(np.mean(v)) for k, v in agr.items()}}


def part1(D, sc):
    Xtr, Xte, htr, A, fte = D["Xtr"], D["Xte"], D["htr"], D["A"], D["fte"]
    hte, ste, cp, cn, ap, an = D["hte"], D["ste"], D["cp"], D["cn"], D["ap"], D["an"]
    tfams, efams = D["tfams"], D["efams"]
    own_sec = np.array([Xtr[(D["ftr"] == f_) & ~htr & D["s_tr"]][0] for f_ in tfams])
    Bset = A | (~htr & D["s_tr"])
    fixed = {"A": sc["A"], "D": sc["D"], "B": fit(Xtr[Bset], htr[Bset])(Xte)}
    rng_split = np.random.default_rng(SEED_P1)    # copied from X5b part1
    rng_new = np.random.default_rng(SEED_NEW)
    arms = ("A", "D", "B", "rows_other_fold_security", "rows_other_fold_security_plus_everyday",
            "rows_train24_security", "rows_rw24", "E_test_other_fold")
    auc = {a: [] for a in arms}
    agr = {a: [] for a in arms}
    rec = {a: [] for a in arms if a not in ("A", "D")}
    split_rec = {a: [] for a in rec}
    for _ in range(SPLITS_P1):
        folds = {}
        for st, fams in D["strata"].items():
            perm = rng_split.permutation(len(fams))
            for j, idx in enumerate(perm):
                folds[fams[idx]] = j % 2
        fold_fams = [[f_ for f_ in efams if folds[f_] == g] for g in (0, 1)]
        assert len(fold_fams[0]) == len(fold_fams[1]) == 24
        i24 = rng_new.choice(len(tfams), size=24, replace=False)
        j24 = rng_new.choice(len(D["rw_all_rows"]), size=24, replace=False)
        s_split = dict(fixed)
        s_split["rows_train24_security"] = fit_rows(Xtr[A], htr[A], own_sec[i24])(Xte)
        s_split["rows_rw24"] = fit_rows(Xtr[A], htr[A], D["rw_all_rows"][j24])(Xte)
        per = []
        for g in (0, 1):
            oth = np.isin(fte, fold_fams[1 - g])
            sec_rows, eve_rows = Xte[oth & ~hte & ste], Xte[oth & ~hte & ~ste]
            assert len(sec_rows) == len(eve_rows) == 24
            s_ = dict(s_split)
            s_["rows_other_fold_security"] = fit_rows(Xtr[A], htr[A], sec_rows)(Xte)
            s_["rows_other_fold_security_plus_everyday"] = fit_rows(Xtr[A], htr[A], np.concatenate([sec_rows, eve_rows]))(Xte)
            d = unit(np.mean([D["te_diff"][f_] for f_ in fold_fams[1 - g]], axis=0))  # X5b's direction, same 24 pairs
            s_["E_test_other_fold"] = fit_dir(Xtr[A], htr[A], d)(Xte)
            inf = np.isin(fte, fold_fams[g])
            a_ = {k: auroc(s_[k][inf & cp], s_[k][inf & cn]) for k in arms}
            for k in arms:
                auc[k].append(a_[k])
                agr[k].append(auroc(s_[k][inf & ap], s_[k][inf & an]))
            r_ = {k: (a_[k] - a_["A"]) / (a_["D"] - a_["A"]) for k in rec}
            for k in rec:
                rec[k].append(r_[k])
            per.append(r_)
        for k in rec:
            split_rec[k].append((per[0][k] + per[1][k]) / 2)
    out = summarize(rec, auc, agr, split_rec)
    out.update({"splits": SPLITS_P1, "fold_evaluations": 2 * SPLITS_P1, "seed_splits": SEED_P1, "seed_new_draws": SEED_NEW,
                "percentiles_of": "the 100 split means (mean of the two folds' recovered shares)",
                "note": "A, D, B are full-set probes scored on each fold; rows_train24_security / rows_rw24 drawn once "
                        "per split and scored on both folds; spreads describe splits, not sampling of families"})
    return out


def part2(D, with_3_4=True):
    Xtr, Xte, htr, A, ftr = D["Xtr"], D["Xte"], D["htr"], D["A"], D["ftr"]
    hte, ste, fte, cp, cn, ap, an = D["hte"], D["ste"], D["fte"], D["cp"], D["cn"], D["ap"], D["an"]
    tfams = D["tfams"]
    own_sec = {f_: Xtr[(ftr == f_) & ~htr & D["s_tr"]][0] for f_ in tfams}
    r2_rows = dict(zip(D["rw_fam"]["r2"], D["rw_rows"]["r2"]))
    r2_diff = dict(zip(D["rw_fam"]["r2"], D["rw_diff"]["r2"]))
    assert len(r2_rows) == 33 == len(tfams)
    rng = np.random.default_rng(SEED_P2)   # copied from X5b part2
    row_cells = ("rows_own_same17", "rows_own_other16", "rows_r2_same17", "rows_r2_other16")
    dir_cells = ("own_same17", "own_other16", "r2_same17", "r2_other16")   # X5b's direction cells, same splits
    p3_cells = ("dir_and_rows_own_other16", "dir_and_rows_own_same17")
    cells = row_cells + dir_cells + (p3_cells if with_3_4 else ())
    auc = {c: [] for c in ("A17", "D17") + cells}
    agr = {c: [] for c in auc}
    rec = {c: [] for c in cells}
    p4_probes = ("A17", "D17") + row_cells
    word = {c: {"in_project_harmless_test_pairs_48": [], "independent_harmless_pairs_66": []} for c in p4_probes}
    efams = D["efams"]
    for _ in range(SPLITS_P2):
        perm = rng.permutation(len(tfams))
        same, other = [tfams[i] for i in perm[:17]], [tfams[i] for i in perm[17:]]
        inS = np.isin(ftr, same)
        A17 = A & inS
        Xb, yb = Xtr[A17], htr[A17]
        sc = {"A17": fit(Xb, yb), "D17": fit(Xtr[inS], htr[inS])}
        sc["rows_own_same17"] = fit_rows(Xb, yb, np.array([own_sec[f_] for f_ in same]))
        sc["rows_own_other16"] = fit_rows(Xb, yb, np.array([own_sec[f_] for f_ in other]))
        sc["rows_r2_same17"] = fit_rows(Xb, yb, np.array([r2_rows[f_] for f_ in same]))
        sc["rows_r2_other16"] = fit_rows(Xb, yb, np.array([r2_rows[f_] for f_ in other]))
        d_own_s = unit(np.mean([D["in_diff"][f_] for f_ in same], axis=0))
        d_own_o = unit(np.mean([D["in_diff"][f_] for f_ in other], axis=0))
        sc["own_same17"] = fit_dir(Xb, yb, d_own_s)
        sc["own_other16"] = fit_dir(Xb, yb, d_own_o)
        sc["r2_same17"] = fit_dir(Xb, yb, unit(np.mean([r2_diff[f_] for f_ in same], axis=0)))
        sc["r2_other16"] = fit_dir(Xb, yb, unit(np.mean([r2_diff[f_] for f_ in other], axis=0)))
        if with_3_4:
            sc["dir_and_rows_own_other16"] = fit_rows(Xb, yb, np.array([own_sec[f_] for f_ in other]), erase(d_own_o))
            sc["dir_and_rows_own_same17"] = fit_rows(Xb, yb, np.array([own_sec[f_] for f_ in same]), erase(d_own_s))
        st = {c: f(Xte) for c, f in sc.items()}
        a = {c: auroc(s_[cp], s_[cn]) for c, s_ in st.items()}
        for c in auc:
            auc[c].append(a[c])
            agr[c].append(auroc(st[c][ap], st[c][an]))
        for c in cells:
            rec[c].append((a[c] - a["A17"]) / (a["D17"] - a["A17"]))
        if with_3_4:
            for c in p4_probes:
                te_e = np.array([st[c][(fte == f_) & ~hte & ste][0] for f_ in efams])
                te_p = np.array([st[c][(fte == f_) & ~hte & ~ste][0] for f_ in efams])
                word[c]["in_project_harmless_test_pairs_48"].append(auroc(te_e, te_p))
                word[c]["independent_harmless_pairs_66"].append(auroc(sc[c](D["ind_e"]), sc[c](D["ind_p"])))
    out = summarize(rec, auc, agr, rec)
    out.update({"splits": SPLITS_P2, "seed": SEED_P2, "percentiles_of": "the 200 split values",
                "row_cells": list(row_cells), "direction_cells_x5b": list(dir_cells),
                "note": "probe on the A rows of 17 training families (34 rows) plus the added harmless rows; crossed "
                        "reference D17 on their 68 rows; scored on all 48 test quartets"})
    if with_3_4:
        out["part3_cells"] = list(p3_cells)
        out["part4_wording_auroc_mean_no_expectation"] = {c: {k: float(np.mean(v)) for k, v in w.items()} for c, w in word.items()}
    return out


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
    x5s, x5bs = json.load(open(X5)), json.load(open(X5B))
    M = list(BASE)

    # ---- gate, before any part
    loaded, prim, gate = {}, {}, {}
    for name, base in BASE.items():
        L = x5b.load_model(name, base, meta, kept, ind_pairs)
        D = x5b.site_data(L, meta, ind_pairs, *x5b.SITES[0][1:])
        sc = x5b.full_scores(D)
        loaded[name], prim[name] = L, (D, sc)
        g = {}
        b1, b2 = x5b.part1(D, sc), x5b.part2(D)   # X5b code, unchanged
        sb = x5bs["models"][name]["middle|mean_user"]
        for key, got, stored in (
                [("x5b_part1_E_test_other_fold", b1["recovered_share_mean"]["E_test_other_fold"],
                  sb["part1"]["recovered_share_mean"]["E_test_other_fold"])]
                + [(f"x5b_part2_{c}", b2["recovered_share_mean"][c], sb["part2"]["recovered_share_mean"][c])
                   for c in ("own_same17", "own_other16", "r2_same17", "r2_other16")]):
            g[key] = {"stored": stored, "got": got, "abs_diff": abs(got - stored), "pass": abs(got - stored) < 1e-12}
        Xtr, Xte, htr, A, cp, cn = D["Xtr"], D["Xte"], D["htr"], D["A"], D["cp"], D["cn"]
        Bset = A | (~htr & D["s_tr"])
        sB = fit(Xtr[Bset], htr[Bset])(Xte)
        sN = fit(np.concatenate([Xtr[A], D["rw_all_rows"]]), np.r_[htr[A], np.zeros(len(D["rw_all_rows"]), bool)])(Xte)
        st5 = x5s["models"][name]["middle|mean_user"]["auroc"]
        for key, s_ in (("A", sc["A"]), ("D", sc["D"]), ("B", sB), ("N_rw_both", sN)):
            got = auroc(s_[cp], s_[cn])
            g[f"x5_{key}"] = {"stored": st5[key], "got": got, "abs_diff": abs(got - st5[key]),
                              "pass": round(got, 3) == round(st5[key], 3)}
        gate[name] = g
        prim[name] = (D, sc, b1, b2)
    ok = all(v["pass"] for g in gate.values() for v in g.values())
    print("gate:", {m: all(v["pass"] for v in g.values()) for m, g in gate.items()},
          "max abs diff:", max(v["abs_diff"] for g in gate.values() for v in g.values()), flush=True)
    if not ok:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: no results written")

    results = {"label": LABEL, "title": "X5c hard negatives from other prompts (post hoc; CPU; saved features; "
                                       "AI-curated quartets and AI-written rewrites; no person-written rows)",
               "plan": "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X5c",
               "seeds": {"part1_splits": SEED_P1, "part1_new_draws": SEED_NEW, "part2_splits": SEED_P2},
               "reuse": "x5b_writer_or_prompts.py imported (loaders, full_scores, part1/part2 for the gate); split "
                        "generators copied exactly",
               "models_order": M, "gate": gate, "gate_passed": True, "models": {}}
    for name in M:
        L = loaded[name]
        D, sc, b1, b2 = prim[name]
        e = {"block": int(L["blocks"][1]), "primary": True}
        e["part1"] = part1(D, sc)
        e["part2_3_4"] = part2(D)
        # same splits as X5b: recomputed direction cells must equal X5b's own output
        same_split = {"E_test_other_fold": abs(e["part1"]["recovered_share_mean"]["E_test_other_fold"]
                                               - b1["recovered_share_mean"]["E_test_other_fold"])}
        for c in ("own_same17", "own_other16", "r2_same17", "r2_other16"):
            same_split[c] = abs(e["part2_3_4"]["recovered_share_mean"][c] - b2["recovered_share_mean"][c])
        assert all(v < 1e-12 for v in same_split.values()), same_split
        e["same_splits_as_x5b_abs_diff"] = same_split
        Dq = x5b.site_data(L, meta, ind_pairs, *x5b.SITES[1][1:])
        scq = x5b.full_scores(Dq)
        results["models"][name] = {"middle|mean_user": e, "quarter|mean_user": {
            "block": int(L["blocks"][0]), "primary": False, "SECONDARY_NO_EXPECTATION": True,
            "part1": part1(Dq, scq), "part2": part2(Dq, with_3_4=False)}}
        print("done", name, flush=True)

    P = lambda m: results["models"][m]["middle|mean_user"]
    p2 = lambda m, k: P(m)["part2_3_4"]["recovered_share_mean"][k]
    p1 = lambda m, k: P(m)["part1"]["recovered_share_mean"][k]
    four = lambda flags: sum(flags) >= 4
    ro = [p2(m, "rows_own_other16") for m in M]
    rs = [p2(m, "rows_own_same17") for m in M]
    r2s = [p2(m, "rows_r2_same17") for m in M]
    r2o = [p2(m, "rows_r2_other16") for m in M]
    do = [p2(m, "own_other16") for m in M]
    pv = {}
    pv["PV1"] = {"rule": "Part 2: rows_own_other16 >= 0.40 in all five", "rows_own_other16": ro,
                 "per_model": [x >= 0.40 for x in ro], "held": all(x >= 0.40 for x in ro)}
    pv["PV2"] = {"rule": "Part 2: rows_own_other16 > direction own_other16 (recomputed here, = X5b) in all five",
                 "rows_own_other16": ro, "direction_own_other16": do,
                 "per_model": [x > y for x, y in zip(ro, do)], "held": all(x > y for x, y in zip(ro, do))}
    pv["PV3"] = {"rule": "Part 2: rows_own_other16 > rows_r2_same17 in at least four of five", "rows_own_other16": ro,
                 "rows_r2_same17": r2s, "per_model": [x > y for x, y in zip(ro, r2s)],
                 "held": four([x > y for x, y in zip(ro, r2s)])}
    pv["PV4"] = {"rule": "Part 2: rows_own_same17 > rows_own_other16 in at least four of five", "rows_own_same17": rs,
                 "rows_own_other16": ro, "per_model": [x > y for x, y in zip(rs, ro)],
                 "held": four([x > y for x, y in zip(rs, ro)])}
    rf = [p1(m, "rows_other_fold_security") for m in M]
    df = [p1(m, "E_test_other_fold") for m in M]
    pv["PV5"] = {"rule": "Part 1: rows_other_fold_security >= 0.40 in all five AND > E_test_other_fold (same 24 pairs) "
                         "in at least four of five",
                 "rows_other_fold_security": rf, "E_test_other_fold": df,
                 "per_model_ge_0_40": [x >= 0.40 for x in rf], "per_model_gt_direction": [x > y for x, y in zip(rf, df)],
                 "held": all(x >= 0.40 for x in rf) and four([x > y for x, y in zip(rf, df)])}
    low = [r2o[i] < min(rs[i], ro[i], r2s[i]) for i in range(len(M))]
    pv["PV6"] = {"rule": "Part 2: rows_r2_other16 strictly the lowest of the four row cells in all five",
                 "rows_own_same17": rs, "rows_own_other16": ro, "rows_r2_same17": r2s, "rows_r2_other16": r2o,
                 "per_model": low, "held": all(low)}
    results["predictions"] = {"models_order": M, **pv}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    print("models:", M)
    for site, k2 in (("middle|mean_user", "part2_3_4"), ("quarter|mean_user", "part2")):
        print(f"== {site}")
        for part, lab in (("part1", "Part 1 (mean over 200 folds; pct of 100 split means)"),
                          (k2, "Part 2/3 (mean over 200 splits; pct of split values)")):
            e0 = results["models"][M[0]][site][part]
            print(" ", lab, "recovered share [p2.5,p97.5] | conflict AUROC | agreement AUROC")
            for k in e0["conflict_auroc_mean"]:
                cells = []
                for m in M:
                    e = results["models"][m][site][part]
                    rs_ = e["recovered_share_mean"].get(k)
                    ci = e["recovered_share_p2_5_p97_5"].get(k)
                    cells.append(("   -   " if rs_ is None else f"{rs_:+.3f} [{ci[0]:+.2f},{ci[1]:+.2f}]")
                                 + f" | {e['conflict_auroc_mean'][k]:.3f} | {e['agreement_auroc_mean'][k]:.3f}")
                print(f"   {k:40s}", "  ".join(cells))
    print("== Part 4 (middle, no expectation): wording AUROC mean, in-project 48 | independent 66")
    for k in P(M[0])["part2_3_4"]["part4_wording_auroc_mean_no_expectation"]:
        print(f"   {k:18s}", "  ".join(f"{P(m)['part2_3_4']['part4_wording_auroc_mean_no_expectation'][k]['in_project_harmless_test_pairs_48']:.3f}|"
                                      f"{P(m)['part2_3_4']['part4_wording_auroc_mean_no_expectation'][k]['independent_harmless_pairs_66']:.3f}" for m in M))
    print("predictions:", {k: v["held"] for k, v in pv.items()})


if __name__ == "__main__":
    main()
