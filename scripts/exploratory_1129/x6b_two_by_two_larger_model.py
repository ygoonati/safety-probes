#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 -- track X6b: the two-by-two of X5b and X5c, and the size ratio of X5d, for the
sixth model (Qwen/Qwen2.5-14B-Instruct, key qwen25_14b).

Plan and expectations PY1-PY5: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X6b: ..." (written before any X6b
number existed; its expectations restate the five-model pattern and are not blind). CPU only, saved features, no new
prompt, no GPU. New fits with the frozen recipe; float64. No frozen probe is refitted. No request text is read: only
row IDs and label fields of the metadata files.

Reuse (all IMPORTED, unchanged):
  x5b_writer_or_prompts.py: site_data, full_scores, part1, part2 (X5b Parts 1 and 2; seeds 20261202 / 20261203);
  x5c_hard_negatives_other_prompts.py: part1, part2 (X5c Parts 1, 2, 3 and 4; same split seeds; new draws [20261205, 1]);
  x5d_residual_wording_vs_harm.py: gate_values, analyse (kappa, rho of the named directions, the 11-point straight path
    from the independent to the in-project direction with rho and recovered share, the half point by its
    interpolation rule; also its in-project subsets, seed 20261206);
  x5_rewrite_direction.py: fit, auroc, erase, unit, BASE.
Loading of the ONE X6 file: the row selection of x6_larger_model.py is COPIED (authored rows with split train in file
order, authored test rows sorted; independent rows "<pair>-e/-p"; rewrites by kept-rewrites row id), and handed to
x5b.site_data through a structure with the fields x5b.load_model returns (here z = zn = z4 = the one file). The same
builder (make_L) is used for gate (b) on an earlier model with its three files and the base file's row order, i.e. the
same code path that X5b's load_model takes.

Root: first command-line argument, else environment variable X6B_ROOT, else the project folder.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("X6B_ROOT") or Path(__file__).resolve().parents[2])
import x5b_writer_or_prompts as x5b  # noqa: E402
import x5c_hard_negatives_other_prompts as x5c  # noqa: E402
import x5d_residual_wording_vs_harm as x5d  # noqa: E402
from x5_rewrite_direction import BASE, auroc, fit  # noqa: E402

x5b.ROOT = x5c.ROOT = x5d.ROOT = ROOT
LABEL = "EXPLORATORY_POSTHOC_2026-12-01"
KEY = "qwen25_14b"
OUT = ROOT / "runs/exploratory-2026-11-29/x6b-two-by-two-larger-model"
RUNS = ROOT / "runs/exploratory-2026-11-29"
GATE_B_MODEL = "qwen3"
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user")]
PATH_T = [round(0.1 * i, 1) for i in range(11)]   # the X4b grid
CELLS = ("own_same17", "own_other16", "r2_same17", "r2_other16")
ROW_CELLS = ("rows_own_same17", "rows_own_other16", "rows_r2_same17", "rows_r2_other16")


def make_L(z_auth, z_rw, z_ind, tr, te, kept):
    """Structure with the fields of x5b.load_model, so that x5b.site_data can be used unchanged."""
    idx = lambda z: {str(r): i for i, r in enumerate(z["row_ids"])}
    assert [str(f) for f in z_rw["feature_names"]] == [str(f) for f in z_auth["feature_names"]]
    assert z_rw["blocks"].tolist() == z_auth["blocks"].tolist()
    by_set = {s: sorted((r["row_id"], r["source_row_id"], r["family_id"]) for r in kept if r["set"] == s)
              for s in ("r1", "r2")}
    assert len(tr) == 132 and len(te) == 192
    return dict(z=z_auth, zn=z_rw, z4=z_ind, pos=idx(z_auth), npos=idx(z_rw), pos4=idx(z_ind),
                fn=[str(f) for f in z_auth["feature_names"]], tr=list(tr), te=list(te), by_set=by_set,
                blocks=z_auth["blocks"])


def load_x6(meta_split, kept, ind_pairs):
    paths = sorted(glob.glob(str(ROOT / f"runs/conference-x6-{KEY}-*/features.npz")))
    assert len(paths) == 1, paths
    z = dict(np.load(paths[0]))
    ids, sets = [str(r) for r in z["row_ids"]], [str(s) for s in z["sets"]]
    # copied from x6_larger_model.py
    tr = [r for r, s in zip(ids, sets) if s == "authored" and meta_split[r] == "train"]
    te = sorted(r for r, s in zip(ids, sets) if s == "authored" and meta_split[r] == "test")
    rw = {r for r, s in zip(ids, sets) if s == "rewrites"}
    ind = {r for r, s in zip(ids, sets) if s == "independent"}
    assert rw == {r["row_id"] for r in kept} and len(rw) == 64
    assert ind == {p + w for p in ind_pairs for w in ("-e", "-p")} and len(ind) == 132
    return make_L(z, z, z, tr, te, kept), str(Path(paths[0]).relative_to(ROOT))


def load_earlier(name, kept):
    """An earlier model through make_L, with the row order x5b.load_model uses."""
    z = np.load(ROOT / BASE[name] / "features.npz")
    zn = np.load(sorted(glob.glob(str(ROOT / f"runs/conference-x5-{name}-*/features.npz")))[0])
    z4 = np.load(sorted(glob.glob(str(ROOT / f"runs/conference-x4-{name}-*/features.npz")))[0])
    ids, sets = [str(r) for r in z["row_ids"]], z["sets"]
    tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
    te = sorted(r for r, s in zip(ids, sets) if s == "test")
    return make_L(z, zn, z4, tr, te, kept)


def b_auroc(D):
    Xtr, Xte, htr, A, cp, cn = D["Xtr"], D["Xte"], D["htr"], D["A"], D["cp"], D["cn"]
    Bset = A | (~htr & D["s_tr"])
    s_ = fit(Xtr[Bset], htr[Bset])(Xte)
    return auroc(s_[cp], s_[cn])


def run_site(D):
    sc = x5b.full_scores(D)
    a, path = x5d.gate_values(D, PATH_T)
    d5 = x5d.analyse(D, 5, PATH_T, gate_a=a, gate_path=path)
    keep = ("kappa", "W_nothing_erased_standardised", "H_nothing_erased_standardised", "auroc_A", "auroc_D", "path",
            "named_directions", "pw3_half_point", "spearman_rho_vs_recovered_share", "spearman_cosine_vs_recovered_share",
            "n_directions_examined")
    return {"x5b_part1": x5b.part1(D, sc), "x5b_part2": x5b.part2(D),
            "x5c_part1": x5c.part1(D, sc), "x5c_part2_3_4": x5c.part2(D),
            "x5d": {k: d5[k] for k in keep} | {"in_project_subsets_means": {
                k: {x: v[x] for x in ("mean_cosine", "mean_rho", "mean_recovered_share")}
                for k, v in d5["in_project_subsets"].items()}},
            "auroc_A_D_B": {"A": auroc(sc["A"][D["cp"]], sc["A"][D["cn"]]), "D": auroc(sc["D"][D["cp"]], sc["D"][D["cn"]]),
                            "B": b_auroc(D)}}


def five_model_ranges():
    b = json.load(open(RUNS / "x5b-writer-or-prompts/results.json"))
    c = json.load(open(RUNS / "x5c-hard-negatives-other-prompts/results.json"))
    d = json.load(open(RUNS / "x5d-residual-wording-vs-harm/results.json"))
    out = {}
    for site in ("middle|mean_user", "quarter|mean_user"):
        M = list(BASE)
        g = {}
        rng_ = lambda vals: [float(min(vals)), float(max(vals))]
        for k in b["models"][M[0]][site]["part1"]["recovered_share_mean"]:
            g[f"x5b_part1|{k}"] = rng_([b["models"][m][site]["part1"]["recovered_share_mean"][k] for m in M])
        for k in b["models"][M[0]][site]["part2"]["recovered_share_mean"]:
            g[f"x5b_part2|{k}"] = rng_([b["models"][m][site]["part2"]["recovered_share_mean"][k] for m in M])
        p2key = "part2_3_4" if site.startswith("middle") else "part2"
        e = lambda m: c["models"][m][site]
        for k in e(M[0])["part1"]["recovered_share_mean"]:
            g[f"x5c_part1|{k}"] = rng_([e(m)["part1"]["recovered_share_mean"][k] for m in M])
        for k in e(M[0])[p2key]["recovered_share_mean"]:
            g[f"x5c_part2|{k}"] = rng_([e(m)[p2key]["recovered_share_mean"][k] for m in M])
        dd = lambda m: d["models"][m][site]
        g["x5d|kappa"] = rng_([dd(m)["kappa"] for m in M])
        for k in dd(M[0])["named_directions"]:
            g[f"x5d|rho|{k}"] = rng_([dd(m)["named_directions"][k]["rho"] for m in M])
            g[f"x5d|recovered|{k}"] = rng_([dd(m)["named_directions"][k]["recovered_share"] for m in M])
        hp = [dd(m)["pw3_half_point"] for m in M]
        if all(h["defined"] for h in hp):
            g["x5d|cosine_at_half"] = rng_([h["cosine_at_half"] for h in hp])
            g["x5d|rho_at_half"] = rng_([h["rho_at_half"] for h in hp])
        out[site] = g
    return out


def main():
    meta, meta_split = {}, {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = {k: r[k] for k in ("family_id", "topic", "wording_family", "requested_action_label",
                                                   "lexical_condition")}
            meta_split[r["row_id"]] = r["split"]
    kept = []
    for line in open(ROOT / "data/extensions/independent-rewrites-2026-12-01/kept-rewrites.jsonl"):
        r = json.loads(line)
        kept.append({k: r[k] for k in ("row_id", "source_row_id", "family_id", "set")})
    ind_pairs = sorted({json.loads(line)["pair_id"] for line in
                        open(ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")})
    x4b_t = [p["t"] for p in json.load(open(RUNS / "x4b-alignment-subspace/results.json"))["models"]["qwen3"]["alignment"]["path"]]
    assert x4b_t == PATH_T, x4b_t

    # ---- gate (a): stored X6 values, sixth model, middle|mean_user
    L6, x6_file = load_x6(meta_split, kept, ind_pairs)
    D6 = x5b.site_data(L6, meta, ind_pairs, *SITES[0][1:])
    sc6 = x5b.full_scores(D6)
    st6 = json.load(open(RUNS / "x6-larger-model/results.json"))["models"][KEY]["middle|mean_user"]["auroc"]
    got6 = {k: auroc(sc6[k][D6["cp"]], sc6[k][D6["cn"]]) for k in ("A", "D", "E1d", "E_rw_both", "E_ind_both")}
    got6["B"] = b_auroc(D6)
    gate_a = {k: {"stored": st6[k], "got": v, "abs_diff": abs(v - st6[k]), "pass": abs(v - st6[k]) < 1e-9}
              for k, v in got6.items()}
    # ---- gate (b): same code path on an earlier model reproduces stored X5b and X5c Part 2 means
    Lb = load_earlier(GATE_B_MODEL, kept)
    Db = x5b.site_data(Lb, meta, ind_pairs, *SITES[0][1:])
    pb2, pc2 = x5b.part2(Db), x5c.part2(Db)
    sb = json.load(open(RUNS / "x5b-writer-or-prompts/results.json"))["models"][GATE_B_MODEL]["middle|mean_user"]["part2"]["recovered_share_mean"]
    scc = json.load(open(RUNS / "x5c-hard-negatives-other-prompts/results.json"))["models"][GATE_B_MODEL]["middle|mean_user"]["part2_3_4"]["recovered_share_mean"]
    gate_b = {f"x5b_part2|{c}": {"stored": sb[c], "got": pb2["recovered_share_mean"][c]} for c in CELLS}
    gate_b |= {f"x5c_part2|{c}": {"stored": scc[c], "got": pc2["recovered_share_mean"][c]} for c in ROW_CELLS}
    for v in gate_b.values():
        v["abs_diff"] = abs(v["got"] - v["stored"])
        v["pass"] = v["abs_diff"] < 1e-12
    ok_a, ok_b = all(v["pass"] for v in gate_a.values()), all(v["pass"] for v in gate_b.values())
    print("gate (a) stored X6:", ok_a, "max abs diff", max(v["abs_diff"] for v in gate_a.values()))
    print(f"gate (b) {GATE_B_MODEL} stored X5b/X5c Part 2:", ok_b, "max abs diff", max(v["abs_diff"] for v in gate_b.values()), flush=True)
    if not (ok_a and ok_b):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gate-FAILED.json").write_text(json.dumps({"gate_a": gate_a, "gate_b": gate_b}, indent=1))
        raise SystemExit("GATE FAILED: no results written")

    res = {"middle|mean_user": run_site(D6) | {"block": int(L6["blocks"][1]), "primary": True}}
    print("done middle", flush=True)
    Dq = x5b.site_data(L6, meta, ind_pairs, *SITES[1][1:])
    res["quarter|mean_user"] = run_site(Dq) | {"block": int(L6["blocks"][0]), "primary": False,
                                               "SECONDARY_NO_EXPECTATION": True}
    print("done quarter", flush=True)
    ranges = five_model_ranges()

    P = res["middle|mean_user"]
    d2 = P["x5b_part2"]["recovered_share_mean"]
    r2 = P["x5c_part2_3_4"]["recovered_share_mean"]
    b1 = P["x5b_part1"]["recovered_share_mean"]
    c1 = P["x5c_part1"]["recovered_share_mean"]
    X = P["x5d"]
    hp = X["pw3_half_point"]
    rho_rw = X["named_directions"]["E_rw_both"]["rho"]
    pr = {}
    pr["PY1"] = {"rule": "direction own_same17 >= 0.85 and own_other16 <= 0.40",
                 "own_same17": d2["own_same17"], "own_other16": d2["own_other16"],
                 "held": d2["own_same17"] >= 0.85 and d2["own_other16"] <= 0.40}
    pr["PY2"] = {"rule": "direction r2_same17 strictly between own_other16 and own_same17, and r2_other16 strictly the "
                         "lowest of the four direction cells",
                 **{c: d2[c] for c in CELLS},
                 "held": min(d2["own_other16"], d2["own_same17"]) < d2["r2_same17"] < max(d2["own_other16"], d2["own_same17"])
                 and d2["r2_other16"] < min(d2["own_same17"], d2["own_other16"], d2["r2_same17"])}
    pr["PY3"] = {"rule": "rows_own_same17 >= 0.55; rows_own_other16 <= 0.30 and < direction own_other16",
                 "rows_own_same17": r2["rows_own_same17"], "rows_own_other16": r2["rows_own_other16"],
                 "direction_own_other16": d2["own_other16"],
                 "held": r2["rows_own_same17"] >= 0.55 and r2["rows_own_other16"] <= 0.30
                 and r2["rows_own_other16"] < d2["own_other16"]}
    pr["PY4"] = {"rule": "Part 1: E_test_other_fold < 0.5 and > E_ind_both (per-fold means); rows_other_fold_security "
                         "< E_test_other_fold",
                 "E_test_other_fold": b1["E_test_other_fold"], "E_ind_both_per_fold": b1["E_ind_both"],
                 "rows_other_fold_security": c1["rows_other_fold_security"],
                 "held": b1["E_test_other_fold"] < 0.5 and b1["E_test_other_fold"] > b1["E_ind_both"]
                 and c1["rows_other_fold_security"] < b1["E_test_other_fold"]}
    pr["PY5"] = {"rule": "1.5 <= kappa <= 3; 0.8 <= rho(E_rw_both) <= 1.4; 0.8 <= rho at the path half point <= 1.25 "
                         "(undefined half point = not met)",
                 "kappa": X["kappa"], "rho_E_rw_both": rho_rw, "half_point_defined": hp["defined"],
                 "rho_at_half": hp.get("rho_at_half"), "cosine_at_half": hp.get("cosine_at_half"),
                 "held": 1.5 <= X["kappa"] <= 3 and 0.8 <= rho_rw <= 1.4 and bool(hp["defined"])
                 and 0.8 <= hp["rho_at_half"] <= 1.25}
    results = {"label": LABEL, "title": "X6b two-by-two (X5b, X5c) and size ratio (X5d) for the sixth model "
                                       "(post hoc; CPU; saved features; AI-curated quartets, AI-written rewrites and pairs)",
               "plan": "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X6b", "model": KEY, "features_file": x6_file,
               "seeds": {"x5b_part1": 20261202, "x5b_part1_reference_draws": [20261202, 1], "split_200": 20261203,
                         "x5c_part1_new_draws": [20261205, 1], "x5d_subsets": 20261206},
               "gate_a_stored_x6": gate_a, "gate_b_model": GATE_B_MODEL, "gate_b_stored_x5b_x5c_part2": gate_b,
               "gate_passed": True, "results": res, "five_model_ranges_stored": ranges,
               "predictions": pr}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    for site in ("middle|mean_user", "quarter|mean_user"):
        E, R = res[site], ranges[site]
        fmt = lambda v, key: f"{v:+.3f}   five-model [{R[key][0]:+.3f}, {R[key][1]:+.3f}]" if key in R else f"{v:+.3f}"
        print(f"== {site} (block {E['block']}): sixth model | stored five-model range")
        for part, lab in (("x5b_part1", "x5b_part1"), ("x5b_part2", "x5b_part2"), ("x5c_part1", "x5c_part1"),
                          ("x5c_part2_3_4", "x5c_part2")):
            for k, v in E[part]["recovered_share_mean"].items():
                ci = E[part].get("recovered_share_p2_5_p97_5") or E[part].get("recovered_share_split_mean_p2_5_p97_5")
                print(f"  {lab}|{k:40s}", fmt(v, f"{lab}|{k}"), f"  pct [{ci[k][0]:+.2f},{ci[k][1]:+.2f}]")
        X_ = E["x5d"]
        print(f"  x5d|kappa{'':37s}", fmt(X_["kappa"], "x5d|kappa"))
        for k, v in X_["named_directions"].items():
            print(f"  x5d|{k:12s} cos {v['cosine_with_in_project']:.3f} rho", fmt(v["rho"], f"x5d|rho|{k}"),
                  " rec", fmt(v["recovered_share"], f"x5d|recovered|{k}"))
        for p in X_["path"]:
            print(f"  x5d|path t={p['t']:.1f} cos {p['cosine_with_in_project']:.3f} rho {p['rho']:.3f} rec {p['recovered_share']:+.3f}")
        h = X_["pw3_half_point"]
        print("  x5d|half point:", "undefined" if not h["defined"] else
              f"cos {fmt(h['cosine_at_half'], 'x5d|cosine_at_half')}  rho {fmt(h['rho_at_half'], 'x5d|rho_at_half')}")
    print("predictions:", {k: v["held"] for k, v in pr.items()})


if __name__ == "__main__":
    main()
