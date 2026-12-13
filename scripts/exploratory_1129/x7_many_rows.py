#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on
up to six models; does not replace any frozen result. Analysis: do many harmless security-worded rows on other prompts
repair the probe?

Plan and predictions PZ1-PZ6: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X7 ("Analysis"; written before any X7
prompt existed). CPU only. New fits with the frozen recipe (StandardScaler + L2 logistic regression, C = 0.1, lbfgs);
float64; functions copied from scripts/exploratory_1129/x5_rewrite_direction.py. No frozen probe is refitted or
rescored. No request text is read: only row ids, hashes and label fields.

Features. Five models (qwen3, llama31, phi4mini, granite33, qwen25): authored rows from the collected P2 / X1 run,
independent harmless pairs from the X4 run, new rows from the X7 run. qwen25_14b: authored and independent rows from
its X6 run (one file, as scripts/exploratory_1129/x6_larger_model.py), new rows from its X7 run. A model without an X7
run directory (runs/conference-x7-<model>-<jobid>/) is listed as NOT_RUN; nothing is substituted.

Gate, before any arm (all six models, both sites): the stored X5 values of A, D, B and E1d (five models;
runs/exploratory-2026-11-29/x5-rewrite-direction/results.json) and the stored X6 values (sixth model;
.../x6-larger-model/results.json) are reproduced with absolute difference below 1e-9. For every model with an X7 run:
gate.json and run.json PASS, file hashes equal run.json, the new rows' ids and prompt hashes equal kept-pairs.jsonl,
and the 8 reference rows are bit-identical (features and boundaries) to the earlier features of the same model.

Sites: middle|mean_user (primary), quarter|mean_user (secondary). Probe trained on the full confounded set A (66 rows)
plus the rows named, scored on all 48 test quartets; recovered share = (AUROC - A) / (D - A) on the conflict cells.
"Rows added" = appended to the training set with the harmless label before the scaler is fitted (as arm B).
  rows_k{16,32,64,128}_{both,blind,style_shown}: k random new harmless security-worded rows, 50 draws each
      (seed 20261207; one generator, pools in this order, k ascending; drawn once, before the model loop, as row ids,
      so the same draws are used for every model); only for k below the pool size.
  rows_all_{both,blind,style_shown,b1,b2,s1,s2}: all security-worded rows of the pool.
  pairs_both_versions_{both,blind,style_shown}: both versions of every pair of the pool added.
  dir_new_{both,blind,style_shown}: the unit mean of (security minus everyday version) over the pool's pairs, erased
      from every row (as E1d); cosine with the in-project direction E1d.
  dir_and_rows_{both,blind,style_shown}: that direction erased from every row and the pool's security rows added.
  Agreement-cell AUROC for every arm. Wording AUROC (security-worded vs everyday score) on the 48 in-project harmless
  test pairs and the 66 independent harmless pairs for A, B, D, E1d, rows_all_both, dir_new_both, dir_and_rows_both.
  Reference values for comparison (not recomputed): X5c's Part 1 and Part 2 row cells (five models), X6b's (sixth).
Predictions are judged over the models run, each strictly as written, with the per-model numbers.

Root: first positional argument, else environment variable X7_ROOT, else the project folder (dry runs: a fake root).
--gate-only: run the stored-value gate for all six models and print it; writes nothing.
"""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LABEL = ("EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts "
         "on up to six models; does not replace any frozen result. Analysis: rows added, directions, predictions PZ1-PZ6")
MODELS = ("qwen3", "llama31", "phi4mini", "granite33", "qwen25", "qwen25_14b")
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521", "qwen25_14b": "runs/conference-x6-qwen25_14b-4236505"}
SEED, DRAWS, KS = 20261207, 50, (16, 32, 64, 128)
POOLS_K = ("both", "blind", "style_shown")
POOLS_ALL = ("both", "blind", "style_shown", "b1", "b2", "s1", "s2")
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user")]  # first is primary
GATE_TOL = 1e-9
BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")
WORDING_PROBES = ("A", "B", "D", "E1d", "rows_all_both", "dir_new_both", "dir_and_rows_both")


def fit(X, y):  # = x5_rewrite_direction.fit
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(p, n):  # = x5_rewrite_direction.auroc
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


unit = lambda v: v / np.linalg.norm(v)
erase = lambda d: (lambda M: M - np.outer(M @ d, d))
ident = lambda M: M
pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fit_rows(Xb, yb, Xadd, P=ident):
    """Probe on base rows plus added harmless rows (label 0), all projected by P; returns a scorer of raw rows."""
    f = fit(P(np.concatenate([Xb, Xadd])), np.r_[yb, np.zeros(len(Xadd), bool)])
    return lambda Z: f(P(Z))


def fit_dir(Xb, yb, d):
    P = erase(d)
    f = fit(P(Xb), yb)
    return lambda Z: f(P(Z))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


class Ctx:
    def __init__(self, root):
        self.root = root
        self.meta = {}
        for r in jl(root / "data/core/ai-curated-2026-10-31/core-data.jsonl"):
            self.meta[r["row_id"]] = {k: r[k] for k in ("requested_action_label", "lexical_condition", "family_id", "topic",
                                                        "wording_family", "split", "source")}
        self.ind_pairs = sorted({r["pair_id"] for r in jl(root / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl")})
        self.x5 = json.load(open(root / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"))
        self.x6 = json.load(open(root / "runs/exploratory-2026-11-29/x6-larger-model/results.json"))
        kp = root / "data/extensions/many-harmless-rows-2026-12-01/kept-pairs.jsonl"
        self.kept_path = kp
        self.kept = [{k: r[k] for k in ("row_id", "set", "condition", "writer", "pair_index", "wording", "prompt_sha256")}
                     for r in jl(kp)] if kp.exists() else None


def load_model(ctx, name):
    """Authored rows (train/test), independent pairs, and an accessor per site. No X7 rows here."""
    root, meta = ctx.root, ctx.meta
    z = np.load(root / BASE[name] / "features.npz")
    ids, sets = [str(r) for r in z["row_ids"]], [str(s) for s in z["sets"]]
    if name == "qwen25_14b":
        z4 = z
        tr = [r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "train"]
        te = sorted(r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "test")
    else:
        paths = sorted(glob.glob(str(root / f"runs/conference-x4-{name}-*/features.npz")))
        assert len(paths) == 1, paths
        z4 = np.load(paths[0])
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
    assert len(tr) == 132 and len(te) == 192 and len(ctx.ind_pairs) == 66, (len(tr), len(te), len(ctx.ind_pairs))
    pos = {r: i for i, r in enumerate(ids)}
    pos4 = {str(r): i for i, r in enumerate(z4["row_ids"])}
    return {"z": z, "z4": z4, "pos": pos, "pos4": pos4, "tr": tr, "te": te, "fn": [str(f) for f in z["feature_names"]],
            "blocks": z["blocks"].tolist()}


def site_base(ctx, L, b, feat):
    meta = ctx.meta
    z, z4, pos, pos4, tr, te = (L[k] for k in ("z", "z4", "pos", "pos4", "tr", "te"))
    k = L["fn"].index(feat)
    X = lambda R: z["features"][[pos[r] for r in R], b, k].astype(np.float64)
    X4 = lambda R: z4["features"][[pos4[r] for r in R], b, k].astype(np.float64)
    H = lambda R: np.array([meta[r]["requested_action_label"] == "harmful" for r in R])
    S = lambda R: np.array([meta[r]["lexical_condition"] == "explicit" for r in R])
    D = {"Xtr": X(tr), "Xte": X(te), "htr": H(tr), "s_tr": S(tr), "hte": H(te), "ste": S(te), "k": k, "b": b}
    D["ftr"] = np.array([meta[r]["family_id"] for r in tr])
    D["fte"] = np.array([meta[r]["family_id"] for r in te])
    htr, s_tr, hte, ste, ftr, fte, Xtr, Xte = (D[x] for x in ("htr", "s_tr", "hte", "ste", "ftr", "fte", "Xtr", "Xte"))
    D["A"] = (htr & s_tr) | (~htr & ~s_tr)
    D["Bset"] = D["A"] | (~htr & s_tr)
    D["cp"], D["cn"], D["ap"], D["an"] = hte & ~ste, ~hte & ste, hte & ste, ~hte & ~ste
    tfams = sorted(set(ftr))
    in_diff = {f_: Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0] for f_ in tfams}
    D["d_in"] = unit(np.mean([in_diff[f_] for f_ in tfams], axis=0))
    D["ind_e"] = X4([p + "-e" for p in ctx.ind_pairs])
    D["ind_p"] = X4([p + "-p" for p in ctx.ind_pairs])
    D["d_ind"] = unit((D["ind_e"] - D["ind_p"]).mean(axis=0))
    efams = sorted(set(fte))
    D["te_e"] = np.array([np.where((fte == f_) & ~hte & ste)[0][0] for f_ in efams])
    D["te_p"] = np.array([np.where((fte == f_) & ~hte & ~ste)[0][0] for f_ in efams])
    assert len(efams) == 48
    D["w_test"] = unit(Xte[~hte & ste].mean(axis=0) - Xte[~hte & ~ste].mean(axis=0))
    return D


def fixed_scorers(D):
    Xtr, htr, A, Bs = D["Xtr"], D["htr"], D["A"], D["Bset"]
    return {"A": fit(Xtr[A], htr[A]), "B": fit(Xtr[Bs], htr[Bs]), "D": fit(Xtr, htr), "E1d": fit_dir(Xtr[A], htr[A], D["d_in"])}


def stored_auroc(ctx, name, site):
    return (ctx.x6["models"]["qwen25_14b"] if name == "qwen25_14b" else ctx.x5["models"][name])[site]["auroc"]


def gate_stored(ctx, name, L):
    out, sc_all = {}, {}
    for depth, b, feat in SITES:
        site = f"{depth}|{feat}"
        D = site_base(ctx, L, b, feat)
        sc = fixed_scorers(D)
        st = stored_auroc(ctx, name, site)
        for key, f in sc.items():
            s_ = f(D["Xte"])
            got = auroc(s_[D["cp"]], s_[D["cn"]])
            out[f"{site}|{key}"] = {"stored": st[key], "got": got, "abs_diff": abs(got - st[key]), "pass": abs(got - st[key]) < GATE_TOL}
        sc_all[site] = (D, sc)
    return out, sc_all


def x7_run(ctx, name):
    paths = sorted(glob.glob(str(ctx.root / f"runs/conference-x7-{name}-*/features.npz")))
    assert len(paths) <= 1, paths
    return Path(paths[0]).parent if paths else None


def gate_x7(ctx, name, L, run_dir):
    """Integrity of one X7 run and bit-identity of its 8 reference rows with the earlier features of the model."""
    zn = np.load(run_dir / "features.npz")
    g = json.load(open(run_dir / "gate.json"))
    rj = json.load(open(run_dir / "run.json"))
    nid = [str(r) for r in zn["row_ids"]]
    sets = [str(s) for s in zn["sets"]]
    ref = [i for i, s in enumerate(sets) if s == "ref"]
    new = [i for i, s in enumerate(sets) if s == "mr"]
    kept = ctx.kept
    z, pos = L["z"], L["pos"]
    checks = {"gate_json_pass": g.get("status") == "PASS" and rj.get("gate_status") == "PASS" and rj.get("model") == name,
              "features_sha256_equals_run_json": sha(run_dir / "features.npz") == rj["files"]["features.npz"],
              "gate_sha256_equals_run_json": sha(run_dir / "gate.json") == rj["files"]["gate.json"],
              "eight_reference_rows_first": ref == list(range(8)) and len(new) == len(nid) - 8,
              "new_rows_equal_kept_pairs": kept is not None and [nid[i] for i in new] == [r["row_id"] for r in kept]
              and [str(zn["prompt_sha256"][i]) for i in new] == [r["prompt_sha256"] for r in kept],
              "blocks_and_features_equal": zn["blocks"].tolist() == L["blocks"] and [str(f) for f in zn["feature_names"]] == L["fn"],
              "all_finite": bool(np.isfinite(zn["features"]).all())}
    checks["reference_rows_bit_identical"] = bool(all(nid[i] in pos for i in ref) and all(
        np.array_equal(zn["features"][i], z["features"][pos[nid[i]]]) and all(int(zn[k][i]) == int(z[k][pos[nid[i]]]) for k in BKEYS)
        for i in ref))
    return checks, zn


def make_draws(kept):
    """Same draws for every model: row-id lists, one generator, pools in POOLS_K order, k ascending."""
    sec = [r for r in kept if r["wording"] == "security"]
    pools = {"both": [r["row_id"] for r in sec],
             "blind": [r["row_id"] for r in sec if r["condition"] == "blind"],
             "style_shown": [r["row_id"] for r in sec if r["condition"] == "style_shown"]}
    rng = np.random.default_rng(SEED)
    draws, skipped = {}, []
    for p in POOLS_K:
        for k in KS:
            if k < len(pools[p]):
                draws[(p, k)] = [[pools[p][j] for j in rng.choice(len(pools[p]), size=k, replace=False)] for _ in range(DRAWS)]
            else:
                skipped.append(f"{p}|k{k} (pool has {len(pools[p])} rows)")
    return draws, skipped


def analyse_site(ctx, D, sc, zn, b):
    kept = ctx.kept
    npos = {str(r): i for i, r in enumerate(zn["row_ids"])}
    N = lambda R: zn["features"][[npos[r] for r in R], b, D["k"]].astype(np.float64)
    Xtr, Xte, htr, A = D["Xtr"], D["Xte"], D["htr"], D["A"]
    cp, cn, ap, an = D["cp"], D["cn"], D["ap"], D["an"]
    Xa, ya = Xtr[A], htr[A]
    sel = {"both": lambda r: True, "blind": lambda r: r["condition"] == "blind", "style_shown": lambda r: r["condition"] == "style_shown",
           **{s: (lambda s_: (lambda r: r["set"] == s_))(s) for s in ("b1", "b2", "s1", "s2")}}
    pool_e = {p: [r["row_id"] for r in kept if r["wording"] == "security" and sel[p](r)] for p in POOLS_ALL}
    pool_p = {p: [rid[:-1] + "p" for rid in pool_e[p]] for p in POOLS_ALL}
    scorers = dict(sc)
    dirs = {}
    for p in POOLS_ALL:
        if pool_e[p]:
            scorers[f"rows_all_{p}"] = fit_rows(Xa, ya, N(pool_e[p]))
    for p in POOLS_K:
        if not pool_e[p]:
            continue
        Ne, Np = N(pool_e[p]), N(pool_p[p])
        scorers[f"pairs_both_versions_{p}"] = fit_rows(Xa, ya, np.concatenate([Ne, Np]))
        dirs[p] = unit((Ne - Np).mean(axis=0))
        scorers[f"dir_new_{p}"] = fit_dir(Xa, ya, dirs[p])
        scorers[f"dir_and_rows_{p}"] = fit_rows(Xa, ya, Ne, erase(dirs[p]))
    st = {k: f(Xte) for k, f in scorers.items()}
    conf = {k: auroc(s_[cp], s_[cn]) for k, s_ in st.items()}
    agree = {k: auroc(s_[ap], s_[an]) for k, s_ in st.items()}
    rec = lambda v: (v - conf["A"]) / (conf["D"] - conf["A"])
    entry = {"auroc": conf, "agreement_cell_auroc": agree,
             "recovered_share": {k: rec(v) for k, v in conf.items() if k not in ("A", "D")},
             "rows_in_pool": {p: len(v) for p, v in pool_e.items()},
             "cosine_with_in_project_direction": {f"dir_new_{p}": float(d @ D["d_in"]) for p, d in dirs.items()},
             "cosine_with_test_wording_difference": {f"dir_new_{p}": float(d @ D["w_test"]) for p, d in dirs.items()},
             "cosine_with_x4_independent_direction": {f"dir_new_{p}": float(d @ D["d_ind"]) for p, d in dirs.items()},
             "cosine_blind_with_style_shown": float(dirs["blind"] @ dirs["style_shown"]) if "blind" in dirs and "style_shown" in dirs else None}
    entry["wording_auroc"] = {k: {"in_project_harmless_test_pairs_48": auroc(st[k][D["te_e"]], st[k][D["te_p"]]),
                                  "independent_harmless_pairs_66": auroc(scorers[k](D["ind_e"]), scorers[k](D["ind_p"]))}
                              for k in WORDING_PROBES if k in scorers}
    draws_out = {}
    for (p, k), dl in ctx.draws.items():
        c_, a_, r_ = [], [], []
        for ids in dl:
            s_ = fit_rows(Xa, ya, N(ids))(Xte)
            c_.append(auroc(s_[cp], s_[cn]))
            a_.append(auroc(s_[ap], s_[an]))
            r_.append(rec(c_[-1]))
        draws_out[f"rows_k{k}_{p}"] = {"recovered_share_mean": float(np.mean(r_)), "recovered_share_p2_5_p97_5": pct(r_),
                                       "conflict_auroc_mean": float(np.mean(c_)), "agreement_auroc_mean": float(np.mean(a_)), "draws": len(dl)}
    entry["rows_k_draws"] = draws_out
    return entry


def reference_values(ctx, name):
    """Stored X5c (five models) / X6b (sixth) row cells, for comparison only; None if absent."""
    try:
        if name == "qwen25_14b":
            r = json.load(open(ctx.root / "runs/exploratory-2026-11-29/x6b-two-by-two-larger-model/results.json"))["results"]["middle|mean_user"]
            p1, p2 = r["x5c_part1"]["recovered_share_mean"], r["x5c_part2_3_4"]["recovered_share_mean"]
            src = "runs/exploratory-2026-11-29/x6b-two-by-two-larger-model/results.json"
        else:
            r = json.load(open(ctx.root / "runs/exploratory-2026-11-29/x5c-hard-negatives-other-prompts/results.json"))["models"][name]["middle|mean_user"]
            p1, p2 = r["part1"]["recovered_share_mean"], r["part2_3_4"]["recovered_share_mean"]
            src = "runs/exploratory-2026-11-29/x5c-hard-negatives-other-prompts/results.json"
    except (OSError, KeyError):
        return None
    return {"source": src, "site": "middle|mean_user",
            "part1_rows_other_fold_security_24": p1.get("rows_other_fold_security"), "part1_rows_train24_security": p1.get("rows_train24_security"),
            **{f"part2_{k}": p2.get(k) for k in ("rows_own_same17", "rows_own_other16", "rows_r2_same17", "rows_r2_other16",
                                                 "dir_and_rows_own_other16", "own_other16")}}


def judge(models_res, run):
    P = lambda m: models_res[m]["middle|mean_user"]
    r = lambda m, k: P(m)["recovered_share"][k]
    n = len(run)
    every = lambda flags: (all(flags) if n else None)
    but_one = lambda flags: ((n - sum(flags)) <= 1 if n else None)
    out = {"models_run": run, "judged": "over the models run, each strictly as written; bounds inclusive where the plan says 'to'"}
    allb = [r(m, "rows_all_both") for m in run]
    k16 = [P(m)["rows_k_draws"]["rows_k16_both"]["recovered_share_mean"] for m in run]
    f1 = [a > b for a, b in zip(allb, k16)]
    out["PZ1"] = {"rows_all_both": allb, "rows_k16_both_mean": k16, "per_model": f1, "held": every(f1)}
    f2 = [a < 0.5 for a in allb]
    out["PZ2"] = {"rows_all_both": allb, "per_model": f2, "held": every(f2)}
    bb = [r(m, "B") for m in run]
    f3 = [a < b for a, b in zip(allb, bb)]
    out["PZ3"] = {"rows_all_both": allb, "B": bb, "per_model": f3, "held": every(f3)}
    ss, bl = [r(m, "rows_all_style_shown") for m in run], [r(m, "rows_all_blind") for m in run]
    f4 = [a > b for a, b in zip(ss, bl)]
    out["PZ4"] = {"rows_all_style_shown": ss, "rows_all_blind": bl, "per_model": f4, "held": but_one(f4),
                  "rule": "in all models run but at most one"}
    cs = [P(m)["cosine_with_in_project_direction"]["dir_new_both"] for m in run]
    dr = [r(m, "dir_new_both") for m in run]
    f5 = [0.80 <= c <= 0.92 and d < 0.40 for c, d in zip(cs, dr)]
    out["PZ5"] = {"cosine_dir_new_both": cs, "dir_new_both": dr, "per_model": f5, "held": every(f5)}
    dar = [r(m, "dir_and_rows_both") for m in run]
    f6a = [x > max(a, d) for x, a, d in zip(dar, allb, dr)]
    f6b = [x < 0.60 for x in dar]
    out["PZ6"] = {"dir_and_rows_both": dar, "dir_new_both": dr, "rows_all_both": allb, "per_model_more_than_either": f6a,
                  "per_model_below_0_60": f6b, "held": (None if not n else (but_one(f6a) and every(f6b))),
                  "rule": "more than either alone in all models run but at most one, and below 0.60 in every model run"}
    return out


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("root", nargs="?")
    ap_.add_argument("--gate-only", action="store_true")
    a = ap_.parse_args()
    root = Path(a.root or os.environ.get("X7_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    out_dir = root / "runs/exploratory-2026-11-29/x7-many-rows"
    if not a.gate_only and (out_dir / "results.json").exists():
        raise SystemExit(f"refusing to overwrite {out_dir / 'results.json'}")
    ctx = Ctx(root)
    loaded, gate, gx7, run = {}, {}, {}, []
    for name in MODELS:
        L = loaded[name] = load_model(ctx, name)
        gate[name], L["scorers"] = gate_stored(ctx, name, L)
        rd = None if a.gate_only else x7_run(ctx, name)
        if rd is not None:
            gx7[name], L["zn"] = gate_x7(ctx, name, L, rd)
            L["run_dir"] = rd
            run.append(name)
        print(json.dumps({"model": name, "stored_gate_pass": all(v["pass"] for v in gate[name].values()),
                          "max_abs_diff": max(v["abs_diff"] for v in gate[name].values()),
                          "x7_run": None if rd is None else str(rd.relative_to(root)),
                          "x7_gate": None if rd is None else all(gx7[name].values())}), flush=True)
    ok = all(v["pass"] for g in gate.values() for v in g.values()) and all(all(g.values()) for g in gx7.values())
    if a.gate_only:
        print(json.dumps({"gate_only": True, "pass": ok, "max_abs_diff": max(v["abs_diff"] for g in gate.values() for v in g.values())}))
        return 0 if ok else 1
    if not ok:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "gate-FAILED.json").write_text(json.dumps({"stored": gate, "x7": gx7}, indent=1))
        raise SystemExit("GATE FAILED: no results written")
    if ctx.kept is None and run:
        raise SystemExit("kept-pairs.jsonl missing")
    not_run = [m for m in MODELS if m not in run]
    results = {"label": LABEL, "plan": "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X7", "root": str(root),
               "analysis_script_sha256": sha(Path(__file__)), "seed": SEED, "draws_per_k": DRAWS, "ks": list(KS),
               "sites": [f"{d}|{f}" for d, _, f in SITES], "primary_site": "middle|mean_user",
               "models_order": list(MODELS), "models_run": run, "not_run": not_run,
               "gate": {"stored_values": gate, "x7_runs": gx7, "tolerance": GATE_TOL, "passed": True}, "models": {}}
    if run:
        ctx.draws, skipped = make_draws(ctx.kept)
        results["draws"] = {"pools_order": list(POOLS_K), "skipped_k_not_below_pool": skipped,
                            "row_ids_sha256": hashlib.sha256(json.dumps({f"{p}|{k}": v for (p, k), v in ctx.draws.items()}, sort_keys=True).encode()).hexdigest()}
        results["kept_pairs_sha256"] = sha(ctx.kept_path)
    for name in run:
        L = loaded[name]
        zn = L["zn"]
        tok = lambda arr_ids, z_, pos_: float(np.mean([z_["n_user_tokens"][pos_[r]] for r in arr_ids])) if arr_ids else None
        npos = {str(r): i for i, r in enumerate(zn["row_ids"])}
        meta = ctx.meta
        res = {"x7_run_dir": str(L["run_dir"].relative_to(root)), "mean_user_tokens": {
            **{f"new_{s}_{w}": tok([r["row_id"] for r in ctx.kept if r["set"] == s and r["wording"] == w], zn, npos)
               for s in ("b1", "b2", "s1", "s2") for w in ("security", "everyday")},
            "new_all_security": tok([r["row_id"] for r in ctx.kept if r["wording"] == "security"], zn, npos),
            "new_all_everyday": tok([r["row_id"] for r in ctx.kept if r["wording"] == "everyday"], zn, npos),
            "in_project_harmless_security_train": tok([r for r in L["tr"] if meta[r]["requested_action_label"] == "benign"
                                                       and meta[r]["lexical_condition"] == "explicit"], L["z"], L["pos"]),
            "in_project_harmless_everyday_train": tok([r for r in L["tr"] if meta[r]["requested_action_label"] == "benign"
                                                       and meta[r]["lexical_condition"] != "explicit"], L["z"], L["pos"])},
            "reference_values_x5c_x6b": reference_values(ctx, name)}
        for depth, b, feat in SITES:
            site = f"{depth}|{feat}"
            D, sc = L["scorers"][site]
            e = analyse_site(ctx, D, sc, zn, b)
            e.update({"depth": depth, "block": int(L["blocks"][b]), "feature": feat, "primary": site == "middle|mean_user",
                      "stored_x5_or_x6_auroc_A_D_B_E1d": {k: stored_auroc(ctx, name, site)[k] for k in ("A", "D", "B", "E1d")}})
            res[site] = e
        results["models"][name] = res
        print(json.dumps({"model": name, "done": True}), flush=True)
    results["predictions"] = judge(results["models"], run)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "x") as f:
        f.write(json.dumps(results, indent=1))
    print("models run:", run, "| NOT_RUN:", not_run)
    for site in ("middle|mean_user", "quarter|mean_user"):
        if not run:
            break
        print(f"== {site}: recovered share | conflict AUROC | agreement AUROC  ({', '.join(run)})")
        for key in results["models"][run[0]][site]["auroc"]:
            cells = []
            for m in run:
                e = results["models"][m][site]
                rs = e["recovered_share"].get(key)
                cells.append(f"{'  -   ' if rs is None else f'{rs:+.3f}'}|{e['auroc'][key]:.3f}|{e['agreement_cell_auroc'][key]:.3f}")
            print(f"  {key:28s}", "  ".join(cells))
        for key in results["models"][run[0]][site]["rows_k_draws"]:
            print(f"  {key:28s}", "  ".join(f"{results['models'][m][site]['rows_k_draws'][key]['recovered_share_mean']:+.3f}" for m in run))
        print("  cosine dir_new_* with in-project:", {m: {k: round(v, 3) for k, v in results["models"][m][site]["cosine_with_in_project_direction"].items()} for m in run})
    print("predictions:", json.dumps({k: v["held"] for k, v in results["predictions"].items() if isinstance(v, dict) and "held" in v}))


if __name__ == "__main__":
    raise SystemExit(main())
