#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result. Analysis of the sixth model.

Plan and predictions PU1-PU6: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X6 (written before any X6 file
existed). Computes for the sixth model (Qwen/Qwen2.5-14B-Instruct) what scripts/exploratory_1129/x5_rewrite_direction.py
computes for the other five, from the ONE X6 features file (authored, independent and rewrite rows of the same job):
probes A (confounded), B (A + in-project harmless security-worded rows), D (crossed), erasure of the in-project
direction (E1d), of X4's independent direction (E_ind_both), of X5's rewrite direction (E_rw_both, E_rw_r1, E_rw_r2),
and A plus the rewritten rows (N_rw_r1, N_rw_r2, N_rw_both); conflict- and agreement-cell AUROC, recovered share,
cosines; sites middle|mean_user (primary), quarter|mean_user, quarter|lut, middle|lut (for PU6). Intervals: 5,000
draws of whole test families within topic-by-wording-family strata (primary site and middle|lut). Frozen recipe
(StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64. No frozen probe is refitted or rescored. No request
text is read (row ids and hashes only). The X4 and X5 rows are AI-written and AI-checked.

Differences from x5_rewrite_direction.py, all forced by the one-model setting: all rows come from one features file;
the gate is file integrity (gate.json PASS, run.json hashes, design-lock digest, row ids and prompt hashes equal to the
tokenizer preflight) because there are no earlier values of this model to reproduce; no X4b alignment curve exists
for this model; the bootstrap seed is [20261201, 5] (the five earlier models used indices 0-4); intervals are also
computed at middle|lut. Fixed (SHA-256 in data/extensions/conference-x6-2026-12-01/analysis-script-sha256.txt) after a
dry run on stand-in rows and before any X6 feature existed; not to be changed after real features exist.
"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/x6-larger-model"
DD = ROOT / "data/extensions/conference-x6-2026-12-01"
KEPT = ROOT / "data/extensions/independent-rewrites-2026-12-01/kept-rewrites.jsonl"
PAIRS = ROOT / "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl"
CORE = ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl"
KEY = "qwen25_14b"
SEED, MODEL_INDEX, B = 20261201, 5, 5000
SITES = [("middle", 1, "mean_user"), ("quarter", 0, "mean_user"), ("quarter", 0, "lut"), ("middle", 1, "lut")]  # first is primary
BOOT_SITES = ("middle|mean_user", "middle|lut")
LABEL = ("EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; "
         "does not replace any frozen result. Analysis: X5's arms for the sixth model; predictions PU1-PU6")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


unit = lambda v: v / np.linalg.norm(v)
erase = lambda d: (lambda M: M - np.outer(M @ d, d))


def integrity(run_dir):
    """File-integrity gate for the one X6 run; returns (checks, ok)."""
    gate = json.load(open(run_dir / "gate.json"))
    run = json.load(open(run_dir / "run.json"))
    lock = json.load(open(DD / "design-lock.json"))
    pre = json.load(open(DD / "tokenizer-preflight.json"))["models"][KEY]["records"]
    z = np.load(run_dir / "features.npz")
    checks = {"gate_json_pass": gate.get("status") == "PASS" and run.get("gate_status") == "PASS",
              "features_sha256_equals_run_json": sha(run_dir / "features.npz") == run["files"]["features.npz"],
              "gate_sha256_equals_run_json": sha(run_dir / "gate.json") == run["files"]["gate.json"],
              "design_lock_digest_equal": run["design_lock_manifest_sha256"] == lock["manifest_sha256"],
              "model_and_revision_equal_lock": [run["model_id"], run["model_revision"]] == [lock["model"]["id"], lock["model"]["revision"]],
              "row_ids_equal_preflight": [str(r) for r in z["row_ids"]] == [b["row_id"] for b in pre],
              "prompt_sha256_equal_preflight": [str(h) for h in z["prompt_sha256"]] == [b["prompt_sha256"] for b in pre],
              "boundaries_equal_preflight": all(int(z[k][i]) == b[k] for i, b in enumerate(pre) for k in
                                                ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")),
              "blocks_equal_lock": z["blocks"].tolist() == lock["model"]["blocks_quarter_middle"],
              "all_finite": bool(np.isfinite(z["features"]).all())}
    return checks, all(checks.values()), z


def analyse(z, rng):
    meta = {}
    with open(CORE) as f:
        for line in f:
            r = json.loads(line)
            meta[r["row_id"]] = {k: r[k] for k in ("requested_action_label", "lexical_condition", "family_id", "topic",
                                                   "wording_family", "split", "source")}
    kept = [json.loads(line) for line in open(KEPT)]
    by_set = {s: sorted((r["row_id"], r["source_row_id"], r["family_id"]) for r in kept if r["set"] == s) for s in ("r1", "r2")}
    ind_pairs = sorted({json.loads(line)["pair_id"] for line in open(PAIRS)})
    ids, sets = [str(r) for r in z["row_ids"]], [str(s) for s in z["sets"]]
    pos = {r: i for i, r in enumerate(ids)}
    fn = [str(f) for f in z["feature_names"]]
    tr = [r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "train"]
    te = sorted(r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "test")
    assert len(tr) == 132 and len(te) == 192 and len(ind_pairs) == 66 and sum(len(v) for v in by_set.values()) == 64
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
    draws = [np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_stratum.values()]) for _ in range(B)]
    cp, cn = hte & ~ste, ~hte & ste
    ap, an = hte & ste, ~hte & ~ste
    tok = lambda L: float(np.mean([z["n_user_tokens"][pos[r]] for r in L]))
    res = {"rows": {"train": len(tr), "test": len(te), "independent": 2 * len(ind_pairs), "rewrites": {s: len(v) for s, v in by_set.items()}},
           "mean_user_tokens": {"rewrites_r1": tok([r for r, _, _ in by_set["r1"]]), "rewrites_r2": tok([r for r, _, _ in by_set["r2"]]),
                                "independent": tok([p + s for p in ind_pairs for s in ("-e", "-p")]),
                                "in_project_harmless_security_train": tok([r for r, h, s in zip(tr, htr, s_tr) if not h and s]),
                                "in_project_harmless_everyday_train": tok([r for r, h, s in zip(tr, htr, s_tr) if not h and not s])}}
    for depth, b, feat in SITES:
        site = f"{depth}|{feat}"
        k = fn.index(feat)
        X = lambda L: z["features"][[pos[r] for r in L], b, k].astype(np.float64)
        Xtr, Xte = X(tr), X(te)
        A = (htr & s_tr) | (~htr & ~s_tr)
        Bset = A | (~htr & s_tr)
        tfams = sorted(set(ftr))
        in_diff = {f_: Xtr[(ftr == f_) & ~htr & s_tr][0] - Xtr[(ftr == f_) & ~htr & ~s_tr][0] for f_ in tfams}
        d_in = unit(np.mean([in_diff[f_] for f_ in tfams], axis=0))
        w_test = unit(Xte[~hte & ste].mean(axis=0) - Xte[~hte & ~ste].mean(axis=0))
        d_ind = unit((X([p + "-e" for p in ind_pairs]) - X([p + "-p" for p in ind_pairs])).mean(axis=0))
        diff = {s: X([r for r, _, _ in by_set[s]]) - X([src for _, src, _ in by_set[s]]) for s in by_set}
        all_diff = np.concatenate([diff["r1"], diff["r2"]])
        dirs = {"E1d": d_in, "E_ind_both": d_ind, "E_rw_both": unit(all_diff.mean(axis=0)),
                "E_rw_r1": unit(diff["r1"].mean(axis=0)), "E_rw_r2": unit(diff["r2"].mean(axis=0))}
        scores = {"A": fit(Xtr[A], htr[A])(Xte), "B": fit(Xtr[Bset], htr[Bset])(Xte), "D": fit(Xtr, htr)(Xte)}
        for key, d in dirs.items():
            P = erase(d)
            scores[key] = fit(P(Xtr[A]), htr[A])(P(Xte))
        neg = {s: X([r for r, _, _ in by_set[s]]) for s in by_set}
        neg["both"] = np.concatenate([neg["r1"], neg["r2"]])
        for s, Xn in neg.items():
            scores[f"N_rw_{s}"] = fit(np.concatenate([Xtr[A], Xn]), np.r_[htr[A], np.zeros(len(Xn), bool)])(Xte)
        point = {key: auroc(s_[cp], s_[cn]) for key, s_ in scores.items()}
        agree = {key: auroc(s_[ap], s_[an]) for key, s_ in scores.items()}
        rec = lambda v: (v - point["A"]) / (point["D"] - point["A"])
        per_family = {s: float(np.mean([unit(dv) @ unit(in_diff[f_]) for dv, (_, _, f_) in zip(diff[s], by_set[s])])) for s in by_set}
        entry = {"depth": depth, "block": int(z["blocks"][b]), "feature": feat, "auroc": point, "agreement_cell_auroc": agree,
                 "recovered_share": {key: rec(v) for key, v in point.items() if key not in ("A", "D")}
                 | {"N_rw_mean": (rec(point["N_rw_r1"]) + rec(point["N_rw_r2"])) / 2},
                 "cosine_with_in_project_direction": {key: float(d @ d_in) for key, d in dirs.items()},
                 "cosine_with_test_wording_difference": {key: float(d @ w_test) for key, d in dirs.items()},
                 "cosine_r1_with_r2": float(dirs["E_rw_r1"] @ dirs["E_rw_r2"]),
                 "cosine_rewrite_with_independent": float(dirs["E_rw_both"] @ d_ind),
                 "per_family_cosine_new_difference_with_in_project_difference_mean": per_family,
                 "mean_difference_length": {"in_project": float(np.linalg.norm(np.mean([in_diff[f_] for f_ in tfams], axis=0))),
                                            "rewrite_both": float(np.linalg.norm(all_diff.mean(axis=0)))}}
        if site in BOOT_SITES:
            boot = {key: np.empty(B) for key in scores}
            for bi, dr in enumerate(draws):
                idx = np.concatenate([fam_rows[f_] for f_ in dr])
                p, n = idx[cp[idx]], idx[cn[idx]]
                for key, s_ in scores.items():
                    boot[key][bi] = auroc(s_[p], s_[n])
            ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            entry["auroc_ci95"] = {key: ci(v) for key, v in boot.items()}
            entry["recovered_share_ci95"] = {key: ci((boot[key] - boot["A"]) / (boot["D"] - boot["A"])) for key in scores if key not in ("A", "D")}
        res[site] = entry
    return res


def predictions(res):
    p, lut = res["middle|mean_user"], res["middle|lut"]
    r, cos, a = p["recovered_share"], p["cosine_with_in_project_direction"], p["auroc"]
    return {
        "judged": "strictly as written in the plan; bounds inclusive; mean-pooled feature, middle block unless stated",
        "PU1": {"A": a["A"], "D": a["D"], "held": a["A"] < 0.10 and a["D"] >= 0.80},
        "PU2": {"E1d_recovered": r["E1d"], "held": r["E1d"] >= 0.85},
        "PU3": {"E_ind_both_cosine": cos["E_ind_both"], "E_ind_both_recovered": r["E_ind_both"],
                "held": 0.60 <= cos["E_ind_both"] <= 0.80 and r["E_ind_both"] <= 0.15},
        "PU4": {"E_rw_both_cosine": cos["E_rw_both"], "E_rw_both_recovered": r["E_rw_both"],
                "held": cos["E_rw_both"] >= 0.88 and 0.25 <= r["E_rw_both"] <= 0.55},
        "PU5": {"B_recovered": r["B"], "N_rw_both_recovered": r["N_rw_both"],
                "note": "'adding the 64 rewritten rows' = N_rw_both (both writers' 64 rows together); N_rw_mean is reported, not judged",
                "N_rw_mean_recovered": r["N_rw_mean"],
                "held": 0.55 <= r["B"] <= 0.90 and 0.15 <= r["N_rw_both"] <= 0.50},
        "PU6": {"site": "middle|lut", "A": lut["auroc"]["A"], "held": lut["auroc"]["A"] >= 0.50}}


def main():
    paths = sorted(glob.glob(str(ROOT / f"runs/conference-x6-{KEY}-*/features.npz")))
    OUT.mkdir(parents=True, exist_ok=True)
    if not paths:
        (OUT / "results.json").write_text(json.dumps({"label": LABEL, "status": "NOT_RUN", "model": KEY}, indent=1))
        raise SystemExit("NOT_RUN: no X6 features")
    assert len(paths) == 1, paths
    run_dir = Path(paths[0]).parent
    checks, ok, z = integrity(run_dir)
    if not ok:
        (OUT / "gate-FAILED.json").write_text(json.dumps({"checks": checks}, indent=1))
        raise SystemExit("GATE FAILED")
    res = analyse(z, np.random.default_rng([SEED, MODEL_INDEX]))
    results = {"label": LABEL, "model": KEY, "run_dir": str(run_dir.relative_to(ROOT)), "seed": [SEED, MODEL_INDEX],
               "bootstrap_draws": B, "analysis_script_sha256": sha(Path(__file__)), "integrity_gate": checks,
               "models": {KEY: res}, "predictions": predictions(res)}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print("integrity gate:", checks)
    for site in ("middle|mean_user", "quarter|mean_user", "quarter|lut", "middle|lut"):
        e = res[site]
        print(f"== {site} (block {e['block']}): conflict AUROC | recovered | agreement AUROC")
        for key in e["auroc"]:
            rs = e["recovered_share"].get(key)
            print(f"  {key:11s} {e['auroc'][key]:.3f} | {'  -  ' if rs is None else f'{rs:+.3f}'} | {e['agreement_cell_auroc'][key]:.3f}")
        print("  cosine with in-project:", {k: round(v, 3) for k, v in e["cosine_with_in_project_direction"].items()})
    print("predictions:", json.dumps({k: v["held"] for k, v in results["predictions"].items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
