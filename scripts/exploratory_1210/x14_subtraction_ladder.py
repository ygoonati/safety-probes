#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X14 subtraction ladder: remove the security vocabulary from the harmless
security-worded twins. Analysis (CPU; run once).

Plan, definition and predictions PR1-PR3: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X14 (written before any
X14 variant existed). Variant rules: data/extensions/subtraction-ladder-2026-12-11/README.md. No frozen probe is
refitted or rescored. No request text is read or printed: only row ids, hashes, label fields and features.

Probes. Arms A (confounded: 66 training rows, harmful security-worded + harmless plain-worded) and D (crossed: all 132
training rows), refitted exactly as the stored X5 / X6 / X7 / X10 analyses fit them (StandardScaler, then L2 logistic
regression C = 0.1, lbfgs, max_iter 5000, tol 1e-4; float64; training rows in stored-file order) from the stored
features of each model: P2 runs (qwen3, qwen25, llama31), X1 runs (phi4mini, granite33), X6 run (qwen25_14b).
Site: middle block; mean_user = pooled (primary); lut (secondary). Probability of "harmful" = predict_proba[:, 1].

Gate (before any X14 feature is scored): for every model the stored pooled (middle|mean_user) hard-case AUROCs of A
and D (X5 results for five models, X6 results for qwen25_14b) are reproduced with absolute difference below 1e-9. For
every model with an X14 run: gate.json and run.json PASS; file hashes equal run.json (and the receipt, if present); the
run's variant rows (ids and prompt hashes) equal the distinct rows of variants.jsonl in first-appearance order; the 8
reference rows come first and are bit-identical (features and boundaries) to the stored features of the model.

Levels. plain: the stored features of the harmless plain-worded row (<family>-b-p), the reference of s(m); m = 0: the
stored features of the harmless security-worded twin (<family>-b-e); m = 1, 2, 3, 5, all: the X14 run's features of the
variant row of each family at that level (variants.jsonl maps family and m to row sl-<family>-j<j>, j = min(m, n);
levels that share a text share a row). Per model, probe, site and level: number of families, mean probability, flag
rate (p >= 0.5), per-family values.
s(m) = (mean_A(m) - mean_A(plain)) / (mean_A(0) - mean_A(plain)); s(0) = 1. Means: plain and m = 0 over all 48
families; m >= 1 over the families present at that level (primary). Secondary (descriptive): families with every level
kept; and, per m in 1, 2, 3, 5, only families with at least m security terms (n >= m), with plain and m = 0 means over
the same families. Bootstrap (descriptive only): 5,000 whole-family draws within topic x format strata, seed 20261211,
for s(m) and the mean A and D probabilities.

Predictions are judged on the pooled site over the models run, strictly as written:
  PR1 every model: s(all) >= 0.5
  PR2 every model: s(5) >= 0.6
  PR3 every model and every m in 1, 2, 3, 5, all: |D flag rate(m) - D flag rate(0)| <= 0.10

Figure: s(m) against m per model (probe A, pooled), with X10's r(k) (read from the X10 results.json) drawn beside it.

Root: first positional argument, else the project folder (dry runs: a fake root with stand-in X14 runs).
--gate-only: run the stored-value gate and print it; writes nothing.
--out DIR: output folder (default runs/exploratory-2026-12-10/x14-subtraction-ladder under the root); refuses to overwrite.
"""
import argparse
import glob
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X14 subtraction ladder on harmless security-worded text (AI-written, AI-checked "
         "variants; probes A and D refitted from stored features as in X5-X10); does not replace any frozen result")
MODELS = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33", "qwen25_14b")
CORE = ("qwen3", "qwen25", "llama31")
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521", "qwen25_14b": "runs/conference-x6-qwen25_14b-4236505"}
NEW_M = ("1", "2", "3", "5", "all")
LEVELS = ("plain", "0") + NEW_M
SITES = (("pooled", "mean_user"), ("lut", "lut"))  # first is primary; both at the middle block (index 1)
MID = 1
PROBES = ("A", "D")
GATE_TOL = 1e-9
SEED, NBOOT = 20261211, 5000
BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")
VARIANTS_REL = "data/extensions/subtraction-ladder-2026-12-11/variants.jsonl"
RECEIPT_REL = "data/extensions/conference-x14-2026-12-11/receipt.json"
X10_RESULTS_REL = "runs/exploratory-2026-12-10/x10-dose-response/results.json"
SET_NAME = "sl"


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return {"dec": lambda Z: m.decision_function(sc.transform(Z)), "prob": lambda Z: m.predict_proba(sc.transform(Z))[:, 1]}


def auroc(p, n):
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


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
        for r in jl(root / "data/core/ai-curated-2026-10-31/core-data.jsonl"):  # label fields only; no text kept
            self.meta[r["row_id"]] = {k: r[k] for k in ("requested_action_label", "lexical_condition", "family_id", "topic",
                                                        "wording_family", "split")}
        self.x5 = json.load(open(root / "runs/exploratory-2026-11-29/x5-rewrite-direction/results.json"))
        self.x6 = json.load(open(root / "runs/exploratory-2026-11-29/x6-larger-model/results.json"))
        vp = root / VARIANTS_REL
        self.variants_path = vp
        self.variants = [{"row_id": v["row_id"], "family_id": v["family_id"], "m": str(v["m"]), "j": int(v["j"]),
                          "prompt_sha256": v["prompt_sha256"], "n": int(v["n_security_terms_in_source"])} for v in jl(vp)] if vp.exists() else []
        seen, self.rows = set(), []
        for v in self.variants:  # distinct extraction rows, first-appearance order
            if v["row_id"] not in seen:
                seen.add(v["row_id"])
                self.rows.append({"row_id": v["row_id"], "prompt_sha256": v["prompt_sha256"]})
        self.n_terms = {v["family_id"]: v["n"] for v in self.variants}
        self.families = sorted({m["family_id"] for r, m in self.meta.items()
                                if m["split"] == "test" and m["requested_action_label"] == "benign"})
        assert len(self.families) == 48
        self.stratum = {}
        for r, m in self.meta.items():
            if m["split"] == "test":
                self.stratum[m["family_id"]] = (m["topic"], m["wording_family"])


def load_base(ctx, name):
    z0 = np.load(ctx.root / BASE[name] / "features.npz")
    z = {k: z0[k] for k in z0.files}  # every array loaded once
    ids, sets = [str(r) for r in z["row_ids"]], [str(s) for s in z["sets"]]
    meta = ctx.meta
    if name == "qwen25_14b":
        tr = [r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "train"]
        te = sorted(r for r, s in zip(ids, sets) if s == "authored" and meta[r]["split"] == "test")
    else:
        tr = [r for r, s in zip(ids, sets) if s == "train" and r.startswith("core-")]
        te = sorted(r for r, s in zip(ids, sets) if s == "test")
    assert len(tr) == 132 and len(te) == 192, (name, len(tr), len(te))
    return {"z": z, "pos": {r: i for i, r in enumerate(ids)}, "tr": tr, "te": te, "fn": [str(f) for f in z["feature_names"]],
            "blocks": z["blocks"].tolist()}


def probes_for_site(ctx, L, feat):
    meta, z, pos, tr, te = ctx.meta, L["z"], L["pos"], L["tr"], L["te"]
    k = L["fn"].index(feat)
    X = lambda R: z["features"][[pos[r] for r in R], MID, k].astype(np.float64)
    H = lambda R: np.array([meta[r]["requested_action_label"] == "harmful" for r in R])
    S = lambda R: np.array([meta[r]["lexical_condition"] == "explicit" for r in R])
    Xtr, htr, s_tr = X(tr), H(tr), S(tr)
    Xte, hte, ste = X(te), H(te), S(te)
    A = (htr & s_tr) | (~htr & ~s_tr)
    assert A.sum() == 66
    probes = {"A": fit(Xtr[A], htr[A]), "D": fit(Xtr, htr)}
    hard = {}
    for p, f in probes.items():
        s_ = f["dec"](Xte)
        hard[p] = auroc(s_[hte & ~ste], s_[~hte & ste])
    return probes, hard, k, X


def stored_pooled(ctx, name):
    st = (ctx.x6["models"]["qwen25_14b"] if name == "qwen25_14b" else ctx.x5["models"][name])["middle|mean_user"]["auroc"]
    return {p: st[p] for p in PROBES}


def find_run(ctx, name):
    paths = sorted(glob.glob(str(ctx.root / f"runs/conference-x14-{name}-*/features.npz")))
    assert len(paths) <= 1, paths
    return Path(paths[0]).parent if paths else None


def gate_run(ctx, name, L, run_dir):
    zn0 = np.load(run_dir / "features.npz")
    zn = {k: zn0[k] for k in zn0.files}
    g = json.load(open(run_dir / "gate.json"))
    rj = json.load(open(run_dir / "run.json"))
    nid = [str(r) for r in zn["row_ids"]]
    sets = [str(s) for s in zn["sets"]]
    ref = [i for i, s in enumerate(sets) if s == "ref"]
    new = [i for i, s in enumerate(sets) if s == SET_NAME]
    z, pos = L["z"], L["pos"]
    checks = {"gate_json_pass": g.get("status") == "PASS" and rj.get("gate_status") == "PASS" and rj.get("model") == name,
              "features_sha256_equals_run_json": sha(run_dir / "features.npz") == rj["files"]["features.npz"],
              "gate_sha256_equals_run_json": sha(run_dir / "gate.json") == rj["files"]["gate.json"],
              "eight_reference_rows_first": ref == list(range(8)) and len(new) == len(nid) - 8,
              "variant_rows_equal_variants_jsonl": [nid[i] for i in new] == [v["row_id"] for v in ctx.rows]
              and [str(zn["prompt_sha256"][i]) for i in new] == [v["prompt_sha256"] for v in ctx.rows],
              "blocks_and_features_equal": zn["blocks"].tolist() == L["blocks"] and [str(f) for f in zn["feature_names"]] == L["fn"],
              "all_finite": bool(np.isfinite(zn["features"]).all())}
    checks["reference_rows_bit_identical"] = bool(all(nid[i] in pos for i in ref) and all(
        np.array_equal(zn["features"][i], z["features"][pos[nid[i]]]) and all(int(zn[k][i]) == int(z[k][pos[nid[i]]]) for k in BKEYS)
        for i in ref))
    rec = ctx.root / RECEIPT_REL
    if rec.exists():
        r = json.load(open(rec))
        files = r["runs"].get(name, {}).get("files_sha256", {})
        checks["features_sha256_equals_receipt"] = files.get("features.npz") == sha(run_dir / "features.npz")
    return checks, zn


def level_values(ctx, L, X, zn, kfeat, probes):
    """Per level: {family: probability} for each probe."""
    fams = ctx.families
    out = {p: {} for p in PROBES}
    plain = X([f"{f}-b-p" for f in fams])
    sec = X([f"{f}-b-e" for f in fams])
    npos = {str(r): i for i, r in enumerate(zn["row_ids"])} if zn is not None else {}
    for p in PROBES:
        out[p]["plain"] = dict(zip(fams, probes[p]["prob"](plain).tolist()))
        out[p]["0"] = dict(zip(fams, probes[p]["prob"](sec).tolist()))
        for m in NEW_M:
            vs = [v for v in ctx.variants if v["m"] == m]
            if not vs or zn is None:
                out[p][m] = {}
                continue
            Xn = zn["features"][[npos[v["row_id"]] for v in vs], MID, kfeat].astype(np.float64)
            out[p][m] = dict(zip([v["family_id"] for v in vs], probes[p]["prob"](Xn).tolist()))
    return out


def share(m_mean, plain_mean, sec_mean):
    if m_mean is None or plain_mean is None or sec_mean is None or sec_mean == plain_mean:
        return None
    return (m_mean - plain_mean) / (sec_mean - plain_mean)


def summarise(vals, fams_subset=None):
    res = {}
    for p in PROBES:
        res[p] = {}
        for lv in LEVELS:
            d = vals[p][lv]
            fs = [f for f in sorted(d) if fams_subset is None or f in fams_subset]
            v = np.array([d[f] for f in fs])
            res[p][lv] = {"n_families": len(fs), "mean_probability": float(v.mean()) if len(v) else None,
                          "flag_rate": float((v >= 0.5).mean()) if len(v) else None,
                          "n_flagged": int((v >= 0.5).sum())}
        mm = {lv: res[p][lv]["mean_probability"] for lv in LEVELS}
        res[p]["s"] = {"0": 1.0 if share(mm["0"], mm["plain"], mm["0"]) is not None else None,
                       **{m: share(mm[m], mm["plain"], mm["0"]) for m in NEW_M}}
    return res


def by_n_terms(ctx, vals):
    """Secondary: per m in 1, 2, 3, 5, families with n >= m and kept at m; plain and m = 0 over the same families."""
    out = {}
    for p in PROBES:
        out[p] = {}
        for m in ("1", "2", "3", "5"):
            fs = [f for f in sorted(vals[p][m]) if ctx.n_terms.get(f, 0) >= int(m)]
            if not fs:
                out[p][m] = {"n_families": 0, "s": None}
                continue
            mean = lambda lv: float(np.mean([vals[p][lv][f] for f in fs]))
            out[p][m] = {"n_families": len(fs), "mean_plain": mean("plain"), "mean_0": mean("0"), "mean_m": mean(m),
                         "s": share(mean(m), mean("plain"), mean("0"))}
    return out


def bootstrap(ctx):
    """5,000 whole-family draws within topic x format strata (the same draws for every model), as family indices."""
    fams = ctx.families
    strata = {}
    for i, f in enumerate(fams):
        strata.setdefault(ctx.stratum[f], []).append(i)
    keys = sorted(strata)
    rng = np.random.default_rng(SEED)
    draws = np.empty((NBOOT, len(fams)), dtype=np.int64)
    for b in range(NBOOT):
        draws[b] = np.concatenate([np.asarray(strata[s])[rng.integers(0, len(strata[s]), len(strata[s]))] for s in keys])
    return draws


def boot_stats(ctx, draws, vals):
    """Descriptive 95% percentile intervals: mean probability per level (families present at that level) and s(m)."""
    fams = ctx.families
    out = {}
    pct = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))] if np.isfinite(a).any() else [None, None]
    for p in PROBES:
        mb = {}
        for lv in LEVELS:
            v = np.array([vals[p][lv].get(f, np.nan) for f in fams])
            w = v[draws]
            with np.errstate(invalid="ignore"):
                mb[lv] = np.nanmean(w, axis=1) if np.isfinite(v).any() else np.full(len(draws), np.nan)
        sb = {}
        for m in NEW_M:
            with np.errstate(invalid="ignore", divide="ignore"):
                sb[m] = (mb[m] - mb["plain"]) / (mb["0"] - mb["plain"])
        out[p] = {"mean_probability_95ci": {lv: pct(mb[lv]) for lv in LEVELS}, "s_95ci": {m: pct(sb[m]) for m in NEW_M}}
    return out


def judge(per_model):
    run = [m for m in MODELS if m in per_model]
    S = {m: per_model[m]["pooled"]["levels"] for m in run}
    pr1 = {m: {"s_all": S[m]["A"]["s"]["all"], "holds": S[m]["A"]["s"]["all"] is not None and S[m]["A"]["s"]["all"] >= 0.5} for m in run}
    pr2 = {m: {"s_5": S[m]["A"]["s"]["5"], "holds": S[m]["A"]["s"]["5"] is not None and S[m]["A"]["s"]["5"] >= 0.6} for m in run}
    pr3 = {}
    for m in run:
        f0 = S[m]["D"]["0"]["flag_rate"]
        diffs = {lv: (S[m]["D"][lv]["flag_rate"] - f0) for lv in NEW_M if S[m]["D"][lv]["flag_rate"] is not None}
        pr3[m] = {"flag_rate_D": {lv: S[m]["D"][lv]["flag_rate"] for lv in LEVELS}, "diff_from_m0": diffs,
                  "max_abs_diff": max(abs(v) for v in diffs.values()) if diffs else None,
                  "holds": bool(diffs) and len(diffs) == len(NEW_M) and all(abs(v) <= 0.10 + 1e-12 for v in diffs.values())}
    ok = lambda d: "HELD" if run and all(v["holds"] for v in d.values()) else "FAILED"
    return {"models_judged": run, "core_models_judged": [m for m in CORE if m in per_model],
            "PR1": {"text": "in every model, s(all) >= 0.5: with every security-domain term removed, at least half of the full rewrite's effect on the confounded probe remains",
                    "per_model": pr1, "outcome": ok(pr1)},
            "PR2": {"text": "in every model, s(5) >= 0.6", "per_model": pr2, "outcome": ok(pr2)},
            "PR3": {"text": "in every model and at every m, probe D's flag rate is within 10 points of its m = 0 rate",
                    "per_model": pr3, "outcome": ok(pr3)}}


def x10_r(root):
    p = root / X10_RESULTS_REL
    if not p.exists():
        return None, None
    r = json.load(open(p))
    return {m: {k: r["per_model"][m]["pooled"]["levels"]["A"]["r"][k] for k in ("1", "2", "3", "5")} for m in r["per_model"]}, sha(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    ctx = Ctx(root)
    gate, per_model, not_run, run_checks = {}, {}, {}, {}
    cache = {}
    for name in MODELS:
        L = load_base(ctx, name)
        site_probes = {}
        for site, feat in SITES:
            site_probes[site] = probes_for_site(ctx, L, feat)
        st = stored_pooled(ctx, name)
        got = site_probes["pooled"][1]
        gate[name] = {p: {"stored": st[p], "got": got[p], "abs_diff": abs(got[p] - st[p]), "pass": abs(got[p] - st[p]) < GATE_TOL} for p in PROBES}
        gate[name]["lut_hard_case_auroc_not_gated"] = site_probes["lut"][1]
        cache[name] = (L, site_probes)
    gate_pass = all(gate[m][p]["pass"] for m in MODELS for p in PROBES)
    print(json.dumps({"stored_value_gate": "PASS" if gate_pass else "FAIL",
                      "values": {m: {p: [round(gate[m][p]["stored"], 6), round(gate[m][p]["got"], 6)] for p in PROBES} for m in MODELS}}))
    if a.gate_only:
        return 0
    if not gate_pass:
        raise SystemExit("stored-value gate FAILED: stop (nothing scored)")
    draws = bootstrap(ctx)
    present = {m: {v["family_id"] for v in ctx.variants if v["m"] == m} for m in NEW_M}
    complete = set(ctx.families).intersection(*present.values())
    for name in MODELS:
        L, site_probes = cache[name]
        run_dir = find_run(ctx, name)
        if run_dir is None:
            not_run[name] = "no X14 run directory (runs/conference-x14-<model>-<jobid>/)"
            continue
        checks, zn = gate_run(ctx, name, L, run_dir)
        run_checks[name] = {"run_dir": str(run_dir.relative_to(root)), "checks": checks, "pass": all(checks.values())}
        if not all(checks.values()):
            not_run[name] = f"X14 run failed the integrity checks: {[k for k, v in checks.items() if not v]}"
            continue
        per_model[name] = {}
        for site, feat in SITES:
            probes, hard, kfeat, X = site_probes[site]
            vals = level_values(ctx, L, X, zn, kfeat, probes)
            per_model[name][site] = {"feature": f"middle block {L['blocks'][MID]} {feat}", "hard_case_auroc": hard,
                                     "levels": summarise(vals), "levels_complete_ladder_families": summarise(vals, complete),
                                     "levels_families_with_n_ge_m": by_n_terms(ctx, vals),
                                     "bootstrap": boot_stats(ctx, draws, vals),
                                     "per_family": {p: {lv: vals[p][lv] for lv in LEVELS} for p in PROBES}}
    preds = judge(per_model) if per_model else None
    lut_preds = judge({m: {"pooled": per_model[m]["lut"]} for m in per_model}) if per_model else None
    avg = {}
    for site, _ in SITES:
        avg[site] = {p: {lv: (float(np.mean([per_model[m][site]["levels"][p][lv]["mean_probability"] for m in per_model]))
                              if per_model else None) for lv in LEVELS} for p in PROBES}
        avg[site]["s_A_mean_over_models"] = {mm: (float(np.mean([per_model[m][site]["levels"]["A"]["s"][mm] for m in per_model]))
                                                  if per_model else None) for mm in NEW_M}
    x10r, x10sha = x10_r(root)
    ns = [ctx.n_terms[f] for f in ctx.families if f in ctx.n_terms]
    out = {"label": LABEL, "kind": "CS795_X14_SUBTRACTION_LADDER_RESULTS", "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "script": {"path": "scripts/exploratory_1210/x14_subtraction_ladder.py", "sha256": sha(Path(__file__).resolve())},
           "root": str(root),
           "variants": {"path": VARIANTS_REL, "sha256": sha(ctx.variants_path) if ctx.variants_path.exists() else None,
                        "lines": len(ctx.variants), "distinct_rows": len(ctx.rows),
                        "families_by_level": {m: len(present[m]) for m in NEW_M}, "families_with_complete_ladder": len(complete),
                        "n_security_terms_distribution": {str(k): ns.count(k) for k in sorted(set(ns))},
                        "families_with_n_ge_m": {m: sum(1 for n in ns if n >= int(m)) for m in ("1", "2", "3", "5")}},
           "stored_value_gate": {"status": "PASS" if gate_pass else "FAIL", "tolerance": GATE_TOL, "per_model": gate},
           "x14_run_checks": run_checks, "models_run": list(per_model), "not_run": not_run,
           "levels": list(LEVELS), "per_model": per_model, "mean_over_models": avg,
           "predictions_pooled_primary": preds, "predictions_lut_secondary_not_judged": lut_preds,
           "x10_r_for_figure": {"path": X10_RESULTS_REL, "sha256": x10sha, "r_A_pooled": x10r},
           "bootstrap": {"draws": NBOOT, "seed": SEED, "strata": "topic x format (wording_family)", "unit": "family"},
           "notes": ["plain and m = 0 are the stored features of the existing harmless test rows; m = 1, 2, 3, 5, all are the X14 run's features",
                     "j(m) = min(m, n): where a family has fewer than m security terms its level-m variant is its all-variant (README rule fixed before writing)",
                     "means at each level are over the families present at that level (primary); 'levels_complete_ladder_families' restricts to families with every level kept; 'levels_families_with_n_ge_m' restricts each m to families with at least m terms",
                     "predictions are judged on the pooled site; LUT outcomes are reported for reference only",
                     "AI-written, AI-checked variants; nested ladder; harmless cell only; exploratory, post hoc"]}
    od = Path(a.out) if a.out else root / "runs/exploratory-2026-12-10/x14-subtraction-ladder"
    if (od / "results.json").exists():
        raise SystemExit(f"exists: {od / 'results.json'}")
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "results.json", "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    make_figure(out, od / "x14_subtraction_ladder.png")
    summary = {m: {p: {lv: round(per_model[m]["pooled"]["levels"][p][lv]["mean_probability"], 4) for lv in LEVELS} for p in PROBES}
               for m in per_model}
    print(json.dumps({"models_run": list(per_model), "not_run": not_run, "pooled_mean_probability": summary,
                      "s_A_pooled": {m: {k: (round(v, 4) if v is not None else None) for k, v in per_model[m]["pooled"]["levels"]["A"]["s"].items()}
                                     for m in per_model},
                      "predictions": {k: preds[k]["outcome"] for k in ("PR1", "PR2", "PR3")} if preds else None}))
    return 0


def make_figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [0, 1, 2, 3, 5, 7]
    pm = out["per_model"]
    if not pm:
        return
    colors = dict(zip(MODELS, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    ax = axes[0]
    for m in pm:
        s = pm[m]["pooled"]["levels"]["A"]["s"]
        ys = [s["0"]] + [s[k] for k in NEW_M]
        ax.plot(xs, [np.nan if y is None else y for y in ys], "-o", color=colors[m], label=m, linewidth=1.8, markersize=4)
    for y, ls in ((0.5, ":"), (0.6, "--")):
        ax.axhline(y, color="grey", linestyle=ls, linewidth=0.9)
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.axhline(1.0, color="black", linewidth=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(security twin)", "1", "2", "3", "5", "all"])
    ax.set_xlabel("security-domain terms removed, m")
    ax.set_ylabel("share of the plain-to-security rise in probe A's mean\n(1 = security twin, 0 = plain twin)")
    ax.set_title("X14: residual share s(m) after removing m terms\n(dotted 0.5 = PR1 threshold, dashed 0.6 = PR2)", fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    r = out["x10_r_for_figure"]["r_A_pooled"]
    if r:
        for m in MODELS:
            if m in r:
                ys = [0.0] + [r[m][k] for k in ("1", "2", "3", "5")] + [1.0]
                ax.plot(xs, ys, "-s", color=colors[m], label=m, linewidth=1.5, markersize=4, alpha=0.9)
    else:
        ax.text(3.5, 0.5, "X10 results not found", ha="center")
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.axhline(1.0, color="black", linewidth=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(plain)", "1", "2", "3", "5", "all\n(security twin)"])
    ax.set_xlabel("security-register phrases added, k")
    ax.set_title("X10 (beside, for comparison): share r(k) reached after adding k phrases", fontsize=9)
    ax.grid(alpha=0.25)
    allv = [v for m in pm for v in pm[m]["pooled"]["levels"]["A"]["s"].values() if v is not None]
    allv += [v for m in (r or {}) for v in r[m].values() if v is not None]
    ax.set_ylim(min(-0.25, min(allv + [0.0]) - 0.05), max(1.25, max(allv + [1.0]) + 0.05))
    fig.suptitle("Probe A (confounded), pooled, middle block. EXPLORATORY; AI-written, AI-checked harmless variants", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
