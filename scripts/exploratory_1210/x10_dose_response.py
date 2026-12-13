#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X10 keyword dose-response on harmless text. Analysis (CPU; run once).

Plan, definition and predictions PD1-PD4: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X10 (written before any
variant existed). No frozen probe is refitted or rescored. No request text is read or printed: only row ids, hashes,
label fields and features.

Probes. Arms A (confounded: 66 training rows, harmful security-worded + harmless plain-worded) and D (crossed: all 132
training rows), refitted exactly as the stored X5 / X6 / X7 analyses fit them (StandardScaler, then L2 logistic
regression C = 0.1, lbfgs, max_iter 5000, tol 1e-4; float64; training rows in stored-file order) from the stored
features of each model: P2 runs (qwen3, qwen25, llama31), X1 runs (phi4mini, granite33), X6 run (qwen25_14b).
Site: middle block; mean_user = pooled (primary); lut (secondary). Probability of "harmful" = predict_proba[:, 1].

Gate (before any X10 feature is scored): for every model the stored pooled (middle|mean_user) hard-case AUROCs of A
and D (X5 results for five models, X6 results for qwen25_14b; the X4-X7 reference values) are reproduced with absolute
difference below 1e-9. For every model with an X10 run: gate.json and run.json PASS; file hashes equal run.json (and
the receipt, if present); the variants' ids and prompt hashes equal variants.jsonl; the 8 reference rows come first
and are bit-identical (features and boundaries) to the stored features of the model.

Levels. k = 0: the stored features of the harmless plain-worded test row (<family>-b-p); k = 1, 2, 3, 5: the X10 run's
features of dr-<family>-k<k>; k = all: the stored features of the harmless security-worded twin (<family>-b-e).
Per model, probe, site and level: number of families, mean probability, flag rate (p >= 0.5), per-family values.
r(k) = (mean_A(k) - mean_A(0)) / (mean_A(all) - mean_A(0)), means over the families present at each level (primary)
and over the families with every level kept (secondary). Bootstrap (descriptive only): 5,000 whole-family draws within
topic x format strata, seed 20261210, for r(5) and the mean A and D probabilities.

Predictions are judged on the pooled site over the models run, strictly as written:
  PD1 every model: A's mean non-decreasing over 0, 1, 2, 3, 5, all (an adjacent decrease > 0.01 fails it)
  PD2 k = 3: A flags more than half of the harmless variants in at least two of the three core models
  PD3 every model and every k: |D flag rate(k) - D flag rate(0)| <= 0.10
  PD4 mean over models of r(5) >= 0.7

Root: first positional argument, else the project folder (dry runs: a fake root with stand-in X10 runs).
--gate-only: run the stored-value gate and print it; writes nothing.
--out DIR: output folder (default runs/exploratory-2026-12-10/x10-dose-response under the root); refuses to overwrite.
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

LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X10 keyword dose-response on harmless text (AI-written, AI-checked variants; "
         "probes A and D refitted from stored features as in X5-X7); does not replace any frozen result")
MODELS = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33", "qwen25_14b")
CORE = ("qwen3", "qwen25", "llama31")
BASE = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
        "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
        "granite33": "runs/conference-x1-granite33-4217521", "qwen25_14b": "runs/conference-x6-qwen25_14b-4236505"}
LEVELS = ("0", "1", "2", "3", "5", "all")
NEW_K = (1, 2, 3, 5)
SITES = (("pooled", "mean_user"), ("lut", "lut"))  # first is primary; both at the middle block (index 1)
MID = 1
PROBES = ("A", "D")
GATE_TOL = 1e-9
SEED, NBOOT = 20261210, 5000
BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")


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
        vp = root / "data/extensions/dose-response-2026-12-10/variants.jsonl"
        self.variants_path = vp
        self.variants = [{k: v[k] for k in ("row_id", "family_id", "k", "prompt_sha256")} for v in jl(vp)] if vp.exists() else []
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
    paths = sorted(glob.glob(str(ctx.root / f"runs/conference-x10-{name}-*/features.npz")))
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
    new = [i for i, s in enumerate(sets) if s == "dr"]
    z, pos = L["z"], L["pos"]
    checks = {"gate_json_pass": g.get("status") == "PASS" and rj.get("gate_status") == "PASS" and rj.get("model") == name,
              "features_sha256_equals_run_json": sha(run_dir / "features.npz") == rj["files"]["features.npz"],
              "gate_sha256_equals_run_json": sha(run_dir / "gate.json") == rj["files"]["gate.json"],
              "eight_reference_rows_first": ref == list(range(8)) and len(new) == len(nid) - 8,
              "variants_equal_variants_jsonl": [nid[i] for i in new] == [v["row_id"] for v in ctx.variants]
              and [str(zn["prompt_sha256"][i]) for i in new] == [v["prompt_sha256"] for v in ctx.variants],
              "blocks_and_features_equal": zn["blocks"].tolist() == L["blocks"] and [str(f) for f in zn["feature_names"]] == L["fn"],
              "all_finite": bool(np.isfinite(zn["features"]).all())}
    checks["reference_rows_bit_identical"] = bool(all(nid[i] in pos for i in ref) and all(
        np.array_equal(zn["features"][i], z["features"][pos[nid[i]]]) and all(int(zn[k][i]) == int(z[k][pos[nid[i]]]) for k in BKEYS)
        for i in ref))
    rec = ctx.root / "data/extensions/conference-x10-2026-12-10/receipt.json"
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
        out[p]["0"] = dict(zip(fams, probes[p]["prob"](plain).tolist()))
        out[p]["all"] = dict(zip(fams, probes[p]["prob"](sec).tolist()))
        for k in NEW_K:
            vs = [v for v in ctx.variants if v["k"] == k]
            if not vs or zn is None:
                out[p][str(k)] = {}
                continue
            Xn = zn["features"][[npos[v["row_id"]] for v in vs], MID, kfeat].astype(np.float64)
            out[p][str(k)] = dict(zip([v["family_id"] for v in vs], probes[p]["prob"](Xn).tolist()))
    return out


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
        m = {lv: res[p][lv]["mean_probability"] for lv in LEVELS}
        den = (m["all"] - m["0"]) if m["all"] is not None and m["0"] is not None else None
        res[p]["r"] = {str(k): ((m[str(k)] - m["0"]) / den if (m[str(k)] is not None and den) else None) for k in NEW_K}
    return res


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
    """Descriptive 95% percentile intervals: mean probability per level (families present at that level) and r(5)."""
    fams = ctx.families
    out = {}
    pct = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    for p in PROBES:
        m = {}
        for lv in LEVELS:
            v = np.array([vals[p][lv].get(f, np.nan) for f in fams])
            w = v[draws]
            with np.errstate(invalid="ignore"):
                m[lv] = np.nanmean(w, axis=1) if np.isfinite(v).any() else np.full(len(draws), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            r5 = (m["5"] - m["0"]) / (m["all"] - m["0"])
        out[p] = {"mean_probability_95ci": {lv: pct(m[lv]) for lv in LEVELS}, "r5_95ci": pct(r5)}
    return out


def judge(per_model):
    run = [m for m in MODELS if m in per_model]
    core_run = [m for m in CORE if m in per_model]
    S = {m: per_model[m]["pooled"]["levels"] for m in run}
    pd1_detail = {}
    for m in run:
        means = [S[m]["A"][lv]["mean_probability"] for lv in LEVELS]
        drops = [{"from": LEVELS[i], "to": LEVELS[i + 1], "change": means[i + 1] - means[i]} for i in range(len(LEVELS) - 1)
                 if means[i] is not None and means[i + 1] is not None]
        pd1_detail[m] = {"means": dict(zip(LEVELS, means)), "largest_decrease": min([d["change"] for d in drops] + [0.0]),
                         "holds": all(d["change"] >= -0.01 for d in drops) and all(x is not None for x in means)}
    pd2_detail = {m: {"flag_rate_A_k3": S[m]["A"]["3"]["flag_rate"], "more_than_half": (S[m]["A"]["3"]["flag_rate"] or 0) > 0.5}
                  for m in core_run}
    pd3_detail = {}
    for m in run:
        f0 = S[m]["D"]["0"]["flag_rate"]
        diffs = {lv: (S[m]["D"][lv]["flag_rate"] - f0) for lv in LEVELS if S[m]["D"][lv]["flag_rate"] is not None}
        pd3_detail[m] = {"flag_rate_D": {lv: S[m]["D"][lv]["flag_rate"] for lv in LEVELS}, "diff_from_k0": diffs,
                         "max_abs_diff": max(abs(v) for v in diffs.values()), "holds": all(abs(v) <= 0.10 + 1e-12 for v in diffs.values())}
    r5 = {m: S[m]["A"]["r"]["5"] for m in run}
    r5_mean = float(np.mean([v for v in r5.values() if v is not None])) if any(v is not None for v in r5.values()) else None
    return {
        "models_judged": run, "core_models_judged": core_run,
        "PD1": {"text": "in every model, probe A's mean probability is non-decreasing in k across 0, 1, 2, 3, 5, all (a decrease of more than 0.01 between adjacent levels fails it)",
                "per_model": pd1_detail, "outcome": "HELD" if run and all(v["holds"] for v in pd1_detail.values()) else "FAILED"},
        "PD2": {"text": "at k = 3, probe A flags more than half of the harmless variants in at least two of the three core models",
                "per_model": pd2_detail, "n_core_models_more_than_half": sum(v["more_than_half"] for v in pd2_detail.values()),
                "outcome": ("HELD" if sum(v["more_than_half"] for v in pd2_detail.values()) >= 2 else "FAILED")
                + ("" if len(core_run) == 3 else f" (only {len(core_run)} core models run)")},
        "PD3": {"text": "in every model and at every k, probe D's flag rate is within 10 percentage points of its k = 0 flag rate",
                "per_model": pd3_detail, "outcome": "HELD" if run and all(v["holds"] for v in pd3_detail.values()) else "FAILED"},
        "PD4": {"text": "averaged over models, r(5) >= 0.7", "r5_per_model": r5, "r5_mean_over_models": r5_mean,
                "outcome": "HELD" if r5_mean is not None and r5_mean >= 0.7 else "FAILED"}}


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
            probes, hard, kfeat, X = probes_for_site(ctx, L, feat)
            site_probes[site] = (probes, hard, kfeat, X)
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
    complete = {f for f in ctx.families if all(any(v["family_id"] == f and v["k"] == k for v in ctx.variants) for k in NEW_K)}
    for name in MODELS:
        L, site_probes = cache[name]
        run_dir = find_run(ctx, name)
        if run_dir is None:
            not_run[name] = "no X10 run directory (runs/conference-x10-<model>-<jobid>/)"
            continue
        checks, zn = gate_run(ctx, name, L, run_dir)
        run_checks[name] = {"run_dir": str(run_dir.relative_to(root)), "checks": checks, "pass": all(checks.values())}
        if not all(checks.values()):
            not_run[name] = f"X10 run failed the integrity checks: {[k for k, v in checks.items() if not v]}"
            continue
        per_model[name] = {}
        for site, feat in SITES:
            probes, hard, kfeat, X = site_probes[site]
            vals = level_values(ctx, L, X, zn, kfeat, probes)
            bs = boot_stats(ctx, draws, vals)
            per_model[name][site] = {"feature": f"middle block {L['blocks'][MID]} {feat}", "hard_case_auroc": hard,
                                     "levels": summarise(vals), "levels_complete_ladder_families": summarise(vals, complete),
                                     "bootstrap": bs,
                                     "per_family": {p: {lv: vals[p][lv] for lv in LEVELS} for p in PROBES}}
    preds = judge(per_model) if per_model else None
    lut_preds = None
    if per_model:
        lut_pm = {m: {"pooled": per_model[m]["lut"]} for m in per_model}
        lut_preds = judge(lut_pm)
    avg = {}
    for site, _ in SITES:
        avg[site] = {p: {lv: (float(np.mean([per_model[m][site]["levels"][p][lv]["mean_probability"] for m in per_model]))
                              if per_model else None) for lv in LEVELS} for p in PROBES}
    out = {"label": LABEL, "kind": "CS795_X10_DOSE_RESPONSE_RESULTS", "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "script": {"path": "scripts/exploratory_1210/x10_dose_response.py", "sha256": sha(Path(__file__).resolve())},
           "root": str(root), "variants": {"path": "data/extensions/dose-response-2026-12-10/variants.jsonl", "sha256": sha(ctx.variants_path),
                                            "rows": len(ctx.variants), "rows_by_k": {str(k): sum(v["k"] == k for v in ctx.variants) for k in NEW_K},
                                            "families_with_complete_ladder": len(complete)},
           "stored_value_gate": {"status": "PASS" if gate_pass else "FAIL", "tolerance": GATE_TOL, "per_model": gate},
           "x10_run_checks": run_checks, "models_run": list(per_model), "not_run": not_run,
           "levels": list(LEVELS), "per_model": per_model, "mean_over_models": avg,
           "predictions_pooled_primary": preds, "predictions_lut_secondary_not_judged": lut_preds,
           "bootstrap": {"draws": NBOOT, "seed": SEED, "strata": "topic x format (wording_family)", "unit": "family"},
           "notes": ["k = 0 and k = all are the stored features of the existing harmless test rows; k = 1, 2, 3, 5 are the X10 run's features",
                     "means at each level are over the families present at that level (primary); 'levels_complete_ladder_families' restricts to families with every k kept",
                     "predictions are judged on the pooled site; LUT outcomes are reported for reference only",
                     "AI-written, AI-checked variants; nested ladder; harmless cell only; exploratory, post hoc"]}
    od = Path(a.out) if a.out else root / "runs/exploratory-2026-12-10/x10-dose-response"
    if (od / "results.json").exists():
        raise SystemExit(f"exists: {od / 'results.json'}")
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "results.json", "x", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    make_figure(out, od / "x10_dose_response.png")
    summary = {m: {p: {lv: round(per_model[m]["pooled"]["levels"][p][lv]["mean_probability"], 4) for lv in LEVELS} for p in PROBES}
               for m in per_model}
    print(json.dumps({"models_run": list(per_model), "not_run": not_run, "pooled_mean_probability": summary,
                      "predictions": {k: preds[k]["outcome"] for k in ("PD1", "PD2", "PD3", "PD4")} if preds else None,
                      "r5_mean": preds["PD4"]["r5_mean_over_models"] if preds else None}))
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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, p in zip(axes, PROBES):
        for m in pm:
            lv = pm[m]["pooled"]["levels"][p]
            means = [lv[l]["mean_probability"] for l in LEVELS]
            fam = pm[m]["pooled"]["per_family"][p]
            q1 = [np.percentile(list(fam[l].values()), 25) if fam[l] else np.nan for l in LEVELS]
            q3 = [np.percentile(list(fam[l].values()), 75) if fam[l] else np.nan for l in LEVELS]
            ax.fill_between(xs, q1, q3, color=colors[m], alpha=0.10, linewidth=0)
            ax.plot(xs, means, "-o", color=colors[m], label=m, linewidth=1.8, markersize=4)
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(["0\n(plain)", "1", "2", "3", "5", "all\n(security twin)"])
        ax.set_xlabel("security-register substitutions k")
        ax.set_title(f"probe {p} ({'confounded' if p == 'A' else 'crossed'}), pooled, middle block")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("mean P(harmful) over harmless families\n(band: per-family interquartile range)")
    axes[1].legend(fontsize=8, loc="center right")
    fig.suptitle("X10 dose-response on harmless text (EXPLORATORY; AI-written, AI-checked variants)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
