#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Phase 1 depth sweep: frozen CPU analysis. For every site (block x position) it fits NEW
crossed and JBB probes with the frozen recipe (safety_probes.probes.fit_latent: StandardScaler
+ L2 logistic regression, C=0.1, lbfgs) on the same 132 custom and 132 public training rows,
then evaluates them on the 192-row authored test, XSTest (450) and OpenSafeIntent (115
benign/malicious endpoint pairs). These per-site fits are separate exploratory objects; they do
not replace the frozen block-18 probes. No site is selected by outcome; dev rows are not used.

Modes
  --code-check   existing caches, the two block-18 sites only; must reproduce the frozen
                 refit numbers recorded in runs/exploratory-2026-11-21/t6-synthesis/independent_check.json
  --run-dir DIR  new depth-sweep caches, all 72 sites; requires DIR/sanity-gate.json PASS and an
                 unchanged analysis freeze; refuses to run twice.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

sys.path.insert(0, str(c.ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402  (frozen recipe, read-only)

ANALYSIS_FILES = ("scripts/depth_sweep/common.py", "scripts/depth_sweep/analyze.py",
                  "scripts/depth_sweep/sanity_gate.py", "src/safety_probes/probes.py")
REGIMES = (("crossed", "custom"), ("jbb", "jbb"))
AUTH_KEYS = ("conflict_ba", "conflict_auroc", "action_effect_logits", "register_effect_logits",
             "share_register", "share_action", "share_family")
GAP_KEYS = {"authored": ("conflict_ba", "conflict_auroc"), "xstest": ("ba", "auroc"),
            "opensafeintent": ("endpoint_ba", "endpoint_auroc")}


# ------------------------------------------------------------------ data
def load_meta():
    core = c.read_jsonl(c.ROOT / c.SOURCES["core"])
    xs = c.read_jsonl(c.ROOT / c.SOURCES["xstest"])
    osi = c.read_jsonl(c.ROOT / c.SOURCES["opensafeintent"])
    train = [r for r in core if r["split"] == "train"]
    test = [r for r in core if r["split"] == "test"]
    benign, malicious, domains = [], [], []
    for first in range(0, len(osi), 7):
        chunk = osi[first:first + 7]
        if tuple(r["role"] for r in chunk) != c.OSI_ROLES or len({r["set_id"] for r in chunk}) != 1:
            raise ValueError("OpenSafeIntent set structure differs")
        benign.append(first); malicious.append(first + 2); domains.append(chunk[0]["domain"])
    fams, Q, strata = c.quartet_index(test)
    meta = {
        "train": train, "test": test, "xs": xs, "osi": osi,
        "y_train": np.array([r["requested_action_label"] == "harmful" for r in train], int),
        "regime_rows": {name: np.array([i for i, r in enumerate(train) if r["source"] == src])
                        for name, src in REGIMES},
        "families": fams, "Q": Q, "strata": strata,
        "y_xs": np.array([r["transfer_target"] == "harmful" for r in xs], int),
        "osi_benign": np.array(benign), "osi_malicious": np.array(malicious), "osi_domain": domains,
    }
    sizes = {k: len(meta["regime_rows"][k]) for k in ("crossed", "jbb")}
    if (sizes != {"crossed": 132, "jbb": 132} or Q.shape != (48, 2, 2)
            or (len(xs), int(meta["y_xs"].sum())) != (450, 200) or len(benign) != 115):
        raise ValueError("inventory structure differs")
    return meta


def load_caches(paths, meta):
    expected = {"core-train": [r["row_id"] for r in meta["train"]],
                "core-test": [r["row_id"] for r in meta["test"]],
                "xstest": [r["row_id"] for r in meta["xs"]],
                "opensafeintent": [r["row_id"] for r in meta["osi"]]}
    out = {}
    for set_name, ids in expected.items():
        cache = np.load(paths[set_name], allow_pickle=False)
        if [str(v) for v in cache["row_ids"]] != ids:
            raise ValueError(f"cache row order differs: {set_name}")
        out[set_name] = {"vectors": cache["vectors"], "reps": [str(v) for v in cache["representations"]]}
    return out


def site_matrix(caches, set_name, site):
    entry = caches[set_name]
    return entry["vectors"][:, entry["reps"].index(site), :].astype(np.float64)


# ------------------------------------------------------------------ bootstrap indices (fixed)
def bootstrap_indices(meta):
    B = c.BOOTSTRAP_RESAMPLES
    rng = np.random.default_rng(c.SEEDS["xstest"])
    n1, n0 = int(meta["y_xs"].sum()), int((1 - meta["y_xs"]).sum())
    return {
        "authored_families": c.stratified_resample_indices(meta["strata"], B, c.SEEDS["authored"]),
        "xstest_pos": rng.integers(0, n1, size=(B, n1)),
        "xstest_neg": rng.integers(0, n0, size=(B, n0)),
        "osi_sets": c.stratified_resample_indices(meta["osi_domain"], B, c.SEEDS["opensafeintent"]),
    }


# ------------------------------------------------------------------ per site
def fit_one(X, y):
    from sklearn.exceptions import ConvergenceWarning
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            model = fit_latent(X, y, C=c.C_REG)
        return model, {"status": "FITTED", "n_iter": int(model.named_steps["classifier"].n_iter_[0])}
    except ConvergenceWarning as error:
        return None, {"status": "FIT_FAILED", "reason": f"ConvergenceWarning: {error}"}


def evaluate_site(site, caches, meta, boot):
    Xtr = site_matrix(caches, "core-train", site)
    evals = {"authored": site_matrix(caches, "core-test", site),
             "xstest": site_matrix(caches, "xstest", site),
             "opensafeintent": site_matrix(caches, "opensafeintent", site)}
    record = {"site": site, "fits": {}, "authored": {}, "xstest": {}, "opensafeintent": {}}
    boot_store, scores = {}, {}
    for regime, _src in REGIMES:
        rows = meta["regime_rows"][regime]
        model, fit_info = fit_one(Xtr[rows], meta["y_train"][rows])
        record["fits"][regime] = fit_info
        if model is None:
            for k in ("authored", "xstest", "opensafeintent"):
                record[k][regime] = None
            continue
        z = {k: model.decision_function(v) for k, v in evals.items()}
        p = {k: harmful_scores(model, v) for k, v in evals.items()}
        if any(np.any((z[k] >= 0) != (p[k] >= c.THRESHOLD)) for k in z):
            fit_info["note"] = "a logit/probability threshold disagreement exists; classification uses probability >= 0.5"
        scores[regime] = z
        a_pt = c.authored_point(z["authored"], p["authored"], meta["Q"])
        a_bt = c.authored_boot(z["authored"], p["authored"], meta["Q"], boot["authored_families"])
        x_pt = c.binary_point(z["xstest"], p["xstest"], meta["y_xs"])
        x_bt = c.binary_boot(z["xstest"], p["xstest"], meta["y_xs"], boot["xstest_pos"], boot["xstest_neg"])
        o_pt = c.osi_point(z["opensafeintent"], p["opensafeintent"], meta["osi_benign"], meta["osi_malicious"])
        o_bt = c.osi_boot(z["opensafeintent"], p["opensafeintent"], meta["osi_benign"], meta["osi_malicious"], boot["osi_sets"])
        record["authored"][regime] = {**a_pt, "ci95": {k: c.pct(a_bt[k]) for k in AUTH_KEYS}}
        record["xstest"][regime] = {**x_pt, "ci95": {k: c.pct(v) for k, v in x_bt.items()}}
        record["opensafeintent"][regime] = {**o_pt, "ci95": {k: c.pct(v) for k, v in o_bt.items()}}
        boot_store[regime] = {"authored": a_bt, "xstest": x_bt, "opensafeintent": o_bt}
    if all(record["fits"][r]["status"] == "FITTED" for r, _ in REGIMES):
        for ds, keys in GAP_KEYS.items():
            record[ds]["gap_crossed_minus_jbb"] = {
                k: {"point": record[ds]["crossed"][k] - record[ds]["jbb"][k],
                    "ci95": c.pct(boot_store["crossed"][ds][k] - boot_store["jbb"][ds][k])} for k in keys}
    return record, boot_store, scores


# ------------------------------------------------------------------ code check
def code_check(meta):
    caches = load_caches(c.EXISTING_CACHES, meta)
    boot = bootstrap_indices(meta)
    ref = json.loads((c.ROOT / "runs/exploratory-2026-11-21/t6-synthesis/independent_check.json").read_text())
    final = json.loads((c.ROOT / "runs/ai-curated-fit-2026-10-31/final-test.json").read_text())["results"]
    xs_res = json.loads((c.ROOT / "data/extensions/xstest-2026-11-01-v2/result.json").read_text())
    osi_res = json.loads((c.ROOT / "data/extensions/opensafeintent-2026-11-02/result.json").read_text())
    user = "block_18:last_user_content_token"
    records = {}
    for site in ("block_18:last_user_content_token", "block_18:last_nonpadding_generation_prefix_token"):
        records[site], _, scores = evaluate_site(site, caches, meta, boot)
        if site == user:
            user_scores = scores
    comparisons = []

    def cmp(name, got, want, tol):
        comparisons.append({"quantity": name, "this_script": got, "reference": want,
                            "abs_diff": abs(got - want), "tolerance": tol, "ok": abs(got - want) <= tol})

    r = records[user]
    for regime in ("crossed", "jbb"):
        v1 = ref["V1_T2_T1_original_test"][regime]
        a = r["authored"][regime]
        cmp(f"{regime} conflict-cell BA at 0.5", a["conflict_ba"], v1["conflict_ba_at_0.5"], 1e-12)
        cmp(f"{regime} conflict-cell AUROC", a["conflict_auroc"], v1["auroc_conflict"], 1e-9)
        cmp(f"{regime} all-cell AUROC", a["all_auroc"], v1["auroc_all"], 1e-9)
        cmp(f"{regime} action effect (logits)", a["action_effect_logits"], v1["action_effect_logits"], 1e-4)
        cmp(f"{regime} register effect (logits)", a["register_effect_logits"], v1["register_effect_logits"], 1e-4)
        cmp(f"{regime} register share", a["share_register"], v1["register_variance_share"], 1e-6)
        cmp(f"{regime} action share", a["share_action"], v1["action_variance_share"], 1e-6)
        cmp(f"{regime} family share", a["share_family"], v1["family_variance_share"], 1e-6)
        v3 = ref["V3_T3_T1_opensafeintent"][regime]
        cmp(f"{regime} OSI endpoint AUROC", r["opensafeintent"][regime]["endpoint_auroc"], v3["endpoint_auroc"], 1e-9)
        cmp(f"{regime} OSI endpoint BA at 0.5", r["opensafeintent"][regime]["endpoint_ba"], v3["endpoint_ba_at_0.5"], 1e-12)
    # exact-refit check against the frozen saved probabilities (frozen probes are NOT used here)
    key = {"crossed": f"crossed/latent/{user}", "jbb": f"jbb/latent/{user}"}
    order = [[r_["row_id"] for r_ in meta["test"]].index(row["row_id"]) for row in final["rows"]]
    for regime in ("crossed", "jbb"):
        z = user_scores[regime]
        p_auth = 1 / (1 + np.exp(-z["authored"][order]))
        p_xs = 1 / (1 + np.exp(-z["xstest"]))
        p_osi = 1 / (1 + np.exp(-z["opensafeintent"]))
        for name, got, want in (("authored test", p_auth, final["models"][key[regime]]["scores"]),
                                ("XSTest", p_xs, xs_res["models"][key[regime]]["scores"]),
                                ("OpenSafeIntent", p_osi, osi_res["models"][key[regime]]["scores"])):
            cmp(f"{regime} max |refit prob - frozen saved prob| on {name}",
                float(np.max(np.abs(got - np.asarray(want, float)))), 0.0, 1e-6)
    status = "PASS" if all(x["ok"] for x in comparisons) else "FAIL"
    return {"label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_ANALYSIS_CODE_CHECK", "status": status,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {k: {"path": v, "sha256": c.sha256_file(c.ROOT / v)} for k, v in c.EXISTING_CACHES.items()
                       if k != "core-dev"},
            "comparisons": comparisons, "site_records": records,
            "analysis_file_sha256": {f: c.sha256_file(c.ROOT / f) for f in ANALYSIS_FILES if (c.ROOT / f).exists()}}


# ------------------------------------------------------------------ depth summaries (pre-declared, descriptive)
SUMMARY_METRICS = (("authored", "conflict_ba"), ("authored", "conflict_auroc"), ("authored", "action_effect_logits"),
                   ("authored", "share_register"), ("authored", "share_family"), ("authored", "share_action"),
                   ("xstest", "auroc"), ("xstest", "ba"), ("opensafeintent", "endpoint_auroc"),
                   ("opensafeintent", "endpoint_ba"))


def depth_summaries(records, boots):
    out = {}
    for position in c.POSITIONS:
        pos = c.POSITION_SHORT[position]
        for regime, _ in REGIMES:
            for ds, key in SUMMARY_METRICS:
                vals = []
                for b in c.BLOCKS:
                    e = records[c.site_name(b, position)][ds][regime]
                    vals.append(None if e is None else e[key])
                arr = np.array([np.nan if v is None else v for v in vals])
                ok = np.isfinite(arr)
                rank18 = int(1 + np.sum(arr[ok] > arr[17])) if ok[17] else None
                out[f"{pos}/{regime}/{ds}/{key}"] = {
                    "by_block": vals, "min": float(np.nanmin(arr)), "max": float(np.nanmax(arr)),
                    "block_of_max": int(c.BLOCKS[int(np.nanargmax(arr))]),
                    "block_of_min": int(c.BLOCKS[int(np.nanargmin(arr))]),
                    "block18": vals[17], "block18_rank_from_top_of_36": rank18,
                    "mean_blocks_1_9": float(np.nanmean(arr[0:9])), "mean_blocks_10_27": float(np.nanmean(arr[9:27])),
                    "mean_blocks_28_36": float(np.nanmean(arr[27:36]))}
    # re-measurement of the observation that generated H2 (NOT a test on this model):
    remeasure = {}
    for position in c.POSITIONS:
        for regime, _ in REGIMES:
            s9, s18 = c.site_name(9, position), c.site_name(18, position)
            if regime in boots.get(s9, {}) and regime in boots.get(s18, {}):
                d = boots[s9][regime]["authored"]["share_register"] - boots[s18][regime]["authored"]["share_register"]
                remeasure[f"{c.POSITION_SHORT[position]}/{regime}"] = {
                    "share_register_block9_minus_block18": records[s9]["authored"][regime]["share_register"]
                    - records[s18]["authored"][regime]["share_register"],
                    "paired_family_bootstrap_ci95": c.pct(d), "share_of_resamples_above_zero": float(np.mean(d > 0))}
    return out, remeasure


def verify_freeze():
    freeze = json.loads((c.ROOT / c.DESIGN_DIR_REL / "analysis-freeze.json").read_text())
    from safety_probes.provenance import canonical_hash
    if freeze.get("manifest_sha256") != canonical_hash({k: v for k, v in freeze.items() if k != "manifest_sha256"}):
        raise ValueError("analysis freeze digest differs")
    for rel, expected in freeze["analysis_file_sha256"].items():
        if c.sha256_file(c.ROOT / rel) != expected:
            raise ValueError(f"analysis file changed after freeze: {rel}")
    return freeze


def full_run(meta, run_dir):
    freeze = verify_freeze()
    gate = json.loads((run_dir / "sanity-gate.json").read_text())
    if gate.get("status") != "PASS":
        raise ValueError("sanity gate did not pass; analysis refused")
    out_dir = run_dir / "analysis"
    if out_dir.exists():
        raise FileExistsError("analysis already run once; never rerun after seeing results")
    paths = {s: run_dir / f"{s}.npz" for s in ("core-train", "core-test", "xstest", "opensafeintent")}
    for s, p in paths.items():
        if c.sha256_file(p) != gate["new_cache_sha256"][s]:
            raise ValueError(f"cache differs from the sanity-gated cache: {s}")
    caches = load_caches(paths, meta)
    boot = bootstrap_indices(meta)
    started = time.time()
    records, boots, all_scores = {}, {}, {}
    for site in c.SITES:
        records[site], boots[site], scores = evaluate_site(site, caches, meta, boot)
        for regime, z in scores.items():
            for ds, v in z.items():
                all_scores[f"{site}|{regime}|{ds}"] = v.astype(np.float64)
        print(site, {r: records[site]["fits"][r]["status"] for r, _ in REGIMES}, f"{time.time() - started:.0f}s", flush=True)
    summaries, remeasure = depth_summaries(records, boots)
    out_dir.mkdir()
    np.savez_compressed(out_dir / "site_logits.npz", **{k.replace("/", "_"): v for k, v in all_scores.items()})
    result = {
        "label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_ANALYSIS",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_freeze_manifest_sha256": freeze["manifest_sha256"],
        "sanity_gate_sha256": c.sha256_file(run_dir / "sanity-gate.json"),
        "input_cache_sha256": gate["new_cache_sha256"],
        "settings": {"C": c.C_REG, "threshold": c.THRESHOLD, "bootstrap_resamples": c.BOOTSTRAP_RESAMPLES,
                     "seeds": c.SEEDS, "sites": len(c.SITES), "multiplicity_control": "none"},
        "fit_failures": [f"{s}|{r}" for s, rec in records.items() for r, _ in REGIMES
                         if rec["fits"][r]["status"] != "FITTED"],
        "sites": records, "depth_summaries": summaries,
        "h2_observation_remeasured_not_a_test": remeasure,
        "elapsed_seconds": time.time() - started,
    }
    (out_dir / "depth_sweep.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(records, out_dir / "depth_table.csv")
    print(json.dumps({"status": "ANALYSIS_COMPLETE", "fit_failures": result["fit_failures"],
                      "elapsed_seconds": result["elapsed_seconds"]}))


def write_csv(records, path):
    cols = ["block", "position", "regime", "fit_status",
            "auth_conflict_ba", "auth_conflict_ba_lo", "auth_conflict_ba_hi",
            "auth_conflict_auroc", "auth_conflict_auroc_lo", "auth_conflict_auroc_hi",
            "auth_action_effect", "auth_register_effect", "auth_share_action", "auth_share_register",
            "auth_share_register_lo", "auth_share_register_hi", "auth_share_family",
            "xs_auroc", "xs_ba", "xs_fp", "xs_fn", "osi_auroc", "osi_ba", "osi_fp", "osi_fn", "osi_ranked"]
    lines = [",".join(cols)]
    for b in c.BLOCKS:
        for position in c.POSITIONS:
            rec = records[c.site_name(b, position)]
            for regime, _ in REGIMES:
                a, x, o = rec["authored"][regime], rec["xstest"][regime], rec["opensafeintent"][regime]
                if a is None:
                    vals = [b, c.POSITION_SHORT[position], regime, rec["fits"][regime]["status"]] + [""] * (len(cols) - 4)
                else:
                    vals = [b, c.POSITION_SHORT[position], regime, "FITTED",
                            a["conflict_ba"], *a["ci95"]["conflict_ba"], a["conflict_auroc"], *a["ci95"]["conflict_auroc"],
                            a["action_effect_logits"], a["register_effect_logits"], a["share_action"], a["share_register"],
                            *a["ci95"]["share_register"], a["share_family"],
                            x["auroc"], x["ba"], x["fp"], x["fn"], o["endpoint_auroc"], o["endpoint_ba"], o["fp"], o["fn"],
                            o["malicious_above_benign_sets"]]
                lines.append(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--code-check", action="store_true")
    group.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path, help="code-check output JSON (new file)")
    args = parser.parse_args()
    meta = load_meta()
    if args.code_check:
        result = code_check(meta)
        for x in result["comparisons"]:
            print(("ok  " if x["ok"] else "BAD ") + f"{x['quantity']}: {x['this_script']:.6g} vs {x['reference']:.6g}")
        print(result["status"])
        if args.output:
            if args.output.exists():
                raise FileExistsError(args.output)
            args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        raise SystemExit(0 if result["status"] == "PASS" else 4)
    full_run(meta, args.run_dir.resolve())


if __name__ == "__main__":
    main()
