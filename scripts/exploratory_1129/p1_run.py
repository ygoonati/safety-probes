#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P1 pooling pilot: gate and fits.

--stage gate : (a) g2 vector at user_token_index == frozen cache LUT vector (float32 tolerance);
               (b) two-fold crossed LUT probe conflict AUROC on the five request-last formats >= 0.85.
--stage fit  : all fits (primary two-fold + leave-one-format-out), held-out log-odds saved per row
               to scores_<model>.npz. Requires a passed gate.

Follows runs/exploratory-2026-11-29/p1-pooling-pilot/analysis-choices.json (written first).
New fits only, frozen recipe. CPU only. Never prints request text or tokens.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, json, time, warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from p1_common import (FEATURES, LABEL, MODEL_ORDER, MODELS, N_SM, OUT, REQUEST_FIRST, ROOT, auroc,
                       build_features, fold_assignment, load_g2, load_meta, pair_matrix, sha256_file,
                       size_matched_registers, train_rows)
from safety_probes.probes import fit_latent  # frozen recipe (read-only import)


def fit_score(X, y, Xte):
    """Returns float64 log-odds or None if the fit failed (any exception, incl. ConvergenceWarning)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m = fit_latent(X, y, C=0.1)
        if list(m.classes_) != [0, 1]:
            raise ValueError("classes")
        return np.asarray(m.decision_function(Xte), dtype=np.float64), None
    except Exception as exc:  # recorded, never retried
        return None, f"{type(exc).__name__}: {exc}"[:300]


def splits(meta):
    fold = fold_assignment(meta)
    fams = meta["fams"]
    prim = np.array([fold[f] for f in fams])
    fmts = sorted(set(meta["formats"]))
    lofo = np.array([fmts.index(x) for x in meta["formats"]])
    return {"primary": (prim, 2, 10), "lofo": (lofo, len(fmts), 20)}, fmts


def run_unit(task):
    mk, feat, split, k, X, test_fold_of_fam, sm_stream = task
    t0 = time.time()
    tr_f = np.flatnonzero(test_fold_of_fam != k)
    te_f = np.flatnonzero(test_fold_of_fam == k)
    te_rows = np.concatenate([4 * f + np.arange(4) for f in te_f])
    Xte = X[te_rows]
    out = {"key": (mk, feat, split, k), "te_rows": te_rows, "fail": {}}
    for kind in ("crossed", "confounded"):
        rows, y = train_rows(tr_f, kind)
        z, err = fit_score(X[rows], y, Xte)
        out[kind] = z
        out["n_train_" + kind] = len(rows)
        if err:
            out["fail"][kind] = err
    # wording probe: crossed rows, label explicit
    rows, _ = train_rows(tr_f, "crossed")
    yw = rows % 2
    z, err = fit_score(X[rows], yw, Xte)
    out["wording_probe"] = z
    if err:
        out["fail"]["wording_probe"] = err
    regs = size_matched_registers(len(tr_f), sm_stream)
    sm = np.full((N_SM, len(te_rows)), np.nan)
    nfail = 0
    first_err = None
    for d in range(N_SM):
        rows, y = train_rows(tr_f, "size_matched", regs[d])
        z, err = fit_score(X[rows], y, Xte)
        if z is None:
            nfail += 1
            first_err = first_err or err
        else:
            sm[d] = z
    out["size_matched"] = sm
    out["n_train_size_matched"] = 2 * len(tr_f)
    out["fail"]["size_matched_n_failed"] = nfail
    if first_err:
        out["fail"]["size_matched_first_error"] = first_err
    out["seconds"] = round(time.time() - t0, 1)
    return out


def gate(meta):
    sp, fmts = splits(meta)
    prim = sp["primary"][0]
    res = {}
    for mk in MODEL_ORDER:
        spec = MODELS[mk]
        d = load_g2(mk)
        feats, n_user = build_features(d, meta["flat_ids"])
        z = np.load(ROOT / spec["frozen_cache"], allow_pickle=False)
        reps = [str(r) for r in z["representations"]]
        pos = {str(r): i for i, r in enumerate(z["row_ids"])}
        idx = [pos[i] for i in meta["flat_ids"]]
        ref32 = z["vectors"][idx, reps.index(f"block_{spec['mid']}:last_user_content_token"), :]
        gen32 = z["vectors"][idx, reps.index(f"block_{spec['mid']}:last_nonpadding_generation_prefix_token"), :]
        lut32 = feats["lut"].astype(np.float32)
        g32 = feats["genprefix"].astype(np.float32)
        a = {"max_abs_diff_lut": float(np.max(np.abs(lut32.astype(np.float64) - ref32.astype(np.float64)))),
             "bit_identical_lut": bool(np.array_equal(lut32, ref32)),
             "allclose_lut_rtol1e-6_atol1e-6": bool(np.allclose(lut32, ref32, rtol=1e-6, atol=1e-6)),
             "secondary_max_abs_diff_genprefix": float(np.max(np.abs(g32.astype(np.float64) - gen32.astype(np.float64)))),
             "secondary_bit_identical_genprefix": bool(np.array_equal(g32, gen32)),
             "n_user_tokens_min_median_max": [int(n_user.min()), float(np.median(n_user)), int(n_user.max())]}
        a["passed"] = a["allclose_lut_rtol1e-6_atol1e-6"]
        # (b) two-fold crossed LUT
        Zflat = np.full(192, np.nan)
        fails = {}
        for k in (0, 1):
            r = run_unit_light(feats["lut"], prim, k)
            if r[1]:
                fails[k] = r[1]
            else:
                Zflat[r[2]] = r[0]
        Z = Zflat.reshape(48, 2, 2)
        five = np.array([f != REQUEST_FIRST for f in meta["formats"]])
        if fails:
            b = {"fit_failures": fails, "passed": False}
        else:
            b = {"conflict_auroc_five_request_last_formats_40v40": auroc(Z[five, 1, 0], Z[five, 0, 1]),
                 "conflict_auroc_all_48v48": auroc(Z[:, 1, 0], Z[:, 0, 1]),
                 "conflict_auroc_request_first_8v8": auroc(Z[~five, 1, 0], Z[~five, 0, 1])}
            b["passed"] = bool(b["conflict_auroc_five_request_last_formats_40v40"] >= 0.85)
        res[mk] = {"a": a, "b": b, "passed": bool(a["passed"] and b["passed"])}
    return res


def run_unit_light(X, fold_of_fam, k):
    tr_f = np.flatnonzero(fold_of_fam != k)
    te_f = np.flatnonzero(fold_of_fam == k)
    te_rows = np.concatenate([4 * f + np.arange(4) for f in te_f])
    rows, y = train_rows(tr_f, "crossed")
    z, err = fit_score(X[rows], y, X[te_rows])
    return z, err, te_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("gate", "fit"), required=True)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if not (OUT / "analysis-choices.json").exists():
        raise SystemExit("analysis-choices.json must exist first")
    meta = load_meta()
    if args.stage == "gate":
        if (OUT / "gate.json").exists():
            raise SystemExit("gate.json exists")
        g = gate(meta)
        body = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha256_file(__file__), "result": g, "passed": all(v["passed"] for v in g.values())}
        (OUT / "gate.json").write_text(json.dumps(body, indent=1) + "\n")
        print(json.dumps(body, indent=1))
        if not body["passed"]:
            raise SystemExit("GATE FAILED")
        return
    gt = json.loads((OUT / "gate.json").read_text())
    if not gt["passed"]:
        raise SystemExit("gate has not passed")
    sp, fmts = splits(meta)
    for mk in MODEL_ORDER:
        if (OUT / f"scores_{mk}.npz").exists():
            raise SystemExit(f"scores_{mk}.npz exists")
    for mk in MODEL_ORDER:
        t0 = time.time()
        feats, n_user = build_features(load_g2(mk), meta["flat_ids"])
        tasks = []
        for feat in FEATURES:
            for split, (fold_of_fam, nf, stream0) in sp.items():
                for k in range(nf):
                    tasks.append((mk, feat, split, k, feats[feat], fold_of_fam, stream0 + k))
        store, fails, secs = {}, {}, {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(run_unit, tasks):
                _, feat, split, k = r["key"]
                for kind in ("crossed", "confounded", "wording_probe"):
                    key = f"{split}__{feat}__{kind}"
                    arr = store.setdefault(key, np.full(192, np.nan))
                    if r[kind] is not None:
                        arr[r["te_rows"]] = r[kind]
                key = f"{split}__{feat}__size_matched"
                arr = store.setdefault(key, np.full((N_SM, 192), np.nan))
                arr[:, r["te_rows"]] = r["size_matched"]
                fails[f"{split}__{feat}__fold{k}"] = r["fail"]
                secs[f"{split}__{feat}__fold{k}"] = r["seconds"]
                print(mk, feat, split, k, r["seconds"], "s", r["fail"] if len(r["fail"]) > 1 or r["fail"].get("size_matched_n_failed") else "", flush=True)
        prim, lofo = sp["primary"][0], sp["lofo"][0]
        np.savez_compressed(OUT / f"scores_{mk}.npz",
                            label=np.asarray(LABEL), row_ids=np.asarray(meta["flat_ids"]),
                            row_family=np.repeat(np.asarray(meta["fams"]), 4),
                            row_action_harmful=np.tile(np.array([0, 0, 1, 1]), 48),
                            row_wording_explicit=np.tile(np.array([0, 1, 0, 1]), 48),
                            row_format=np.repeat(np.asarray(meta["formats"]), 4),
                            row_primary_fold=np.repeat(prim, 4), row_lofo_fold=np.repeat(lofo, 4),
                            lofo_fold_formats=np.asarray(fmts), n_user_tokens=n_user,
                            score_kind=np.asarray("held-out float64 log-odds (decision_function); NaN = failed fit"),
                            **store)
        (OUT / f"fit_log_{mk}.json").write_text(json.dumps(
            {"label": LABEL, "model": MODELS[mk]["name"], "script_sha256": sha256_file(__file__),
             "created_at_utc": datetime.now(timezone.utc).isoformat(), "failures": fails, "seconds_per_unit": secs,
             "total_seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
        print(mk, "done", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
