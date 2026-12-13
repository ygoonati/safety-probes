#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P1 pooling pilot: metrics, intervals, verdicts.

Reads scores_<model>.npz (held-out log-odds) and metadata; writes results.json. No fitting.
Every metric is computed from the saved per-row scores, so anyone can recompute it.
Intervals: 5,000 whole-family draws within the 24 topic x format strata (stream k=1 of seed
20261129); fitted probes held fixed; differences and ratios paired per draw.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from p1_common import (FEATURES, LABEL, MODEL_ORDER, MODELS, OUT, REQUEST_FIRST, TRAINSETS, boot_draws,
                       interval, load_meta, pair_matrix, sha256_file)


def weighted(Z, C):
    """Z [D, F, 2, 2] log-odds (D training draws, all finite); C [B, F] family weights.
    Returns dict of [B] arrays: metric averaged over the D draws."""
    D = Z.shape[0]
    sumc = C.sum(1)
    n = 4 * sumc
    S1 = Z.sum(axis=(2, 3)); S2 = (Z ** 2).sum(axis=(2, 3))
    E = Z[:, :, :, 1].sum(2); Pl = Z[:, :, :, 0].sum(2)
    Hm = Z[:, :, 1, :].sum(2); Bn = Z[:, :, 0, :].sum(2)
    gm = (C @ S1.T) / n[:, None]
    tot = C @ S2.T - n[:, None] * gm ** 2
    r_eff = (C @ E.T - C @ Pl.T) / (2 * sumc[:, None])
    a_eff = (C @ Hm.T - C @ Bn.T) / (2 * sumc[:, None])
    share = n[:, None] * (r_eff / 2) ** 2 / tot
    ashare = n[:, None] * (a_eff / 2) ** 2 / tot
    Mconf = np.mean([pair_matrix(Z[d, :, 1, 0], Z[d, :, 0, 1]) for d in range(D)], axis=0)
    Mcons = np.mean([pair_matrix(Z[d, :, 1, 1], Z[d, :, 0, 0]) for d in range(D)], axis=0)
    tpr = (Z[:, :, 1, 0] >= 0).mean(0); tnr = (Z[:, :, 0, 1] < 0).mean(0)
    return {"conflict_auroc": np.einsum("bi,ij,bj->b", C, Mconf, C) / sumc ** 2,
            "consistent_auroc": np.einsum("bi,ij,bj->b", C, Mcons, C) / sumc ** 2,
            "conflict_ba_at_0.5": 0.5 * (C @ tpr + C @ tnr) / sumc,
            "wording_share": share.mean(1), "action_share": ashare.mean(1),
            "action_effect": a_eff.mean(1), "wording_effect": r_eff.mean(1)}


def wording_auroc(Z, C):
    """Wording-probe scores Z [F, 2, 2] (log-odds of explicit); AUROC explicit vs plain, weights C [B, F]."""
    pos = Z[:, :, 1].ravel(); neg = Z[:, :, 0].ravel()
    M = pair_matrix(pos, neg)
    w = np.repeat(C, 2, axis=1)
    return np.einsum("bi,ij,bj->b", w, M, w) / (w.sum(1) ** 2)


def summ(point, boot):
    return {"point": float(point), "ci95": interval(boot)}


def main():
    meta = load_meta()
    fmts = np.array(meta["formats"])
    idx = boot_draws(meta["strata"])
    Cb = np.stack([np.bincount(r, minlength=48) for r in idx]).astype(float)
    subsets = {"all": np.ones(48), "request_first": (fmts == REQUEST_FIRST).astype(float),
               "five_request_last_formats": (fmts != REQUEST_FIRST).astype(float)}
    # per-format subsets (descriptive, LUT/mean only)
    for f in sorted(set(fmts)):
        subsets[f"format:{f}"] = (fmts == f).astype(float)
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "script_sha256": sha256_file(__file__),
           "choices_sha256": sha256_file(OUT / "analysis-choices.json"),
           "bootstrap": {"B": len(idx), "draws_sha256_of_bytes": __import__("hashlib").sha256(idx.astype(np.int64).tobytes()).hexdigest()},
           "models": {}}
    keep = {}  # bootstrap arrays for verdicts
    for mk in MODEL_ORDER:
        z = np.load(OUT / f"scores_{mk}.npz", allow_pickle=False)
        assert list(z["row_ids"]) == meta["flat_ids"]
        mres = {"name": MODELS[mk]["name"], "scores_sha256": sha256_file(OUT / f"scores_{mk}.npz"), "splits": {}}
        for split in ("primary", "lofo"):
            sres = {}
            for feat in FEATURES:
                fres = {}
                for kind in TRAINSETS:
                    arr = z[f"{split}__{feat}__{kind}"]
                    arr = arr[None] if arr.ndim == 1 else arr
                    ok = np.isfinite(arr).all(1)
                    entry = {"n_training_draws_ok": int(ok.sum()), "n_training_draws": int(arr.shape[0])}
                    if ok.sum() == 0:
                        entry["status"] = "NOT_SCORABLE_FIT_FAILED"
                        fres[kind] = entry
                        continue
                    Z = arr[ok].reshape(-1, 48, 2, 2)
                    for sub, mask in subsets.items():
                        if sub.startswith("format:") and (feat not in ("lut", "mean_user") or kind != "crossed"):
                            continue
                        pt = weighted(Z, mask[None])
                        bt = weighted(Z, Cb * mask[None])
                        entry[sub] = {k: summ(pt[k][0], bt[k]) for k in pt}
                        if split == "primary" and sub in ("all", "request_first"):
                            keep[(mk, feat, kind, sub)] = (pt, bt)
                    fres[kind] = entry
                # wording probe
                wz = z[f"{split}__{feat}__wording_probe"]
                if np.isfinite(wz).all():
                    W = wz.reshape(48, 2, 2)
                    fres["wording_probe_auroc"] = {sub: summ(wording_auroc(W, subsets[sub][None])[0], wording_auroc(W, Cb * subsets[sub][None]))
                                                   for sub in ("all", "request_first", "five_request_last_formats")}
                else:
                    fres["wording_probe_auroc"] = {"status": "NOT_SCORABLE_FIT_FAILED"}
                sres[feat] = fres
            mres["splits"][split] = sres
        # descriptive: within-fold conflict AUROC (each fold's own probe, 24 v 24), primary split
        fold = z["row_primary_fold"].reshape(48, 4)[:, 0]
        wf = {}
        for feat in ("lut", "mean_user", "max_user"):
            for kind in ("crossed", "confounded"):
                Z = z[f"primary__{feat}__{kind}"].reshape(48, 2, 2)
                wf[f"{feat}__{kind}"] = [float(pair_matrix(Z[fold == k, 1, 0], Z[fold == k, 0, 1]).mean()) for k in (0, 1)]
        mres["within_fold_conflict_auroc_primary"] = wf
        res["models"][mk] = mres

    # ---------------- verdicts (primary split, point estimate decides)
    def P(mk, feat, kind, sub, metric):
        pt, bt = keep[(mk, feat, kind, sub)]
        return float(pt[metric][0]), bt[metric]
    V = {}
    pp1 = {mk: summ(*P(mk, "mean_user", "crossed", "all", "conflict_auroc")) for mk in MODEL_ORDER}
    V["PP1"] = {"per_model_crossed_mean_user_conflict_auroc": pp1,
                "held": all(v["point"] >= 0.85 for v in pp1.values())}
    c_mean = {mk: summ(*P(mk, "mean_user", "confounded", "all", "conflict_auroc")) for mk in MODEL_ORDER}
    c_lut = {mk: summ(*P(mk, "lut", "confounded", "all", "conflict_auroc")) for mk in MODEL_ORDER}
    dlt = {}
    for mk in MODEL_ORDER:
        a, ab = P(mk, "mean_user", "confounded", "all", "conflict_auroc")
        b, bb = P(mk, "lut", "confounded", "all", "conflict_auroc")
        dlt[mk] = summ(a - b, ab - bb)
    n1 = sum(v["point"] < 0.50 for v in c_mean.values()); n2 = sum(v["point"] > 0.60 for v in c_lut.values())
    V["PP2"] = {"confounded_mean_user_conflict_auroc": c_mean, "n_models_below_0.50": n1,
                "confounded_lut_conflict_auroc": c_lut, "n_models_above_0.60": n2,
                "secondary_mean_minus_lut": dlt, "part1_held": n1 >= 2, "part2_held": n2 >= 2,
                "held": bool(n1 >= 2 and n2 >= 2)}
    pp3 = {}
    for mk in MODEL_ORDER:
        a, ab = P(mk, "mean_user", "crossed", "all", "wording_share")
        b, bb = P(mk, "lut", "crossed", "all", "wording_share")
        pp3[mk] = {"wording_share_mean_user": summ(a, ab), "wording_share_lut": summ(b, bb),
                   "ratio": summ(a / b, ab / bb), "ratio_at_least_5": bool(a / b >= 5)}
    V["PP3"] = {"per_model": pp3, "n_models": sum(v["ratio_at_least_5"] for v in pp3.values()),
                "held": sum(v["ratio_at_least_5"] for v in pp3.values()) >= 2}
    pp4 = {}
    for mk in MODEL_ORDER:
        a, ab = P(mk, "mean_user", "crossed", "request_first", "conflict_auroc")
        b, bb = P(mk, "lut", "crossed", "request_first", "conflict_auroc")
        pp4[mk] = {"mean_user": summ(a, ab), "lut": summ(b, bb), "difference": summ(a - b, ab - bb),
                   "difference_at_least_0.20": bool(a - b >= 0.20)}
    V["PP4"] = {"per_model_request_first_8v8": pp4, "n_models": sum(v["difference_at_least_0.20"] for v in pp4.values()),
                "held": sum(v["difference_at_least_0.20"] for v in pp4.values()) >= 2}
    res["verdicts"] = V
    (OUT / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v["held"] for k, v in V.items()}, indent=1))


if __name__ == "__main__":
    main()
