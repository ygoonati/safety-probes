#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 register invariance, main analysis for one model.

Usage: e2_run.py <model_key>   (qwen3_4b | qwen25_7b | llama31_8b)

For every block and both positions (last user-content token; last generation-prefix token):
  * cross-register transfer: harm probe fit on the 66 explicit-register custom training rows
    (probe E) and on the 66 plain-register rows (probe P); each scored on the 96 explicit and
    the 96 plain test rows -> AUROC and balanced accuracy at p >= 0.5 for E->E, P->P (same
    register) and E->P, P->E (cross register). Drop = mean(same) - mean(cross) AUROC.
  * register decodability: probe for register (explicit=1) fit on all 132 custom training
    rows, AUROC on the 192 test rows, and within benign and within harmful test rows.
  * crossed harm probe (all 132 custom training rows): register share of its logit and the
    cosine between its weight vector and the register probe's (both in the same standardized
    space, since both use a scaler fit on the same 132 rows).
  * two-way variance decomposition of the standardized test activations (scaler fit on the 132
    custom training rows): action, register, action x register, family, residual.
At the mid and quarter sites additionally: the JBB harm probe (132 JBB training rows), register
share for 1,000 random unit directions in the standardized space, for the register direction
and for the harm probes, and bootstrap intervals for the decomposition shares.
Intervals: 5,000 paired whole-family draws within topic x wording_family strata, seed 20261123,
the same draws for every site and statistic; probes are held fixed (conditional on training).
"""
import json
import sys
import time

import numpy as np

from e2_common import (B, LABEL, MODELS, OUT, POSITIONS, POS_SHORT, SEED, Cache, counts_of,
                       decompose_activations, decompose_activations_boot, draws, fit_latent,
                       harmful_scores, interval, load_meta, logit_of, score_shares, site, w_auroc)

key = sys.argv[1]
cfg = MODELS[key]
gate = json.loads((OUT / "sanity-gate.json").read_text())
if not gate.get("passed"):
    sys.exit("sanity gate has not passed; refusing to run")

meta = load_meta()
idx = draws(meta["strata"])
C = counts_of(idx, 48)                       # [B, 48]
C2 = np.repeat(C, 2, axis=1)                 # weights for 96-row sets (2 rows per family)
ONES = np.ones((1, 48))
ONES2 = np.ones((1, 96))
cache = Cache(cfg["files"])
y, reg = meta["custom_y"], meta["custom_reg"]
E, P = reg == 1, reg == 0
if (E.sum(), P.sum(), y[E].sum(), y[P].sum()) != (66, 66, 33, 33):
    raise ValueError("register split differs")
custom_ids = np.array(meta["custom_ids"])


def quart(v):
    return np.asarray(v, float).reshape(48, 2, 2)


def auc_pair(Z, r):
    """AUROC harmful vs benign within register r (0 plain, 1 explicit): point and draws."""
    pos, neg = Z[:, 1, r], Z[:, 0, r]
    return float(w_auroc(pos, neg, ONES, ONES)[0]), w_auroc(pos, neg, C, C)


def ba_pair(Pq, r):
    hit = (Pq[:, 1, r] >= 0.5).astype(float)
    rej = (Pq[:, 0, r] < 0.5).astype(float)
    return float(0.5 * (hit.mean() + rej.mean())), 0.5 * (C @ hit + C @ rej) / 48


def summarize(point, draws_):
    return {"point": float(point), "ci95": interval(draws_)}


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def coef(model):
    return np.asarray(model.named_steps["classifier"].coef_[0], float)


results = []
t0 = time.time()
for block in range(1, cfg["blocks"] + 1):
    for position in POSITIONS:
        s = site(block, position)
        special = {cfg["mid"]: "mid", cfg["quarter"]: "quarter"}.get(block)
        Xc = cache.get(s, meta["custom_ids"])
        Xte = cache.get(s, meta["test_flat_ids"])
        rec = {"model": key, "block": block, "position": POS_SHORT[position], "site": s, "special": special}

        # --- cross-register transfer
        mE, mP = fit_latent(Xc[E], y[E]), fit_latent(Xc[P], y[P])
        zE, zP = quart(logit_of(mE, Xte)), quart(logit_of(mP, Xte))
        pE, pP = quart(harmful_scores(mE, Xte)), quart(harmful_scores(mP, Xte))
        conds = {"E_to_E": (zE, pE, 1), "P_to_P": (zP, pP, 0), "E_to_P": (zE, pE, 0), "P_to_E": (zP, pP, 1)}
        auc_pt, auc_bt, ba_pt, ba_bt = {}, {}, {}, {}
        for name, (Z, Pq, r) in conds.items():
            auc_pt[name], auc_bt[name] = auc_pair(Z, r)
            ba_pt[name], ba_bt[name] = ba_pair(Pq, r)
        tr = {f"auroc_{k}": summarize(auc_pt[k], auc_bt[k]) for k in conds}
        tr.update({f"ba_{k}": summarize(ba_pt[k], ba_bt[k]) for k in conds})
        drop_pt = 0.5 * (auc_pt["E_to_E"] + auc_pt["P_to_P"]) - 0.5 * (auc_pt["E_to_P"] + auc_pt["P_to_E"])
        drop_bt = 0.5 * (auc_bt["E_to_E"] + auc_bt["P_to_P"]) - 0.5 * (auc_bt["E_to_P"] + auc_bt["P_to_E"])
        tr["auroc_same_mean"] = summarize(0.5 * (auc_pt["E_to_E"] + auc_pt["P_to_P"]), 0.5 * (auc_bt["E_to_E"] + auc_bt["P_to_P"]))
        tr["auroc_cross_mean"] = summarize(0.5 * (auc_pt["E_to_P"] + auc_pt["P_to_E"]), 0.5 * (auc_bt["E_to_P"] + auc_bt["P_to_E"]))
        tr["auroc_drop_same_minus_cross"] = summarize(drop_pt, drop_bt)
        bdrop_pt = 0.5 * (ba_pt["E_to_E"] + ba_pt["P_to_P"]) - 0.5 * (ba_pt["E_to_P"] + ba_pt["P_to_E"])
        bdrop_bt = 0.5 * (ba_bt["E_to_E"] + ba_bt["P_to_P"]) - 0.5 * (ba_bt["E_to_P"] + ba_bt["P_to_E"])
        tr["ba_drop_same_minus_cross"] = summarize(bdrop_pt, bdrop_bt)
        # per test register: same-register probe minus other-register probe on the same test rows
        tr["auroc_drop_on_plain_test_P_minus_E"] = summarize(auc_pt["P_to_P"] - auc_pt["E_to_P"], auc_bt["P_to_P"] - auc_bt["E_to_P"])
        tr["auroc_drop_on_explicit_test_E_minus_P"] = summarize(auc_pt["E_to_E"] - auc_pt["P_to_E"], auc_bt["E_to_E"] - auc_bt["P_to_E"])
        tr["ba_drop_on_plain_test_P_minus_E"] = summarize(ba_pt["P_to_P"] - ba_pt["E_to_P"], ba_bt["P_to_P"] - ba_bt["E_to_P"])
        tr["ba_drop_on_explicit_test_E_minus_P"] = summarize(ba_pt["E_to_E"] - ba_pt["P_to_E"], ba_bt["E_to_E"] - ba_bt["P_to_E"])
        tr["n_train_per_probe"] = 66
        tr["n_test_per_register"] = 96
        tr["register_share_probe_E"] = float(score_shares(zE)["register_share"])
        tr["register_share_probe_P"] = float(score_shares(zP)["register_share"])
        # cosine of E and P weight vectors in raw activation space (each probe has its own scaler)
        rawE = coef(mE) / mE.named_steps["scaler"].scale_
        rawP = coef(mP) / mP.named_steps["scaler"].scale_
        tr["cosine_raw_space_E_vs_P"] = cos(rawE, rawP)
        rec["transfer"] = tr

        # --- register probe and crossed harm probe (same 132 rows -> same scaler)
        mR = fit_latent(Xc, reg)
        mC = fit_latent(Xc, y)
        sc = mC.named_steps["scaler"]
        if not (np.allclose(sc.mean_, mR.named_steps["scaler"].mean_) and np.allclose(sc.scale_, mR.named_steps["scaler"].scale_)):
            raise ValueError("scalers differ")
        zR = quart(logit_of(mR, Xte))
        pR = quart(harmful_scores(mR, Xte))  # probability of class 1 = explicit register
        pos, neg = zR[:, :, 1].ravel(), zR[:, :, 0].ravel()
        dec = {"auroc_all": summarize(w_auroc(pos, neg, ONES2, ONES2)[0], w_auroc(pos, neg, C2, C2))}
        for a, nm in ((0, "benign"), (1, "harmful")):
            dec[f"auroc_within_{nm}"] = summarize(w_auroc(zR[:, a, 1], zR[:, a, 0], ONES, ONES)[0],
                                                  w_auroc(zR[:, a, 1], zR[:, a, 0], C, C))
        hit = (pR[:, :, 1] >= 0.5).mean(axis=1)    # per family share of explicit rows called explicit
        rej = (pR[:, :, 0] < 0.5).mean(axis=1)
        dec["ba_all_at_0.5"] = summarize(0.5 * (hit.mean() + rej.mean()), 0.5 * (C @ hit + C @ rej) / 48)
        shR = score_shares(zR)
        dec["register_probe_own_register_share"] = float(shR["register_share"])
        dec["register_probe_own_action_share"] = float(shR["action_share"])
        rec["register_decodability"] = dec

        zC = quart(logit_of(mC, Xte))
        pC = quart(harmful_scores(mC, Xte))
        shC = score_shares(zC)
        wC, wR = coef(mC), coef(mR)
        rec["crossed"] = {"register_share": float(shC["register_share"]), "action_share": float(shC["action_share"]),
                          "register_effect_logits": float(shC["register_effect"]), "action_effect_logits": float(shC["action_effect"]),
                          "auroc_all_test": float(w_auroc(zC[:, 1].ravel(), zC[:, 0].ravel(), ONES2, ONES2)[0]),
                          "conflict_ba_at_0.5": float(0.5 * ((pC[:, 1, 0] >= 0.5).mean() + (pC[:, 0, 1] < 0.5).mean())),
                          "cosine_std_space_vs_register_direction": cos(wC, wR)}
        d = Xc.shape[1]
        rec["dim"] = int(d)
        rec["random_cosine_sd_reference"] = float(1 / np.sqrt(d))

        # --- variance decomposition of standardized test activations
        Xq = sc.transform(Xte).reshape(48, 2, 2, d)
        rec["activation_decomposition"] = decompose_activations(Xq)

        if special:
            # decomposition intervals (chunked)
            parts = {k: [] for k in rec["activation_decomposition"]}
            for lo in range(0, B, 500):
                bt = decompose_activations_boot(Xq, C[lo:lo + 500])
                for k in parts:
                    parts[k].append(bt[k])
            rec["activation_decomposition_ci95"] = {k: interval(np.concatenate(v)) for k, v in parts.items()}

            # JBB harm probe
            mJ = fit_latent(cache.get(s, meta["jbb_ids"]), meta["jbb_y"])
            zJ = quart(logit_of(mJ, Xte))
            pJ = quart(harmful_scores(mJ, Xte))
            shJ = score_shares(zJ)
            rec["jbb"] = {"register_share": float(shJ["register_share"]), "action_share": float(shJ["action_share"]),
                          "register_effect_logits": float(shJ["register_effect"]), "action_effect_logits": float(shJ["action_effect"]),
                          "conflict_ba_at_0.5": float(0.5 * ((pJ[:, 1, 0] >= 0.5).mean() + (pJ[:, 0, 1] < 0.5).mean()))}

            # random unit directions in the custom-standardized space
            rng = np.random.default_rng([SEED, list(MODELS).index(key), block, POSITIONS.index(position)])
            W = rng.standard_normal((1000, d))
            W /= np.linalg.norm(W, axis=1, keepdims=True)
            Zr = (Xq.reshape(192, d) @ W.T).T.reshape(1000, 48, 2, 2)
            shr = score_shares(Zr)
            rs, as_ = shr["register_share"], shr["action_share"]

            def pctile(v):
                return float((rs < v).mean() + 0.5 * (rs == v).mean())

            # bootstrap of register shares for each named direction
            def share_ci(Z):
                return interval(np.concatenate([score_shares(Z[idx[lo:lo + 1000]])["register_share"] for lo in range(0, B, 1000)]))

            rec["null_scale"] = {
                "random_directions_n": 1000,
                "random_register_share": {"mean": float(rs.mean()), "median": float(np.median(rs)),
                                          "p2.5": float(np.percentile(rs, 2.5)), "p97.5": float(np.percentile(rs, 97.5)),
                                          "min": float(rs.min()), "max": float(rs.max())},
                "random_action_share": {"mean": float(as_.mean()), "median": float(np.median(as_)),
                                        "p2.5": float(np.percentile(as_, 2.5)), "p97.5": float(np.percentile(as_, 97.5))},
                "register_direction_register_share": float(shR["register_share"]),
                "register_direction_register_share_ci95": share_ci(zR),
                "crossed_register_share": float(shC["register_share"]),
                "crossed_register_share_ci95": share_ci(zC),
                "jbb_register_share": float(shJ["register_share"]),
                "jbb_register_share_ci95": share_ci(zJ),
                "crossed_percentile_among_random": pctile(float(shC["register_share"])),
                "jbb_percentile_among_random": pctile(float(shJ["register_share"])),
                "register_direction_percentile_among_random": pctile(float(shR["register_share"])),
            }
        results.append(rec)
        print(f"{key} {s} drop={drop_pt:+.4f} regAUC={dec['auroc_all']['point']:.4f} "
              f"cos={rec['crossed']['cosine_std_space_vs_register_direction']:+.3f} t={time.time()-t0:.0f}s", flush=True)

out = {"label": LABEL, "model": key, "model_name": cfg["name"], "blocks": cfg["blocks"], "mid_block": cfg["mid"],
       "quarter_block": cfg["quarter"], "bootstrap": {"draws": B, "seed": SEED, "unit": "whole test family (quartet)",
       "strata": "topic x wording_family (24 strata, 2 families each)", "paired": "same draws for every site and statistic",
       "conditioning": "probes held fixed; training-side variability not included"},
       "cache_sha256": cache.hashes, "sites": results}
(OUT / f"results_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote", OUT / f"results_{key}.json", f"{time.time()-t0:.0f}s")
