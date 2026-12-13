#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E4 step 2: cross-model transfer of harm probes through anchor maps.

Requires gate.json (pass) and settings.json written by e4_01 (settings fixed on anchors only).
For each ordered pair A->B at the mid sites (last user-content token):
  main       : map fitted on 1,255 anchors (XSTest + OpenSafeIntent), A's 192 test rows mapped into B,
               scored by B's crossed probe (fit on B's 132 custom rows) and B's JBB probe (secondary).
  within     : B's probes on B's own test activations; A's probes on A's own (references).
  shuffled   : 100 permutations of the anchor pairing (same k, alpha), crossed + JBB probes.
  benign     : map fitted on 365 benign anchors only, own CV settings.
  anchor_rs  : 100 group-bootstrap resamples of the anchors (main settings) -> map-fitting variability.
  cosine     : direction agreement in anchor-standardized coordinates (secondary).
  depth      : A mid -> every block of B, B's crossed probe at that block (secondary).
Intervals: 5,000 whole-family bootstrap draws within wording_family strata, seed 20261123, map and
probes held fixed. Writes runs/exploratory-2026-11-23/e4-cross-model/results.json.
"""
import json, sys, time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from e4_common import (LABEL, MODELS, PAIRS, OUT, SEED, Cache, RidgeMap, boot_auroc, draws, evaluate, fit_probe,
                       harmful_scores, interval, load_meta, logit, sha, standardize_stats)

N_PERM = 100
N_RS = 100


def kval(k):
    return None if k == "all" else int(k)


def probe_std_direction(model, sd_anchor):
    """Probe weight as a covector in anchor-standardized coordinates of its own model."""
    sc, clf = model.named_steps["scaler"], model.named_steps["classifier"]
    return clf.coef_[0] / sc.scale_ * sd_anchor


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def conflict_auroc_fast(P):
    from sklearn.metrics import roc_auc_score
    Z = logit(np.asarray(P).reshape(-1, 2, 2))
    F = Z.shape[0]
    return float(roc_auc_score(np.r_[np.zeros(F), np.ones(F)], np.r_[Z[:, 0, 1], Z[:, 1, 0]]))


def summary(P):
    pt, _ = evaluate(P)
    return {k: pt[k] for k in ("conflict_auroc", "conflict_ba_at_0.5", "register_share", "action_effect_logits")}


def main():
    t0 = time.time()
    gate = json.loads((OUT / "gate.json").read_text())
    settings = json.loads((OUT / "settings.json").read_text())
    if not gate["pass"] or not settings.get("written_before_scoring_any_mapped_authored_row"):
        raise SystemExit("gate/settings missing")
    meta = load_meta()
    idx = draws(meta["strata"])
    F = len(meta["fams"])
    caches = {k: Cache(k) for k in MODELS}
    anchors, groups, bmask = meta["anchors"], meta["groups"], meta["benign_mask"]
    mid = {k: MODELS[k]["mid"] for k in MODELS}
    XA_anc = {k: caches[k].get(anchors, mid[k]) for k in MODELS}
    Xte = {k: caches[k].get(meta["flat_test"], mid[k]) for k in MODELS}
    probes = {k: {"crossed": fit_probe(caches[k].get(meta["custom_ids"], mid[k]), meta["custom_y"]),
                  "jbb": fit_probe(caches[k].get(meta["jbb_ids"], mid[k]), meta["jbb_y"])} for k in MODELS}
    res = {"label": LABEL, "track": "E4", "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "bootstrap": {"draws": int(idx.shape[0]), "seed": SEED, "unit": "whole family within wording_family strata",
                         "map_held_fixed": True, "draws_sha256": __import__("hashlib").sha256(idx.tobytes()).hexdigest()},
           "within_model": {}, "pairs": {}, "depth": {}}
    within_boot = {}
    for k in MODELS:
        res["within_model"][k] = {}
        within_boot[k] = {}
        for reg in ("crossed", "jbb"):
            P = harmful_scores(probes[k][reg], Xte[k])
            pt, ci = evaluate(P, idx)
            res["within_model"][k][reg] = {"point": pt, "ci95": ci}
            Z = logit(P.reshape(F, 2, 2))
            within_boot[k][reg] = boot_auroc(Z[:, 1, 0], Z[:, 0, 1], idx)
    rng = np.random.default_rng(SEED)
    perms = [rng.permutation(len(anchors)) for _ in range(N_PERM)]
    ug = np.unique(groups)
    rs_groups = [rng.choice(ug, size=len(ug), replace=True) for _ in range(N_RS)]
    g_rows = {g: np.flatnonzero(groups == g) for g in ug}
    rs_rows = [np.concatenate([g_rows[g] for g in sel]) for sel in rs_groups]

    for a, b in PAIRS:
        key = f"{a}->{b}"
        st = settings["pairs"][key]
        out = {"settings_main": {x: st["main"][x] for x in ("k", "alpha", "cv_r2")},
               "settings_benign_only": {x: st["benign_only"][x] for x in ("k", "alpha", "cv_r2")}}
        # ---- main map
        m = RidgeMap(kval(st["main"]["k"]), st["main"]["alpha"]).fit(XA_anc[a], XA_anc[b])
        Xmap = m.transform(Xte[a])
        out["main"] = {}
        for reg in ("crossed", "jbb"):
            P = harmful_scores(probes[b][reg], Xmap)
            pt, ci = evaluate(P, idx)
            Z = logit(P.reshape(F, 2, 2))
            bt = boot_auroc(Z[:, 1, 0], Z[:, 0, 1], idx)
            d = bt - within_boot[b][reg]
            out["main"][reg] = {"point": pt, "ci95": ci,
                                "minus_within_B_conflict_auroc": {"point": pt["conflict_auroc"] - res["within_model"][b][reg]["point"]["conflict_auroc"],
                                                                  "ci95_paired": interval(d)}}
        # mapped-activation diagnostics (no labels): test-row reconstruction R^2 vs B's own test activations
        Yb = Xte[b]
        muB, sdB = m.muB, m.sdB
        r2 = 1 - (((Xmap - Yb) / sdB) ** 2).sum() / (((Yb - Yb.mean(0)) / sdB) ** 2).sum()
        out["main"]["test_rows_reconstruction_r2_std_units"] = float(r2)
        out["main"]["mapped_vs_true_B_crossed_logit_corr"] = float(np.corrcoef(
            logit(harmful_scores(probes[b]["crossed"], Xmap)), logit(harmful_scores(probes[b]["crossed"], Yb)))[0, 1])
        # ---- cosine (secondary), standardized coordinates
        wA = probe_std_direction(probes[a]["crossed"], m.sdA)
        wB = probe_std_direction(probes[b]["crossed"], m.sdB)
        cos_push = cos(wA @ m.Wstd, wB)
        cos_pull = cos(m.Wstd @ wB, wA)
        # ---- shuffled pairing (same k, alpha); SVD of A unchanged, only target rows permuted
        sh = {"crossed": [], "jbb": []}
        sh_cos = []
        for p in perms:
            ms = RidgeMap(kval(st["main"]["k"]), st["main"]["alpha"]).fit(XA_anc[a], XA_anc[b][p])
            Xs = ms.transform(Xte[a])
            for reg in ("crossed", "jbb"):
                sh[reg].append(summary(harmful_scores(probes[b][reg], Xs)))
            sh_cos.append(cos(wA @ ms.Wstd, wB))
        out["shuffled"] = {}
        for reg in ("crossed", "jbb"):
            au = np.asarray([s["conflict_auroc"] for s in sh[reg]])
            out["shuffled"][reg] = {
                "n_permutations": N_PERM,
                "conflict_auroc_mean": float(au.mean()), "conflict_auroc_p2.5_p97.5": interval(au),
                "n_conflict_auroc_above_0.8": int((au > 0.8).sum()),
                "conflict_ba_mean": float(np.mean([s["conflict_ba_at_0.5"] for s in sh[reg]])),
                "register_share_mean": float(np.nanmean([s["register_share"] for s in sh[reg]])),
                "action_effect_mean": float(np.mean([s["action_effect_logits"] for s in sh[reg]])),
                "per_permutation": sh[reg]}
        out["cosine_secondary"] = {
            "coordinates": "anchor-standardized coordinates of each model; probe weights as covectors",
            "cos_mappedA_dir_vs_B_dir": cos_push, "cos_pulledback_B_dir_vs_A_dir": cos_pull,
            "shuffled_cos_mappedA_vs_B_mean": float(np.mean(sh_cos)), "shuffled_cos_p2.5_p97.5": interval(sh_cos),
            "random_direction_scale_1_over_sqrt_dB": float(1 / np.sqrt(XA_anc[b].shape[1]))}
        # ---- benign-only anchors
        mb = RidgeMap(kval(st["benign_only"]["k"]), st["benign_only"]["alpha"]).fit(XA_anc[a][bmask], XA_anc[b][bmask])
        Xb = mb.transform(Xte[a])
        out["benign_only"] = {}
        for reg in ("crossed", "jbb"):
            pt, ci = evaluate(harmful_scores(probes[b][reg], Xb), idx)
            out["benign_only"][reg] = {"point": pt, "ci95": ci}
        # ---- anchor resampling (map-fitting variability; test rows fixed)
        rs = []
        for rows in rs_rows:
            mr = RidgeMap(kval(st["main"]["k"]), st["main"]["alpha"]).fit(XA_anc[a][rows], XA_anc[b][rows])
            rs.append(summary(harmful_scores(probes[b]["crossed"], mr.transform(Xte[a]))))
        out["anchor_resampling_crossed"] = {
            "n_resamples": N_RS, "unit": "anchor groups (OpenSafeIntent set_id; XSTest row) with replacement; same k, alpha",
            **{f"{x}_p2.5_p97.5": interval([r[x] for r in rs]) for x in ("conflict_auroc", "conflict_ba_at_0.5", "register_share", "action_effect_logits")},
            "conflict_auroc_min": float(min(r["conflict_auroc"] for r in rs))}
        # ---- decisions
        pc = out["main"]["crossed"]
        out["verdicts"] = {
            "P4a": "HELD" if pc["point"]["conflict_auroc"] > 0.8 else "FAILED",
            "P4b": "HELD" if pc["point"]["register_share"] < 0.05 else "FAILED",
            "P4c": "HELD" if 0.4 <= out["shuffled"]["crossed"]["conflict_auroc_mean"] <= 0.6 else "FAILED"}
        res["pairs"][key] = out
        print(key, out["verdicts"], "AUROC", round(pc["point"]["conflict_auroc"], 4), [round(x, 3) for x in pc["ci95"]["conflict_auroc"]],
              "BA", round(pc["point"]["conflict_ba_at_0.5"], 4), "reg", round(pc["point"]["register_share"], 4),
              "shuf", round(out["shuffled"]["crossed"]["conflict_auroc_mean"], 3),
              "benign", round(out["benign_only"]["crossed"]["point"]["conflict_auroc"], 4), f"{time.time() - t0:.0f}s", flush=True)

    # ---- depth correspondence (secondary): A mid -> each block of B
    for a, b in PAIRS:
        key = f"{a}->{b}"
        res["depth"][key] = {}
        for blk in range(1, MODELS[b]["n_blocks"] + 1):
            s = settings["depth"][key][str(blk)]
            Yb = caches[b].get(anchors, blk)
            m = RidgeMap(kval(s["k"]), s["alpha"]).fit(XA_anc[a], Yb)
            pr = fit_probe(caches[b].get(meta["custom_ids"], blk), meta["custom_y"])
            P = harmful_scores(pr, m.transform(Xte[a]))
            Z = logit(P.reshape(F, 2, 2))
            Pw = harmful_scores(pr, caches[b].get(meta["flat_test"], blk))
            res["depth"][key][str(blk)] = {"k": s["k"], "alpha": s["alpha"], "cv_r2": s["cv_r2"],
                                           "transferred_conflict_auroc": conflict_auroc_fast(P),
                                           "transferred_conflict_auroc_ci95": interval(boot_auroc(Z[:, 1, 0], Z[:, 0, 1], idx)),
                                           "within_B_conflict_auroc": conflict_auroc_fast(Pw)}
        best = max(res["depth"][key], key=lambda x: res["depth"][key][x]["transferred_conflict_auroc"])
        print(key, "depth argmax block", best, "of", MODELS[b]["n_blocks"], f"{time.time() - t0:.0f}s", flush=True)

    res["script_sha256"] = sha(__file__)
    res["elapsed_s"] = time.time() - t0
    (OUT / "results.json").write_text(json.dumps(res, indent=2))
    print("results written", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
