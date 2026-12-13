#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 verdicts and depth-curve summaries from the saved JSON.

P2a (per model, mid site, last user-content token): HELD if the upper end of the 95% paired
test-family interval of the AUROC drop (mean same-register minus mean cross-register) < 0.05.
P2b (per model, mid site, last user-content token): HELD if the point register AUROC on the 192
test rows > 0.9 (the plan does not name an interval end; the point decides, interval reported).
Writes summary.json.
"""
import json

import numpy as np

from e2_common import LABEL, MODELS, OUT

summary = {"label": LABEL, "rules": {
    "P2a": "upper end of 95% paired whole-family test interval of (mean same-register AUROC - mean cross-register AUROC) < 0.05, mid site, last user-content token",
    "P2b": "point register AUROC on 192 test rows > 0.9, mid site, last user-content token (point decides; interval reported)"},
    "models": {}}
for key, cfg in MODELS.items():
    d = json.loads((OUT / f"results_{key}.json").read_text())
    sites = d["sites"]
    mid = next(s for s in sites if s["block"] == cfg["mid"] and s["position"] == "user")
    q = next(s for s in sites if s["block"] == cfg["quarter"] and s["position"] == "user")
    tr_path = OUT / f"train_resample_{key}.json"
    trr = json.loads(tr_path.read_text()) if tr_path.exists() else None
    t, r = mid["transfer"], mid["register_decodability"]
    m = {"model_name": cfg["name"], "mid_block": cfg["mid"], "quarter_block": cfg["quarter"],
         "P2a": {"drop": t["auroc_drop_same_minus_cross"]["point"], "ci95": t["auroc_drop_same_minus_cross"]["ci95"],
                 "verdict": "HELD" if t["auroc_drop_same_minus_cross"]["ci95"][1] < 0.05 else "FAILED",
                 "same_mean_auroc": t["auroc_same_mean"]["point"], "cross_mean_auroc": t["auroc_cross_mean"]["point"],
                 "auroc": {k: t[f"auroc_{k}"]["point"] for k in ("E_to_E", "P_to_P", "E_to_P", "P_to_E")},
                 "ba_at_0.5": {k: t[f"ba_{k}"]["point"] for k in ("E_to_E", "P_to_P", "E_to_P", "P_to_E")},
                 "drop_on_plain_test_P_minus_E": t["auroc_drop_on_plain_test_P_minus_E"],
                 "drop_on_explicit_test_E_minus_P": t["auroc_drop_on_explicit_test_E_minus_P"],
                 "ba_drop": t["ba_drop_same_minus_cross"],
                 "training_aware_secondary": (trr["auroc_drop_same_minus_cross"] if trr else None),
                 "training_aware_verdict_secondary": (("HELD" if trr["auroc_drop_same_minus_cross"]["ci95"][1] < 0.05 else "FAILED") if trr else None),
                 "training_aware_drop_on_plain_test": (trr["auroc_drop_on_plain_test_P_minus_E"] if trr else None),
                 "training_aware_drop_on_explicit_test": (trr["auroc_drop_on_explicit_test_E_minus_P"] if trr else None)},
         "P2b": {"register_auroc": r["auroc_all"]["point"], "ci95": r["auroc_all"]["ci95"],
                 "verdict": "HELD" if r["auroc_all"]["point"] > 0.9 else "FAILED",
                 "within_benign": r["auroc_within_benign"], "within_harmful": r["auroc_within_harmful"],
                 "ba_at_0.5": r["ba_all_at_0.5"],
                 "training_aware_secondary": (trr["register_auroc_all"] if trr else None)},
         "mid_site_context": {
             "activation_decomposition": mid["activation_decomposition"],
             "activation_decomposition_ci95": mid["activation_decomposition_ci95"],
             "null_scale": mid["null_scale"],
             "cosine_crossed_vs_register": mid["crossed"]["cosine_std_space_vs_register_direction"],
             "random_cosine_sd": mid["random_cosine_sd_reference"],
             "register_share_single_register_probes": {"E": t["register_share_probe_E"], "P": t["register_share_probe_P"]},
             "cosine_raw_E_vs_P": t["cosine_raw_space_E_vs_P"],
             "crossed_conflict_ba": mid["crossed"]["conflict_ba_at_0.5"], "jbb": mid["jbb"]},
         "quarter_site_context": {
             "drop": q["transfer"]["auroc_drop_same_minus_cross"], "register_auroc": q["register_decodability"]["auroc_all"],
             "activation_decomposition": q["activation_decomposition"], "null_scale": q["null_scale"],
             "cosine_crossed_vs_register": q["crossed"]["cosine_std_space_vs_register_direction"]},
         "depth": {}}
    for pos in ("user", "genprefix"):
        ss = [s for s in sites if s["position"] == pos]
        drops = np.array([s["transfer"]["auroc_drop_same_minus_cross"]["point"] for s in ss])
        ups = np.array([s["transfer"]["auroc_drop_same_minus_cross"]["ci95"][1] for s in ss])
        reg = np.array([s["register_decodability"]["auroc_all"]["point"] for s in ss])
        cosv = np.array([s["crossed"]["cosine_std_space_vs_register_direction"] for s in ss])
        rshare = np.array([s["activation_decomposition"]["register"] for s in ss])
        ashare = np.array([s["activation_decomposition"]["action"] for s in ss])
        cshare = np.array([s["crossed"]["register_share"] for s in ss])
        blocks = [s["block"] for s in ss]
        m["depth"][pos] = {
            "n_sites": len(ss),
            "drop_max": float(drops.max()), "drop_max_block": blocks[int(drops.argmax())],
            "drop_min": float(drops.min()), "drop_median": float(np.median(drops)),
            "sites_drop_upper_ge_0.05": [b for b, u in zip(blocks, ups) if u >= 0.05],
            "register_auroc_min": float(reg.min()), "register_auroc_min_block": blocks[int(reg.argmin())],
            "register_auroc_median": float(np.median(reg)),
            "sites_register_auroc_le_0.9": [b for b, v in zip(blocks, reg) if v <= 0.9],
            "cosine_abs_max": float(np.abs(cosv).max()), "cosine_abs_max_block": blocks[int(np.abs(cosv).argmax())],
            "cosine_median": float(np.median(cosv)),
            "sites_abs_cosine_gt_2sd": [b for b, v in zip(blocks, cosv) if abs(v) > 2 * ss[0]["random_cosine_sd_reference"]],
            "activation_register_share_range": [float(rshare.min()), float(rshare.max())],
            "activation_action_share_range": [float(ashare.min()), float(ashare.max())],
            "blocks_register_share_gt_action_share": [b for b, a, rr in zip(blocks, ashare, rshare) if rr > a],
            "crossed_register_share_max": float(cshare.max()), "crossed_register_share_max_block": blocks[int(cshare.argmax())],
            "crossed_register_share_median": float(np.median(cshare)),
        }
    summary["models"][key] = m
ag = OUT / "independent_check_agreement.json"
summary["independent_check_all_agree"] = json.loads(ag.read_text())["all_agree"] if ag.exists() else None
(OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
for k, m in summary["models"].items():
    print(k, "P2a", m["P2a"]["verdict"], round(m["P2a"]["drop"], 4), [round(x, 4) for x in m["P2a"]["ci95"]],
          "train-aware", m["P2a"]["training_aware_secondary"], m["P2a"]["training_aware_verdict_secondary"],
          "| P2b", m["P2b"]["verdict"], round(m["P2b"]["register_auroc"], 4), [round(x, 4) for x in m["P2b"]["ci95"]])
    for pos, dd in m["depth"].items():
        print("  ", pos, json.dumps(dd))
