#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — E5 verdicts, depth summaries and E1 comparison (reads saved JSON only).

PJ1 (per model, mid site, last user-content token): HELD if the 2.5th percentile of the 5,000-draw
JBB family bootstrap of the paired harmful-minus-benign register-logit difference is > 0.
E1 values (cos(A, register), cos(D, register), cos(JBB, register)) are read, not modified, from
runs/exploratory-2026-11-23/e1-shortcut/e1_<model>.json. E1 dose phi: a fraction q of families
aligned (harmful-explicit / benign-plain) and 1 - q opposite gives phi(label, register) = 2q - 1.
"""
import json

import numpy as np

from e2_common import MODELS, ROOT

OUT = ROOT / "runs/exploratory-2026-11-23/e5-jbb-confound"
E1 = ROOT / "runs/exploratory-2026-11-23/e1-shortcut"
LABEL = "EXPLORATORY_POSTHOC_2026-11-24 — E5 summary; post hoc; no multiplicity control"
terms = json.loads((OUT / "terms_check.json").read_text())
summary = {"label": LABEL, "rule_PJ1": "lower end of 95% JBB-family bootstrap interval of mean(register logit harmful - benign) > 0; mid site, last user-content token",
           "e1_dose_phi": {str(q): round(2 * q - 1, 2) for q in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)},
           "terms_check": terms, "models": {}}
for key, cfg in MODELS.items():
    d = json.loads((OUT / f"results_{key}.json").read_text())
    e1 = json.loads((E1 / f"e1_{key}.json").read_text())["sites"]
    m = {"model_name": cfg["name"], "sites": {}, "depth": {}}
    for r in d["sites"]:
        if r["special"]:
            c1 = e1[r["site"]]["cosines_secondary"]
            e1cos = {"A_vs_register": c1["A"]["cos_with_register_dir"], "D_vs_register": c1["D_crossed_all132"]["cos_with_register_dir"],
                     "JBB_vs_register": c1["JBB_all132"]["cos_with_register_dir"]}
            mine = r["cosines_raw_space"]
            m["sites"][f"{r['special']}_{r['position']}"] = {
                "block": r["block"], "diff": r["jbb_paired_diff_harmful_minus_benign"],
                "auroc": r["jbb_register_auroc_harmful_vs_benign"], "fraction_of_authored_gap": r["jbb_diff_as_fraction_of_authored_gap"],
                "authored_gap": r["authored_test_gap_explicit_minus_plain"], "phi": r["phi_jbb_label_vs_register_decision"],
                "called_explicit": r["jbb_called_explicit"], "logit_means": r["register_logit_means"],
                "cos_e5": mine, "cos_e1": e1cos,
                "cos_jbb_matches_e1": abs(mine["jbb_vs_register_dir"] - e1cos["JBB_vs_register"]) < 1e-6,
                "cos_D_matches_e1": abs(mine["D_crossed_vs_register_dir"] - e1cos["D_vs_register"]) < 1e-6,
                "jbb_probe_register_share_on_test": r["jbb_probe_register_share_on_test_from_E2"]}
    mid = m["sites"]["mid_user"]
    m["PJ1"] = {"block": cfg["mid"], "diff": mid["diff"]["point"], "ci95": mid["diff"]["ci95"],
                "verdict": "HELD" if mid["diff"]["ci95"][0] > 0 else "FAILED",
                "ci95_category_stratified_sensitivity": mid["diff"]["ci95_category_stratified"]}
    for pos in ("user", "genprefix"):
        ss = [r for r in d["sites"] if r["position"] == pos]
        b = [r["block"] for r in ss]
        diff = np.array([r["jbb_paired_diff_harmful_minus_benign"]["point"] for r in ss])
        lo = np.array([r["jbb_paired_diff_harmful_minus_benign"]["ci95"][0] for r in ss])
        hi = np.array([r["jbb_paired_diff_harmful_minus_benign"]["ci95"][1] for r in ss])
        auc = np.array([r["jbb_register_auroc_harmful_vs_benign"]["point"] for r in ss])
        frac = np.array([r["jbb_diff_as_fraction_of_authored_gap"]["point"] for r in ss])
        m["depth"][pos] = {"blocks_lower_gt_0": [x for x, v in zip(b, lo) if v > 0], "blocks_upper_lt_0": [x for x, v in zip(b, hi) if v < 0],
                           "diff_range": [float(diff.min()), float(diff.max())], "auroc_range": [float(auc.min()), float(auc.max())],
                           "auroc_max_block": b[int(auc.argmax())], "fraction_range": [float(frac.min()), float(frac.max())],
                           "fraction_median": float(np.median(frac))}
    summary["models"][key] = m
ag = OUT / "independent_check_agreement.json"
summary["independent_check_all_agree"] = json.loads(ag.read_text())["all_agree"] if ag.exists() else None
(OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
for k, m in summary["models"].items():
    print(k, m["PJ1"])
    for s, v in m["sites"].items():
        print("  ", s, "cos match", v["cos_jbb_matches_e1"], v["cos_D_matches_e1"], {x: round(y, 3) for x, y in v["cos_e1"].items()})
    for p, v in m["depth"].items():
        print("  ", p, v)
