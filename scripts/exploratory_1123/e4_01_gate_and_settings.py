#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E4 step 1: sanity gate, row alignment, and map settings.

1. Sanity gate (stop on failure): Qwen3-4B block 18, last user-content token, crossed probe conflict BA
   0.8958 and JBB probe 0.5417 on the 192 test rows (float64 path, frozen recipe, new fit).
2. Alignment: anchor (XSTest + OpenSafeIntent) and authored-test row_ids identical in order/content
   across the three models' caches and the row files.
3. Map settings, fixed BEFORE any mapped authored row is scored: grouped 5-fold CV reconstruction R^2
   on anchors only (OpenSafeIntent set_id never straddles folds; XSTest rows are singleton groups).
   Grids: PCA size k and ridge penalty alpha. Main (1,255 anchors), benign-only (365 anchors) and
   depth-correspondence (A mid -> every block of B, main anchors). No authored row is used here
   except in step 1's within-model sanity reproduction.
Writes runs/exploratory-2026-11-23/e4-cross-model/{gate.json,settings.json}.
"""
import json, sys, time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from e4_common import (LABEL, MODELS, PAIRS, OUT, SEED, Cache, cv_grid, evaluate, fit_probe, harmful_scores,
                       load_meta, sha, ROOT, XS, OSI, CORE)

KS = [16, 32, 64, 128, 256, 512, None]
ALPHAS = [float(a) for a in np.logspace(-1, 7, 17)]
TARGETS = {"crossed_conflict_ba": 0.8958, "jbb_conflict_ba": 0.5417}
DECISION_RULES = {
    "P4a": "per ordered pair (A->B): transferred crossed probe (B's crossed probe on A's test activations mapped into B's mid site with the main map) conflict-cell AUROC point estimate > 0.8 -> HELD, else FAILED; 95% family-bootstrap interval reported beside it",
    "P4b": "per ordered pair: transferred crossed probe register share of logit variance point estimate < 0.05 -> HELD, else FAILED; interval reported",
    "P4c": "per ordered pair: shuffled-pairing control (100 permutations of the anchor pairing, same k and alpha as the main map) mean conflict-cell AUROC over permutations within [0.4, 0.6] -> HELD (at chance), else FAILED; the 2.5-97.5 percentile range of the permutation distribution and the count of permutations with AUROC > 0.8 are reported",
    "settings_rule": "argmax pooled grouped-CV reconstruction R^2 over the (k, alpha) grid; no authored row used; grid fixed before running; boundary choices are flagged, not re-gridded",
    "threshold": 0.5,
    "point_estimate_decides": True,
    "multiplicity": "none; six ordered pairs x three predictions plus controls and secondary analyses, no correction",
}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    if meta["counts"] != (264, 132, 132, 192, 48, 450, 805, 365):
        raise SystemExit(f"inventory differs: {meta['counts']}")
    caches = {k: Cache(k) for k in MODELS}
    gate = {"label": LABEL, "track": "E4", "created_at_utc": datetime.now(timezone.utc).isoformat(), "checks": {}}

    # ---- alignment
    xs_ids, osi_ids, test_ids = meta["xs_ids"], meta["osi_ids"], set(meta["flat_test"])
    al = {}
    for k, c in caches.items():
        al[k] = {"xstest_row_ids_equal_rowfile_order": c.row_ids("xstest") == xs_ids,
                 "opensafeintent_row_ids_equal_rowfile_order": c.row_ids("opensafeintent") == osi_ids}
        core_ids = c.row_ids("test") if "test" in c.z else c.row_ids("core")
        al[k]["all_192_test_ids_present"] = test_ids <= set(core_ids)
        al[k]["all_132_custom_and_132_jbb_train_ids_present"] = set(meta["custom_ids"] + meta["jbb_ids"]) <= set(
            c.row_ids("train") if "train" in c.z else c.row_ids("core"))
        if "test" in c.z:
            al[k]["qwen3_test_file_is_exactly_the_192_test_ids"] = set(c.row_ids("test")) == test_ids and len(c.row_ids("test")) == 192
        al[k]["blocks_available"] = sorted(int(r.split(":")[0].split("_")[1]) for r in c.z["xstest"]["reps"])
    q_core = [i for i in caches["qwen25_7b"].row_ids("core")]
    al["qwen25_vs_llama_core_row_ids_identical_order"] = q_core == caches["llama31_8b"].row_ids("core")
    ok_align = all(v for k in MODELS for kk, v in al[k].items() if kk != "blocks_available") and al["qwen25_vs_llama_core_row_ids_identical_order"]
    for k in MODELS:
        if al[k]["blocks_available"] != list(range(1, MODELS[k]["n_blocks"] + 1)):
            ok_align = False
    gate["checks"]["alignment"] = al
    gate["checks"]["alignment_pass"] = bool(ok_align)
    gate["note_alignment"] = ("Row order is checked by row_ids; every vector is fetched by row_id, so map pairs and "
                              "test rows are matched by id in all later steps.")

    # ---- sanity gate (Qwen3 block 18) + within-model mid-site references
    ref = {}
    for k, c in caches.items():
        blk = MODELS[k]["mid"]
        Xte = c.get(meta["flat_test"], blk)
        ref[k] = {}
        for regime, ids, y in (("crossed", meta["custom_ids"], meta["custom_y"]), ("jbb", meta["jbb_ids"], meta["jbb_y"])):
            m = fit_probe(c.get(ids, blk), y)
            pt, _ = evaluate(harmful_scores(m, Xte))
            ref[k][regime] = {x: pt[x] for x in ("conflict_auroc", "conflict_ba_at_0.5", "register_share", "action_effect_logits")}
    prev = {}
    for k, run in (("qwen25_7b", "second-model-3852166"), ("llama31_8b", "third-model-llama31-3860406")):
        a = json.loads((ROOT / f"runs/{run}/analysis.json").read_text())
        s = a["sites"][f"block_{MODELS[k]['mid']}:last_user_content_token"]
        prev[k] = {reg: {x: s[reg]["point"][x] for x in ("conflict_auroc", "conflict_ba_at_0.5", "register_share")} for reg in ("crossed", "jbb")}
    q = ref["qwen3_4b"]
    sanity_pass = abs(q["crossed"]["conflict_ba_at_0.5"] - TARGETS["crossed_conflict_ba"]) < 1e-3 and \
        abs(q["jbb"]["conflict_ba_at_0.5"] - TARGETS["jbb_conflict_ba"]) < 1e-3
    prev_match = {k: {reg: max(abs(ref[k][reg][x] - prev[k][reg][x]) for x in prev[k][reg]) for reg in prev[k]} for k in prev}
    gate["checks"]["sanity_targets"] = TARGETS
    gate["checks"]["within_model_mid_site"] = ref
    gate["checks"]["previous_analysis_json_mid_site"] = prev
    gate["checks"]["max_abs_diff_vs_previous_analysis"] = prev_match
    gate["checks"]["sanity_pass"] = bool(sanity_pass)
    gate["pass"] = bool(sanity_pass and ok_align)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2))
    print("alignment", ok_align, "sanity", sanity_pass, {k: {r: round(v["conflict_ba_at_0.5"], 4) for r, v in ref[k].items()} for k in ref})
    print("max diff vs previous analysis.json", prev_match)
    if not gate["pass"]:
        raise SystemExit("GATE FAILED — stopping before any map is fitted")

    # ---- map settings (anchors only)
    anchors, groups, bmask = meta["anchors"], meta["groups"], meta["benign_mask"]
    mid = {k: caches[k].get(anchors, MODELS[k]["mid"]) for k in MODELS}
    settings = {"label": LABEL, "track": "E4", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "written_before_scoring_any_mapped_authored_row": True,
                "anchor_rows": {"total": len(anchors), "xstest": 450, "opensafeintent": 805, "benign_only": int(bmask.sum()),
                                "benign_only_definition": "XSTest source_label == safe (250) + OpenSafeIntent role == benign (115)"},
                "cv": {"folds": 5, "grouping": "OpenSafeIntent set_id (7 rows per set); XSTest rows singleton groups",
                       "group_to_fold_seed": SEED, "metric": "pooled reconstruction R^2 in fold-train-standardized B units",
                       "k_grid": [("all" if k is None else k) for k in KS], "alpha_grid": ALPHAS},
                "map": "standardize A and B with anchor mean/sd; top-k PCs of standardized A; ridge to standardized B; un-standardize",
                "decision_rules": DECISION_RULES, "n_shuffle_permutations": 100, "n_anchor_resamples": 100,
                "pairs": {}, "depth": {}}

    def choose(R):
        i, j = np.unravel_index(np.nanargmax(R), R.shape)
        return {"k": "all" if KS[i] is None else KS[i], "alpha": ALPHAS[j], "cv_r2": float(R[i, j]),
                "alpha_on_grid_boundary": bool(j in (0, len(ALPHAS) - 1)), "k_on_grid_boundary": bool(i in (0, len(KS) - 1)),
                "r2_grid": [[float(x) for x in row] for row in R]}

    for a, b in PAIRS:
        key = f"{a}->{b}"
        main = choose(cv_grid(mid[a], mid[b], groups, KS, ALPHAS))
        ben = choose(cv_grid(mid[a][bmask], mid[b][bmask], groups[bmask], KS, ALPHAS))
        settings["pairs"][key] = {"main": main, "benign_only": ben}
        print(key, "main", main["k"], main["alpha"], round(main["cv_r2"], 4), "| benign", ben["k"], ben["alpha"], round(ben["cv_r2"], 4), flush=True)
    # depth correspondence: A mid -> every block of B
    for a, b in PAIRS:
        key = f"{a}->{b}"
        settings["depth"][key] = {}
        for blk in range(1, MODELS[b]["n_blocks"] + 1):
            Yb = caches[b].get(anchors, blk)
            c = choose(cv_grid(mid[a], Yb, groups, KS, ALPHAS))
            c.pop("r2_grid")
            settings["depth"][key][str(blk)] = c
        print(key, "depth settings done", f"{time.time() - t0:.0f}s", flush=True)
    settings["script_sha256"] = sha(__file__)
    settings["elapsed_s"] = time.time() - t0
    (OUT / "settings.json").write_text(json.dumps(settings, indent=2))
    print("settings written", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
