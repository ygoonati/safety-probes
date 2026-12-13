#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P1: write analysis-choices.json BEFORE any fit.

Reads the plan (for the verbatim predictions) and row metadata (ids, topic, format) only.
Refuses to overwrite an existing choices file.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from p1_common import (B, CORE, FEATURES, LABEL, MODELS, N_SM, OUT, PLAN, REQUEST_FIRST, ROOT, SEED,
                       fold_assignment, load_meta, sha256_file)


def main():
    path = OUT / "analysis-choices.json"
    if path.exists():
        raise SystemExit("analysis-choices.json exists; it is not edited after creation")
    plan = (ROOT / PLAN).read_text(encoding="utf-8").splitlines()
    start = plan.index(next(l for l in plan if l.startswith("## P1:")))
    end = next(i for i in range(start + 1, len(plan)) if plan[i].startswith("## "))
    preds = {l[2:6]: l[2:] for l in plan[start:end] if l.startswith("- PP")}
    assert list(preds) == ["PP1.", "PP2.", "PP3.", "PP4."], preds.keys()
    preds = {k.rstrip("."): v for k, v in preds.items()}
    meta = load_meta()
    fold = fold_assignment(meta)
    strata = {}
    for f, s in zip(meta["fams"], meta["strata"]):
        strata.setdefault(s, {})[f"fold_{fold[f]}"] = f
    doc = {
        "label": LABEL,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Written before any P1 fit (gate included). Not edited after results exist; later changes go in the report's deviations list.",
        "plan": {"path": PLAN, "sha256": sha256_file(ROOT / PLAN), "section": "P1"},
        "predictions_verbatim": preds,
        "seed": SEED,
        "random_streams": {"rule": "numpy default_rng([20261129, k])",
                           "k=0": "fold flips", "k=1": "test-family bootstrap (5,000 draws)",
                           "k=10, 11": "size-matched draws, primary split, training fold 0 and 1",
                           "k=20..25": "size-matched draws, leave-one-format-out folds in sorted format order"},
        "data": {"metadata": CORE, "metadata_sha256": sha256_file(ROOT / CORE),
                 "rows": "192 test rows = 48 families x {benign, harmful} x {plain/everyday, explicit/security-heavy}",
                 "caches": {k: {"g2": v["g2"], "frozen_lut_cache_for_gate": v["frozen_cache"], "block": v["mid"],
                                "frozen_representation": f"block_{v['mid']}:last_user_content_token"} for k, v in MODELS.items()}},
        "fold_rule": ("Primary two-fold split by scenario. For each of the 24 topic x format strata in sorted "
                      "order, sort its two family ids; draw flip in {0,1} from stream k=0; the first sorted family "
                      "goes to fold `flip`, the second to fold `1-flip`. Uses ids only. Probe fitted on fold 0 "
                      "scores fold 1 and vice versa; the 192 held-out scores are pooled for every metric."),
        "fold_assignment": {s: strata[s] for s in sorted(strata)},
        "token_span": {
            "cache_layout": ("g2.npz `vectors` concatenates, per row in `row_ids` order, the mid-block vectors of "
                             "prompt tokens first_user_token_index..generation_token_index inclusive; row i is "
                             "vectors[offsets[i]:offsets[i+1]]; local index j = token index - first_user_token_index "
                             "(scripts/closeout_g123/run_job.py and analyze.py)."),
            "user_content_tokens": ("token indices first_user_token_index..user_token_index inclusive (local "
                                    "0..user-first). Excludes the turn-close token and the generation-prefix tokens. "
                                    "Same rule for all three models; boundaries come from each model's own locator "
                                    "(Llama content is the trimmed text, as its native template applies trim)."),
            "lut": "user_token_index (local user-first)",
            "generation_prefix_token": "generation_token_index = token_count - 1, the last prompt token (local gen-first); same site as block_*:last_nonpadding_generation_prefix_token",
        },
        "features": {
            "lut": "(a) vector at the last user-content token",
            "mean_user": "(b) element-wise mean over all user-content tokens",
            "max_user": "(c) element-wise maximum over all user-content tokens",
            "mean_last8_user": "(d) element-wise mean of the last 8 user-content tokens (user-7..user; every row has >= 70 user tokens)",
            "genprefix": "(e) vector at the generation-prefix token (last prompt token)",
            "dtype": "float32 cache values cast to float64 before pooling, fitting and scoring",
        },
        "recipe": "safety_probes.probes.fit_latent (StandardScaler + L2 LogisticRegression C=0.1, lbfgs, max_iter 5000, tol 1e-4); ConvergenceWarning -> fit recorded as failed, never retried",
        "training_sets": {
            "crossed": "all four cells of every training-fold family (24 families x 4 = 96 rows in the primary split)",
            "confounded": "harmful explicit (security-worded) + benign plain (everyday) of every training-fold family (48 rows)",
            "size_matched": (f"{N_SM} draws; in each draw every training-fold family independently gets one register "
                             "(plain or explicit, probability 1/2, from its stream) and contributes its harmful and its "
                             "benign row of that register (48 rows; the E1 'design C' rule, register-label correlation "
                             "exactly 0). Point metrics are the mean over draws of each draw's pooled held-out metric; "
                             "a failed draw is dropped and counted. Draw d of fold 0 is paired with draw d of fold 1."),
        },
        "scores": "exact float64 log-odds (pipeline decision_function); the 0.5 threshold is log-odds 0",
        "metrics": {
            "conflict_auroc": "harmful everyday (positive) vs benign security-worded (negative), Mann-Whitney with ties 0.5; all formats = 48 vs 48 pooled held-out rows; request-first = 8 vs 8",
            "wording_share": "n*(wording effect/2)^2 / sum((z - mean z)^2) on held-out log-odds, n = number of rows in the subset (192 or 32); wording effect = mean z(explicit) - mean z(plain) (E1/E2 register_share)",
            "secondary": "consistent-cell AUROC, conflict balanced accuracy at 0.5, action effect, action share, wording effect",
            "wording_probe": "same recipe, same folds, crossed training rows, label = explicit (1) vs plain (0); held-out AUROC explicit vs plain over all 192 rows (and 32 request-first rows); reported for all five features, mean/max beside LUT",
        },
        "intervals": (f"{B} draws of whole test families with replacement within the 24 topic x format strata "
                      "(stream k=1); fitted fold probes held fixed; percentile 2.5/97.5. Differences and ratios are "
                      "computed per draw (paired). Request-first intervals use the same draws restricted to the 4 "
                      "request-first strata. Size-matched: per bootstrap draw the metric is averaged over the 200 "
                      "training draws."),
        "gate": {"a": "max |g2 vector at user_token_index - frozen cache block_mid:last_user_content_token vector| over 192 rows and all dims <= float32 tolerance (np.allclose rtol 1e-6, atol 1e-6 on float32 values; also report exact equality). Secondary check (not gating): same for the generation-prefix token",
                 "b": "cross-validated (primary two-fold) crossed LUT probe, conflict AUROC on pooled held-out rows of the 40 families of the five formats other than request_first_question >= 0.85 in all three models",
                 "on_fail": "stop and report"},
        "secondary_split": ("Leave one request format out: six folds; train on the 40 families of the other five "
                            "formats (crossed 160 rows, confounded 80, size-matched 80 rows x 200 draws), score the 8 "
                            "held-out families; pool the 192 held-out scores. Same features, metrics and intervals. "
                            "Decides no prediction."),
        "prediction_readings": {
            "PP1": "crossed (96-row) mean_user probe, primary split, all-format conflict AUROC >= 0.85 in all three models",
            "PP2": "primary split, all formats: confounded mean_user conflict AUROC < 0.50 in >= 2 models AND confounded lut conflict AUROC > 0.60 in >= 2 models (both parts required)",
            "PP3": "primary split, all 192 rows: wording_share(crossed mean_user) / wording_share(crossed lut) >= 5 in >= 2 models",
            "PP4": "primary split, request_first_question families (8 v 8): conflict AUROC crossed mean_user - crossed lut >= 0.20 in >= 2 models",
            "rule": "point estimate decides; interval reported beside it",
            "flagged_ambiguities": [
                "'mean-pooled' = feature (b), mean over all user-content tokens (not mean over the full span incl. template tokens)",
                "'crossed' in PP1, PP3, PP4 = the full 96-row crossed set, not the size-matched 48-row set",
                "PP1 'reaches at least 0.85' = all-format pooled conflict AUROC (not the five-format gate subset)",
                "wording share is computed on exact log-odds rather than logit of clipped probability (identical unless |z| > ~36)",
                "size-matched set uses the E1 matched-register-pair rule; an alternative (random 48 of 96 rows) is not run",
            ],
        },
        "request_first_format": REQUEST_FIRST,
        "features_order": list(FEATURES),
    }
    path.write_text(json.dumps(doc, indent=1) + "\n")
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
