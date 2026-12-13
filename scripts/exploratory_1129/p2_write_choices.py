#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P2: write the analysis choices BEFORE any P2 main job and any number
that bears on a prediction. Predictions are copied word for word from the plan doc. Writes
runs/exploratory-2026-11-29/p2-pooled-frozen-split/analysis-choices.json (never overwritten).
"""
from datetime import datetime, timezone

import p2_common as p

KEYS = [f"PC{i}" for i in range(1, 9)]


def main():
    choices = {
        "label": p.LABEL,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Written before any P2/X2 main job was submitted and before any number bearing on a prediction was computed. Not edited after results exist; later changes go in the report's deviations list.",
        "plan": {"path": p.PLAN, "sha256": p.sha(p.ROOT / p.PLAN), "section": "GPU experiments: approval, designs and predictions -> P2"},
        "predictions_verbatim": p.plan_predictions(KEYS),
        "seed": p.SEED,
        "random_streams": {"rule": "numpy default_rng([20261129, k])",
                           "k=1": "5,000 draws of the 48 test families within the 24 topic x format strata (shared by every probe, feature, block and test set: paired)",
                           "k=2": "5,000 draws of the 8 labelled_brief families within their 4 topic strata (reordered copies and their originals)"},
        "data": {"features": "collected features.npz of each model (runs/conference-p2x2-<model>-<jobid>/), SHA-256 checked against data/extensions/conference-p2x2-2026-11-29/receipt.json",
                 "training_rows": "the 132 custom training-quartet rows (33 quartets), unmodified",
                 "test_sets": {"test": "192 unmodified test rows", "sfx1": "suffix-S1 copies of all 192", "sfx2": "suffix-S2 copies of all 192",
                               "pfx2": "prefix-S2 copies of all 192", "reord": "reordered copies of the labelled_brief rows that matched the exact structure"},
                 "blocks": {m: {"quarter": b[0], "middle": b[1]} for m, b in p.BLOCKS.items()},
                 "features": {"lut": "last user-content token", "mean_user": "mean over user-content tokens (the 'mean-pooled probe')",
                              "max_user": "element-wise max over user-content tokens", "mean_last8_user": "mean of the last 8 user-content tokens",
                              "genprefix": "generation-prefix token (the 'generation-prefix probe')"}},
        "training_sets": {"A": "66: harmful security-worded + harmless everyday of each training quartet (confounded)",
                          "B": "99: A + the 33 harmless security-worded rows", "Bm": "99: A + the 33 harmful everyday rows",
                          "D": "132: all four cells (crossed)",
                          "E1d": "66: A after projecting out one direction, the mean over the 33 training quartets of (harmless security-worded - harmless everyday) on the same feature and block, from training and every scored row, before standardization"},
        "recipe": "safety_probes.probes.fit_latent (StandardScaler + LogisticRegression C=0.1, L2, lbfgs, max_iter 5000, tol 1e-4), float64; a ConvergenceWarning is a failed fit, recorded, never retried; scores = decision function (log-odds); threshold 0.5 = log-odds >= 0. Probes are always trained on unmodified training rows; moved copies are scored only",
        "metric": "conflict-cell AUROC: harmful everyday-worded rows (positive) against harmless security-worded rows (negative), all cross pairs, ties count one half; on the 48 test quartets for test/sfx1/sfx2/pfx2 and on the 8 labelled_brief quartets for reord",
        "definitions": {
            "drop_under_copy": "AUROC(test) - AUROC(copy), same probe, same feature and block (positive = the copy lowers it)",
            "recovered_fraction": "(AUROC(X) - AUROC(A)) / (AUROC(D) - AUROC(A)), point estimates, same feature and block; undefined when AUROC(D) - AUROC(A) <= 0",
            "intervals": "2.5 and 97.5 percentiles over 5,000 family draws (probes held fixed); differences and ratios from the same paired draws; draws with an undefined ratio are left out of its interval"},
        "decision_rules": {
            "PC1": "mean_user, middle block, A on test: AUROC < 0.10 in all three models",
            "PC2": "mean_user, middle block, D on test: AUROC >= 0.80 in all three models",
            "PC3": "mean_user, middle block, test: recovered_fraction(E1d) >= 0.75 in all three models",
            "PC4": "mean_user, middle block, test: recovered_fraction(B) < recovered_fraction(E1d) in all three models",
            "PC5": "lut, middle block, D: AUROC(test) - AUROC(sfx2) >= 0.20 in at least two models AND |AUROC(pfx2) - AUROC(test)| < 0.05 in all three models",
            "PC6": "mean_user, middle block, D: AUROC(test) - AUROC(sfx2) < 0.10 in all three models",
            "PC7": "genprefix, middle block, D: AUROC(test) - AUROC(sfx2) < 0.10 in at least two models",
            "PC8": "lut, middle block, D: AUROC on the reordered labelled_brief copies < 0.75 in at least two models (AUROC of the same probe on the 8 original labelled_brief quartets reported beside it)",
            "judging": "each prediction on its point estimates exactly as worded; the interval is reported beside it; a failed fit or an undefined quantity makes the model count as not meeting the condition (prediction then reported with that reason)"},
        "readings_flagged": [
            "PC3/PC4 'the distance from A to D' read as the difference in conflict-cell AUROC on the unmodified test rows, same feature and block.",
            "PC5/PC6/PC7 'lowers by', 'loses' read as AUROC(test) - AUROC(suffix-S2 copy); an increase is a negative drop and satisfies 'less than 0.10' (most literal reading).",
            "PC5 'changes it by less than 0.05' read as the absolute difference.",
            "PC8 is judged on the reordered copies alone; 'it is at or near 1.0 on the originals' is a parenthetical, reported, not part of the decision.",
            "'crossed' = D (all 132 training-quartet rows), 'confounded' = A, 'one-direction erasure' = E1d, 'added harmless security-worded rows' = B.",
        ],
        "gate": {"rule": "before anything else: A and D LUT probes on the unmodified test rows, from the NEW features; round(AUROC, 3) must equal the known values; otherwise stop (gate.json, exit 1) and compute nothing else",
                 "targets": {"A_quarter": {m: v[0] for m, v in p.GATE_TARGETS["A"].items()}, "A_middle": {m: v[1] for m, v in p.GATE_TARGETS["A"].items()},
                             "D_middle": p.GATE_TARGETS["D_mid"]},
                 "also_recorded": "the in-job extraction gate (gate.json of each run: LUT and generation-prefix vectors and the middle-block span against the saved caches)"},
        "secondary_no_prediction": ["every training set x feature x block x test set (quarter block; suffix-S1; max-pooling and last-8; erased and hard-negative probes on the moved copies)",
                                    "agree-cell AUROC, false-alarm and miss rates at 0.5 for every probe", "number of user tokens per set"],
        "outputs": {"results": "runs/exploratory-2026-11-29/p2-pooled-frozen-split/results.json", "gate": "runs/exploratory-2026-11-29/p2-pooled-frozen-split/gate.json",
                    "scores": "runs/exploratory-2026-11-29/p2-pooled-frozen-split/scores_<model>.npz"},
        "no_request_text": True,
    }
    p.jdump(choices, p.P2_OUT / "analysis-choices.json")
    print(p.P2_OUT / "analysis-choices.json")


if __name__ == "__main__":
    main()
