#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track X1: write the analysis choices BEFORE any X1 main job exists and before any
number about the new models is computed. Predictions are copied word for word from the plan doc. Writes
runs/exploratory-2026-11-29/x1-new-models/analysis-choices.json (never overwritten).
"""
from datetime import datetime, timezone

import p2_common as p
import x1_common as x


def predictions():
    lines = [l for l in (p.ROOT / p.PLAN).read_text(encoding="utf-8").splitlines() if l.startswith("- PN")]
    d = {l[2:].split(".")[0]: l for l in lines}
    return {k: d[k] for k in ("PN1", "PN2", "PN3", "PN4")}


def main():
    gate = (x.OUT / "gate-saved-data.json")
    choices = {
        "label": x.LABEL,
        "written_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "Written before any X1 main job was submitted and before any number about the new models was computed. Not edited after results exist; later changes go in the report's deviations list.",
        "plan": {"path": p.PLAN, "sha256": p.sha(p.ROOT / p.PLAN), "section": "GPU experiments: approval, designs and predictions -> X1"},
        "predictions_verbatim": predictions(),
        "models": {m: {"name": x.MODEL_NAMES[m], "num_blocks": x.NUM_BLOCKS[m], "quarter_block": x.BLOCKS[m][0], "middle_block": x.BLOCKS[m][1]}
                   for m in x.MODEL_ORDER},
        "seed": p.SEED,
        "random_streams": {"rule": "numpy default_rng([20261129, k]) (p2_common.family_draws)",
                           "k=1": "5,000 draws of the 48 test families within the 24 topic x format strata, shared by every site, probe, feature, block and test set (paired)",
                           "k=2": "5,000 draws of the 8 labelled_brief families within their strata (reordered copies and their originals)"},
        "data": {"allblock": "allblock.npz of each model: raw block outputs 1..L at the LUT and the generation-prefix token for the 264 training and 192 test rows",
                 "pooled": "features.npz of each model: five features at the quarter and middle block for train, test, sfx1, sfx2, pfx2, reord",
                 "integrity": "SHA-256 of every collected file checked against data/extensions/conference-x1-2026-11-29/receipt.json; in-job gate.json must be PASS; the pooled LUT and generation-prefix vectors must equal the all-block vectors at the same block (checked again here, bit-identical)"},
        "analysis_1_allblock": {
            "probes": {"crossed": "the 132 custom training-quartet rows (all four cells)", "jbb": "the 132 JBB training rows"},
            "sites": "every block 1..L x {LUT, generation-prefix token}",
            "scores": "harmful-class probability from safety_probes.probes.harmful_scores; z = logit(p) as in analyze_h1_h3",
            "metrics": {"conflict_ba_at_0.5": "0.5 * (share of harmful everyday-worded test rows with p >= 0.5 + share of harmless security-worded test rows with p < 0.5)",
                        "conflict_auroc": "harmful everyday (positive) vs harmless security-worded (negative)",
                        "wording_share": "register share of analyze_h1_h3.shares: n (register effect / 2)^2 / sum (z - mean z)^2 on the 192 test rows, register effect = mean z(explicit) - mean z(plain)",
                        "also": "action share, family share, agree-cell AUROC, false-alarm and miss rates at 0.5"},
            "gap": "crossed minus JBB, point and paired-bootstrap interval"},
        "analysis_2_pooled": {
            "training_sets": {"A": "66: harmful security-worded + harmless everyday (confounded)", "B": "99: A + the 33 harmless security-worded rows",
                              "Bm": "99: A + the 33 harmful everyday rows", "D": "132: all four cells (crossed)",
                              "E1d": "66: A after projecting out the mean over the 33 training quartets of (harmless security-worded - harmless everyday), same feature and block, from training and every scored row, before standardization"},
            "recipe": "p2_common.fit_trainset (fit_latent; decision function = log-odds; threshold 0.5 = log-odds >= 0); probes trained on unmodified training rows; moved copies scored only",
            "metric": "conflict-cell AUROC on the 48 test quartets (test, sfx1, sfx2, pfx2) and on the 8 labelled_brief quartets (reord, lb_original)",
            "recovered_fraction": "(AUROC(X) - AUROC(A)) / (AUROC(D) - AUROC(A)), point estimates on the unmodified test rows, same feature and block; undefined when AUROC(D) - AUROC(A) <= 0",
            "drop_under_copy": "AUROC(test) - AUROC(copy), same probe"},
        "decision_rules": {
            "PN1": "for EACH of the two new models: crossed conflict_ba_at_0.5 - JBB conflict_ba_at_0.5 > 0 at block_<L/2>:last_user_content_token (point estimate); held iff true in both models",
            "PN2": "for EACH model: wording (register) share of the crossed probe's z at block_<L/2>:last_user_content_token < 0.05 (point estimate); held iff true in both",
            "PN3": "for EACH model: mean_user feature, middle block, A on test: conflict AUROC < 0.10 AND D on test: conflict AUROC >= 0.80; held iff true in both",
            "PN4": "for EACH model: mean_user feature, middle block: recovered_fraction(E1d) >= 0.75; held iff true in both",
            "judging": "each prediction on its point estimates exactly as worded; the interval is reported beside it; a failed fit or an undefined quantity counts as not meeting the condition (reported with the reason); evaluated once, at the middle block"},
        "readings_flagged": [
            "'both new models' read as: the condition must hold in each of the two models.",
            "PN1 'positive' read as strictly greater than zero.",
            "PN2 'wording share of the crossed LUT probe's score' = register share of the crossed probe's logit on the 192 test rows (second-model definition, H1).",
            "PN3 'confounded' = A, 'crossed' = D, 'mean-pooled' = mean over user-content tokens; PN4 'one-direction erasure' = E1d, 'distance from A to D' = difference in conflict AUROC on the unmodified test rows.",
            "PN1 and PN2 use the probability/logit path of analyze_h1_h3 (as in the second- and third-model analyses); PN3 and PN4 use the decision-function path of P2. Both are the same frozen recipe; the paths differ only in clipping of extreme probabilities (|logit| > ~36.7)."],
        "gate": {"saved_data": "x1_gate.py must have passed (gate-saved-data.json) before any new-model number: Qwen3-4B block 18 crossed/JBB 0.896/0.542, every all-block site of Qwen2.5-7B and Llama 3.1 8B against their analysis.json, and the P2/M1 A/D values, all at three decimals",
                 "gate_file_sha256_at_choice_time": p.sha(gate) if gate.exists() else None,
                 "collected": "pooled LUT and generation-prefix features equal the all-block vectors at the same block (bit-identical), else stop"},
        "secondary_no_prediction": ["quarter block for everything", "all other blocks and the generation-prefix position in analysis 1",
                                    "the moved copies (sfx1, sfx2, pfx2, reord) for every probe", "max_user, mean_last8_user, genprefix, lut features",
                                    "B and Bm and their recovered fractions", "agree-cell AUROC, false-alarm and miss rates at 0.5"],
        "outputs": {"results": "runs/exploratory-2026-11-29/x1-new-models/results.json",
                    "scores": "runs/exploratory-2026-11-29/x1-new-models/scores_<model>.npz"},
        "no_request_text": True,
    }
    p.jdump(choices, x.OUT / "analysis-choices.json")
    print(x.OUT / "analysis-choices.json")


if __name__ == "__main__":
    main()
