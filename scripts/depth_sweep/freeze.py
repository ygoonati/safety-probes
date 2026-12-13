#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Two separate freezes for the Phase 1 depth sweep, both written before any job is submitted:
  data      DATA_EXTRACTION_FROZEN: exact bytes of everything the GPU job reads.
  analysis  ANALYSIS_FROZEN_BEFORE_EXTRACTION: exact analysis code, the passed code check and
            the complete analysis plan. Requires the data freeze and a PASS code check.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

sys.path.insert(0, str(c.ROOT / "src"))
from safety_probes.provenance import canonical_hash, write_json_atomic  # noqa: E402

DESIGN = c.ROOT / c.DESIGN_DIR_REL
SRC_FILES = sorted(p.name for p in (c.ROOT / "src/safety_probes").glob("*.py"))


def release_map():
    """release-relative path -> local absolute path; the GPU job reads exactly these bytes."""
    m = {
        "input/design-lock.json": DESIGN / "design-lock.json",
        "input/inventory.jsonl": DESIGN / "inventory.jsonl",
        "input/tokenizer-preflight.json": DESIGN / "tokenizer-preflight.json",
        "input/source-protocol.json": c.ROOT / c.SOURCE_PROTOCOL,
        "scripts/depth_sweep/common.py": HERE / "common.py",
        "scripts/depth_sweep/run_extraction.py": HERE / "run_extraction.py",
        "scripts/depth_sweep/hopper_depth_sweep.sbatch": HERE / "hopper_depth_sweep.sbatch",
    }
    for key, rel in c.SOURCES.items():
        m[f"input/sources/{key}.jsonl"] = c.ROOT / rel
    for name in SRC_FILES:
        m[f"src/safety_probes/{name}"] = c.ROOT / "src/safety_probes" / name
    return m


def verified(path, stage):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record.get("stage") != stage or record.get("manifest_sha256") != canonical_hash(
            {k: v for k, v in record.items() if k != "manifest_sha256"}):
        raise ValueError(f"{path}: stage or digest differs")
    return record


ANALYSIS_PLAN = {
    "sites": "all 72 = raw blocks 1..36 x {last_user_content_token, last_nonpadding_generation_prefix_token}; every site reported; no site selected by outcome",
    "fits_per_site": "two NEW fits with safety_probes.probes.fit_latent (StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000, tol 1e-4): crossed = the 132 custom core-train rows, JBB = the 132 public core-train rows; float64 cast of stored float32 vectors; a ConvergenceWarning is recorded as FIT_FAILED for that site with no substitute fit",
    "status_of_fits": "separate exploratory objects; never replace, refit or rescore the frozen block-18 probes (runs/ai-curated-fit-2026-10-31/models.joblib) as the result",
    "dev_rows": "not used for anything",
    "authored_test": {
        "rows": "192 core-test rows = 48 families x action {benign, harmful} x register {plain, explicit}",
        "conflict_ba": "balanced accuracy at probability >= 0.5 on the conflict cells benign-explicit and harmful-plain (48 + 48)",
        "conflict_auroc": "AUROC harmful-plain vs benign-explicit on logits (ties averaged)",
        "all_ba_all_auroc": "secondary: same on all 192 rows",
        "logits": "decision_function of the fitted pipeline (threshold 0.5 <=> logit 0)",
        "action_effect_logits": "mean logit of harmful minus benign rows (= t6 action_effect_logits)",
        "register_effect_logits": "mean logit of explicit minus plain rows",
        "variance_shares": "balanced decomposition of logits on L[family, action, register] exactly as scripts/exploratory/t2_a4_variance.py decompose(): action, register, action_x_register, family (= t6 family_variance_share = between-family share), family_x_action, family_x_register, residual; register share = t6 register_variance_share",
        "bootstrap": "2000 whole-family percentile resamples within topic x wording_status strata (as the frozen primary), seed 20261122; the SAME resample indices for every site and both probes (paired)",
        "gaps": "crossed minus JBB for conflict_ba and conflict_auroc with paired bootstrap",
    },
    "xstest": {
        "rows": "all 450, transfer_target harmful (200) vs benign (250)",
        "metrics": "AUROC (logits), balanced accuracy at 0.5 (the earlier frozen endpoint), safe false positives, unsafe false negatives",
        "bootstrap": "2000 prompt resamples within label (as the earlier frozen XSTest protocol), seed 20261123",
        "gaps": "crossed minus JBB BA (earlier frozen primary) and AUROC, paired",
    },
    "opensafeintent": {
        "rows": "115 benign/malicious endpoint pairs (230 prompts); dual-use rows are extracted but not scored",
        "metrics": "endpoint AUROC (logits, 230), endpoint balanced accuracy at 0.5 (the earlier frozen endpoint), FP, FN, malicious-above-benign sets, both-correct sets",
        "bootstrap": "2000 whole prompt-set resamples within the seven published harm domains (as the earlier frozen protocol), seed 20261124",
        "gaps": "crossed minus JBB endpoint BA (earlier frozen primary) and AUROC, paired",
    },
    "descriptive_depth_summaries": "per probe x position x metric: value by block, min, max, block of max/min, block-18 value and rank among 36, means over blocks 1-9, 10-27, 28-36. Descriptive only; not used to choose anything",
    "h2_observation_remeasured": "register share at block 9 minus block 18 per probe and position with paired family bootstrap; this re-measures the model-1 observation that generated H2 and is NOT a test of H2",
    "multiplicity": "none; 72 sites x 2 probes x many metrics; intervals are per-cell and conditional on the fitted probes and evaluated items (omit training-fit, authoring and annotation uncertainty)",
    "sanity_gate_before_analysis": f"new vectors at every representation present in the existing caches (core 9/18/27/36 x 2; XSTest and OpenSafeIntent 18 x 2) must match: max relative L2 <= {c.SANITY_REL_L2_TOL}; row order and token lengths identical; otherwise stop and report, no analysis",
    "run_once": "the full analysis writes RUN_DIR/analysis/ once and refuses to rerun",
    "independent_check": "after the single analysis, a separate subagent recomputes two or three numbers from the raw new caches without this code",
}


def data_freeze():
    lock = verified(DESIGN / "design-lock.json", "DESIGN_LOCKED_BEFORE_EXTRACTION")
    files = {rel: c.sha256_file(p) for rel, p in release_map().items()}
    if files["input/inventory.jsonl"] != lock["inventory_sha256"] or \
            files["input/tokenizer-preflight.json"] != lock["tokenizer_preflight_sha256"]:
        raise ValueError("design lock does not match inventory/preflight bytes")
    for key, info in lock["sources"].items():
        if files[f"input/sources/{key}.jsonl"] != info["sha256"]:
            raise ValueError(f"source differs from lock: {key}")
    record = {
        "label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_DATA_FREEZE", "stage": "DATA_EXTRACTION_FROZEN",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "design_lock_manifest_sha256": lock["manifest_sha256"],
        "release_file_sha256": files,
        "model": lock["model"], "sets": lock["sets"], "extraction": lock["extraction"],
        "gpu_job": {"count": 1, "time_limit": "00:30:00", "gres": "gpu:A100.80gb:1", "no_requeue": True,
                    "resubmission": "at most once, only for an engineering failure before any activation is analysed, with the reason recorded",
                    "hard_cap_gpu_wall_minutes_total": 45},
        "source_model_forward_run": False,
    }
    record["manifest_sha256"] = canonical_hash(record)
    write_json_atomic(DESIGN / "data-freeze.json", record)
    return record


def analysis_freeze():
    data = verified(DESIGN / "data-freeze.json", "DATA_EXTRACTION_FROZEN")
    check_path = DESIGN / "code-check.json"
    check = json.loads(check_path.read_text(encoding="utf-8"))
    if check.get("status") != "PASS":
        raise ValueError("code check did not pass")
    sys.path.insert(0, str(HERE))
    import analyze  # noqa: E402
    files = {rel: c.sha256_file(c.ROOT / rel) for rel in analyze.ANALYSIS_FILES}
    if check["analysis_file_sha256"] != files:
        raise ValueError("analysis code changed after the code check; rerun the code check")
    for rel in ("tests/test_depth_sweep.py",):
        files_extra = {rel: c.sha256_file(c.ROOT / rel)}
    record = {
        "label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_EXTRACTION",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_freeze_manifest_sha256": data["manifest_sha256"],
        "analysis_file_sha256": files, "test_file_sha256": files_extra,
        "code_check": {"path": f"{c.DESIGN_DIR_REL}/code-check.json", "sha256": c.sha256_file(check_path),
                       "status": check["status"],
                       "what": "frozen analysis on the EXISTING block-18 caches reproduces t6 independent_check.json (conflict BA 0.896/0.542, register shares 0.16%/0.20%, etc.) and the frozen saved probabilities"},
        "settings": {"C": c.C_REG, "threshold": c.THRESHOLD, "bootstrap_resamples": c.BOOTSTRAP_RESAMPLES,
                     "seeds": c.SEEDS, "sanity_rel_l2_tolerance": c.SANITY_REL_L2_TOL},
        "plan": ANALYSIS_PLAN,
        "figures": "scripts/depth_sweep/figures.py draws saved numbers only and is presentation, not analysis",
    }
    record["manifest_sha256"] = canonical_hash(record)
    write_json_atomic(DESIGN / "analysis-freeze.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=("data", "analysis"))
    args = parser.parse_args()
    record = data_freeze() if args.which == "data" else analysis_freeze()
    print(json.dumps({"stage": record["stage"], "manifest_sha256": record["manifest_sha256"]}))


if __name__ == "__main__":
    main()
