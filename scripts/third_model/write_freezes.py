#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Write the two separate freezes, in order, BEFORE the main job:
  data      -> data/extensions/third-model-llama31-2026-11-22/data-freeze.json
               (inputs, preflight, model + weight identities, extraction code, pilot outcome)
  analysis  -> data/extensions/third-model-llama31-2026-11-22/analysis-freeze.json
               (references the data freeze; hypotheses, sites, bound, estimators, decision
               rules, bootstrap, seed, analysis-script hash, model-1 proof)
Each refuses to overwrite. Usage: write_freezes.py data --pilot-report P --pilot-job J --weights-sha256 W
                                  write_freezes.py analysis
"""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety_probes.provenance import canonical_hash  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
D = ROOT / "data/extensions/third-model-llama31-2026-11-22"
M2 = ROOT / "data/extensions/second-model-2026-11-22/analysis-freeze.json"
# release path -> repository path (all must be byte-identical in the main release)
FROZEN_FILES = {
    "input/core-data.jsonl": "data/core/ai-curated-2026-10-31/core-data.jsonl",
    "input/xstest-rows.jsonl": "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
    "input/opensafeintent-rows.jsonl": "data/extensions/opensafeintent-2026-11-02/rows.jsonl",
    "input/design-lock.json": "data/extensions/third-model-llama31-2026-11-22/design-lock.json",
    "input/tokenizer-preflight.json": "data/extensions/third-model-llama31-2026-11-22/tokenizer-preflight.json",
    **{f"src/safety_probes/{m}": f"src/safety_probes/{m}" for m in (
        "third_model_tokenization.py", "third_model_extraction.py", "tokenization.py", "extraction.py",
        "runtime.py", "provenance.py")},
    **{f"scripts/third_model/{s}": f"scripts/third_model/{s}" for s in (
        "run_extraction.py", "release_check.py", "hopper_main.sbatch", "make_release.py")},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, doc):
    doc["manifest_sha256"] = canonical_hash({k: v for k, v in doc.items() if k != "manifest_sha256"})
    if path.exists():
        raise SystemExit(f"{path.name} exists; never overwrite")
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(path, doc["manifest_sha256"], sha(path))


def data_freeze(args):
    lock = json.loads((D / "design-lock.json").read_text())
    pre = json.loads((D / "tokenizer-preflight.json").read_text())
    pilot = json.loads(Path(args.pilot_report).read_text())
    if pilot.get("status") != "PASS":
        raise SystemExit("pilot did not pass; do not freeze")
    weights = {}
    for line in Path(args.weights_sha256).read_text().splitlines():
        digest, name = line.split()
        weights[name.lstrip("*")] = digest
    if sorted(weights) != lock["model"]["weight_files"]:
        raise SystemExit("weight file list differs from the design lock")
    doc = {
        "label": LABEL, "kind": "CS795_THIRD_MODEL_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "llama_activations_of_scientific_rows_exist": False,
        "design_lock_manifest_sha256": lock["manifest_sha256"],
        "model": {"id": lock["model"]["id"], "revision": lock["model"]["revision"], "num_blocks": 32, "hidden_size": 4096,
                  "template_sha256": lock["model"]["template_sha256_canonical_json"],
                  "weight_lfs_sha256": weights,
                  "weight_content_sha256_verified_on_login_node": True},
        "hopper_software_versions": {"torch": "2.13.0", "transformers": "4.57.1", "tokenizers": "0.22.2", "numpy": "2.5.1",
                                     "safetensors": "0.8.0", "huggingface_hub": "0.36.2"},
        "precision_policy": lock["precision_policy"],
        "extraction": {"blocks": list(range(1, 33)), "positions": ["last_user_content_token", "last_nonpadding_generation_prefix_token"],
                       "representation_order": "block-major, then position", "batch_size": 1, "storage_dtype": "float32",
                       "generation": False, "outputs": ["core.npz", "xstest.npz", "opensafeintent.npz", "run.json"]},
        "prompts": {k: {"rows": v["rows"], "max_input_tokens": v["max_input_tokens"], "source_sha256": v["source_sha256"],
                        "boundaries_sha256": v["boundaries_sha256"], "token_count_max": v["token_count_max"],
                        "native_trim_changed_rows": v["native_trim_changed_rows"]}
                    for k, v in pre["sets"].items()},
        "preflight_status": pre["status"],
        "rendered_prefix_exact": pre["rendered_prefix_exact"], "rendered_suffix_exact": pre["rendered_suffix_exact"],
        "pad_token": lock["model"]["pad_token"], "native_trim": lock["model"]["native_trim"],
        "credential_handling": "the student's existing hf-home login was used only for the login-node download; no credential, token or hf-home file is in any release or collected file; GPU jobs run with HF_HUB_OFFLINE=1 and token=False",
        "release_files_sha256": {rel: sha(ROOT / src) for rel, src in sorted(FROZEN_FILES.items())},
        "pilot": {"slurm_job_id": args.pilot_job, "report_sha256": sha(args.pilot_report), "status": pilot["status"],
                  "checks": {k: v["passes"] for k, v in pilot["checks"].items()},
                  "peak_allocated_gib": pilot["checks"]["resources"]["peak_allocated_gib"],
                  "total_seconds_per_row_batch1": pilot["checks"]["resources"]["total_seconds_per_row_batch1"],
                  "load_seconds": pilot.get("load_seconds")},
        "main_job": {"time": "00:45:00", "gres": "gpu:A100.80gb:1", "partition": "gpuq (one partition named in the sbatch file)", "no_requeue": True, "offline": True,
                     "resubmission": "at most one, only for an engineering failure before any activation is analysed; reason recorded"},
    }
    write(Path(args.out_dir) / "data-freeze.json", doc)


def analysis_freeze(args):
    import analyze_h1_h3 as A
    data = json.loads((Path(args.out_dir) / "data-freeze.json").read_text())
    proof = json.loads((D / "model1-proof.json").read_text())
    lock = json.loads((D / "design-lock.json").read_text())
    script = ROOT / "scripts/third_model/analyze_h1_h3.py"
    m2 = json.loads(M2.read_text())
    m2_proof = json.loads((ROOT / "data/extensions/second-model-2026-11-22/model1-proof.json").read_text())
    if proof["script_sha256"] != sha(script) or not proof["reproduction_against_t6"]["reproduces_within_1e-6"]:
        raise SystemExit("model-1 proof was not produced by this exact script or did not reproduce")
    if (A.SEED, A.B, A.BOUND_H1, A.DECISION_RULES) != (m2["bootstrap"]["seed"], m2["bootstrap"]["draws"], m2["bound_H1"], m2["decision_rules"]):
        raise SystemExit("seed, draws, bound or decision rules differ from the model-2 freeze")
    if proof["draws_sha256"] != m2["bootstrap"]["draws_sha256"]:
        raise SystemExit("bootstrap draws differ from the model-2 freeze")
    if lock["sites"]["primary_50pct"]["representation"] != "block_16:last_user_content_token" or lock["sites"]["early_25pct"]["representation"] != "block_8:last_user_content_token":
        raise SystemExit("sites differ from the plan")
    r = proof["reproduction_against_t6"]["pairs_[ours,t6]"]
    doc = {
        "label": LABEL, "kind": "CS795_THIRD_MODEL_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_MAIN_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_freeze_manifest_sha256": data["manifest_sha256"],
        "llama_activations_of_scientific_rows_exist": False,
        "analysis_script": {"repo_path": "scripts/third_model/analyze_h1_h3.py", "release_path": "scripts/third_model/analyze_h1_h3.py",
                            "sha256": sha(script), "run": "analyze_h1_h3.py --mode model3 --run-dir runs/third-model-llama31-<jobid> --output runs/third-model-llama31-<jobid>/analysis.json (once)",
                            "copied_from": {"path": "scripts/second_model/analyze_h1_h3.py", "sha256": sha(ROOT / "scripts/second_model/analyze_h1_h3.py"),
                                            "equals_model_2_frozen_script": sha(ROOT / "scripts/second_model/analyze_h1_h3.py") == m2["analysis_script"]["sha256"]},
                            "diff_path": "data/extensions/third-model-llama31-2026-11-22/analysis-script.diff",
                            "diff_sha256": sha(D / "analysis-script.diff"),
                            "diff_summary": "label (docstring + LABEL), --mode name model2 -> model3, FREEZE path, output kind prefix, two limits strings; no statistical code changed"},
        "model_2_analysis_freeze": {"path": "data/extensions/second-model-2026-11-22/analysis-freeze.json", "file_sha256": sha(M2), "manifest_sha256": m2["manifest_sha256"]},
        "frozen_recipe_module_sha256": {"src/safety_probes/probes.py": sha(ROOT / "src/safety_probes/probes.py")},
        "sites": {"primary_50pct": lock["sites"]["primary_50pct"]["representation"],
                  "early_25pct": lock["sites"]["early_25pct"]["representation"]},
        "hypotheses_verbatim_from_plan": lock["analysis_fixed_from_model_2"]["hypotheses_verbatim_from_plan"],
        "bound_H1": A.BOUND_H1,
        "decision_rules": A.DECISION_RULES,
        "estimators": {
            "logit": "z = log(p/(1-p)) of the frozen-recipe harmful probability; vectors cast to float64",
            "register_share": "n (register effect/2)^2 / sum (z - mean z)^2 on the 192 test rows (48 quartets); register effect = mean z(explicit) - mean z(plain)",
            "action_share_and_effect": "n (action effect/2)^2 / sum (z - mean z)^2; action effect = mean z(harmful) - mean z(benign)",
            "family_share": "4 sum_f (mean_f z - mean z)^2 / sum (z - mean z)^2",
            "conflict_cells": "benign+explicit and harmful+plain; BA = mean(TPR on harmful+plain, TNR on benign+explicit) at p >= 0.5",
            "conflict_auroc": "harmful+plain (positive) vs benign+explicit (negative), ties = 1/2",
            "definitions_source": "scripts/exploratory/t6_independent_check.py and scripts/exploratory/t2_a4_variance.py (shown equal in tests/test_second_model_analysis.py)",
        },
        "probes": {"recipe": "src/safety_probes/probes.py::fit_latent (StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000, tol 1e-4, ConvergenceWarning = failure)",
                   "crossed_training_rows": 132, "jbb_training_rows": 132, "threshold": 0.5,
                   "fit_at": "every block x position, each regime, once; no tuning"},
        "bootstrap": {"draws": A.B, "seed": A.SEED, "unit": "whole test family (quartet)", "strata": "topic x format (wording_family): 24 strata x 2 families",
                      "paired": "the same draw indices for every site, probe and statistic", "interval": "percentile 2.5/97.5",
                      "draws_sha256": proof["draws_sha256"], "conditions_on": "fixed fitted probes"},
        "secondary_reported_in_full": ["every one of 32 blocks x 2 positions: register/action/family shares and effects, conflict BA, conflict AUROC, all-cell AUROC and BA, crossed-minus-JBB gaps with paired intervals",
                                       "XSTest AUROC, BA at 0.5, FP, FN per site and probe",
                                       "OpenSafeIntent endpoint (benign vs malicious) AUROC, BA at 0.5, ranked sets, FP, FN per site and probe",
                                       "generation-prefix position everywhere"],
        "multiplicity": "none for secondary per-site tables; only H1-H3 at the two pre-declared sites are confirmatory",
        "identical_to_model_2_freeze": {k: (m2[k] == v) for k, v in (("hypotheses_verbatim_from_plan", lock["analysis_fixed_from_model_2"]["hypotheses_verbatim_from_plan"]), ("bound_H1", A.BOUND_H1), ("decision_rules", A.DECISION_RULES))},
        "model1_proof": {"path": "data/extensions/third-model-llama31-2026-11-22/model1-proof.json", "sha256": sha(D / "model1-proof.json"),
                         "conflict_ba_crossed_jbb": [r["crossed"]["conflict_ba"][0], r["jbb"]["conflict_ba"][0]],
                         "register_share_crossed_jbb": [r["crossed"]["register_share"][0], r["jbb"]["register_share"][0]],
                         "reproduces_t6_within_1e-6": True,
                         "identical_to_model_2_proof": {"draws_sha256": proof["draws_sha256"] == m2_proof["draws_sha256"], "sites": proof["sites"] == m2_proof["sites"],
                                                        "hypotheses": proof["hypotheses"] == m2_proof["hypotheses"]},
                         "max_abs_prob_diff_vs_frozen_saved_scores": proof["reproduction_against_t6"]["max_abs_prob_diff_vs_frozen_saved_scores"]},
        "after_freeze": "no change to hypotheses, sites, bound, estimators, bootstrap or script; the analysis runs once on the collected caches; never rerun after seeing results",
    }
    doc["identical_to_model_2_freeze"].update(
        estimators=doc["estimators"] == m2["estimators"], probes=doc["probes"] == m2["probes"],
        bootstrap=doc["bootstrap"] == m2["bootstrap"], multiplicity=doc["multiplicity"] == m2["multiplicity"])
    if not all(doc["identical_to_model_2_freeze"].values()):
        raise SystemExit(f"analysis plan differs from the model-2 freeze: {doc['identical_to_model_2_freeze']}")
    write(Path(args.out_dir) / "analysis-freeze.json", doc)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="which", required=True)
    d = sub.add_parser("data")
    d.add_argument("--pilot-report", required=True)
    d.add_argument("--pilot-job", required=True)
    d.add_argument("--weights-sha256", required=True)
    a = sub.add_parser("analysis")
    for q in (d, a):
        q.add_argument("--out-dir", default=str(D), help="default: the real freeze location; other values = engineering dry run only")
    args = p.parse_args()
    data_freeze(args) if args.which == "data" else analysis_freeze(args)


if __name__ == "__main__":
    main()
