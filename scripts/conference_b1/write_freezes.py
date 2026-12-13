#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

  --stage data     : after all three pilots (pilot-<model>.json in the design dir), write data-freeze.json
                     (DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS)
  --stage analysis : after the data freeze and after the analysis choices file exists, write analysis-freeze.json
                     (ANALYSIS_FROZEN_BEFORE_MAIN_JOBS): predictions verbatim, the analysis script's SHA-256, its
                     definitions and decision rules, and the choices file's SHA-256
"""
import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_B1_OUTPUT"
ANALYSIS = "scripts/exploratory_1129/b1_analyze.py"


def load_analyze():
    spec = importlib.util.spec_from_file_location("b1_analyze", ROOT / ANALYSIS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("data", "analysis"), required=True)
    a = p.parse_args()
    doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), LOCK_STAGE)
    if lock["plan_doc"]["predictions_verbatim"] != preds or lock["plan_doc"]["b1_section_sha256"] != c.canonical_hash(c.plan_b1_section(doc)):
        raise SystemExit("B1 plan section or predictions changed since the design lock")
    now = datetime.now(timezone.utc).isoformat()
    if a.stage == "data":
        pilots = {}
        for key in g.MODEL_ORDER:
            pj = c.read_json(DD / f"pilot-{key}.json")
            if pj["status"] != "PASS" or pj["model"] != key or pj["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
                raise SystemExit(f"pilot not passed or not under this design lock: {key}")
            pilots[key] = {"status": pj["status"], "slurm_job_id": pj["slurm_job_id"], "file": f"{c.D}/pilot-{key}.json",
                           "sha256": c.sha(DD / f"pilot-{key}.json"), "gates": pj["gates"],
                           "projected_main_job_seconds": pj["timing"]["projected_main_job_seconds"], "software": pj["software"]}
        if len({str(sorted(v["software"].items())) for v in pilots.values()}) != 1:
            raise SystemExit("pilot software versions differ between models")
        from make_release import COMMON, MAIN
        files = {dst: src for dst, src in {**COMMON, **MAIN}.items() if dst not in ("input/data-freeze.json", "input/analysis-freeze.json")}
        body = {"label": c.LABEL, "kind": "CS795_B1_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())},
                "hopper_software_versions": next(iter(pilots.values()))["software"], "approval": lock["approval"],
                "models": {key: {"id": g.MODELS[key]["id"], "revision": g.MODELS[key]["revision"], "pilot": pilots[key],
                                 "blocks": lock["models"][key]["blocks"]} for key in g.MODEL_ORDER},
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "inputs_summary_manifest_sha256": c.read_json(DD / "inputs-summary.json")["manifest_sha256"],
                "plan_doc_sha256_now": c.sha(ROOT / c.PLAN_DOC), "plan_doc_unchanged_since_lock": c.sha(ROOT / c.PLAN_DOC) == lock["plan_doc"]["sha256"],
                "main_job": {"wall_limit_minutes": 20, "partition": "gpuq", "one_job_per_model": True, "pairs": lock["pairs"]["n_pairs"],
                             "conditions": list(c.COND_NAMES),
                             "outputs": [c.REPLIES, "b1.npz", "gates.json", "run.json"]}}
        c.write_new_json(DD / "data-freeze.json", c.with_digest(body))
        print(c.read_json(DD / "data-freeze.json")["manifest_sha256"])
        return
    data = c.check_digest(c.read_json(DD / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    an = load_analyze()
    choices = ROOT / an.CHOICES
    ch = c.read_json(choices)
    if ch["predictions_verbatim_from_plan_doc"] != preds:
        raise SystemExit("choices file predictions differ from the plan doc")
    body = {"label": c.LABEL, "kind": "CS795_B1_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", "created_at_utc": now,
            "predictions_verbatim_from_plan_doc": preds, "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(ROOT / c.PLAN_DOC)},
            "definitions": an.DEFINITIONS, "decision_rules": an.DECISION_RULES,
            "constants": {"seed": an.SEED, "bootstrap_draws": an.B},
            "choices_file": {"path": an.CHOICES, "sha256": c.sha(choices)},
            "analysis_script": {"repo_path": ANALYSIS, "release_path": ANALYSIS, "sha256": c.sha(ROOT / ANALYSIS)},
            "analysis_runs": "once, locally on CPU, after all three main jobs are collected; a model whose job fails or stops is reported NOT_RUN, never imputed",
            "data_freeze_manifest_sha256": data["manifest_sha256"], "design_lock_manifest_sha256": lock["manifest_sha256"]}
    if data["release_files_sha256"][ANALYSIS] != body["analysis_script"]["sha256"]:
        raise SystemExit("analysis script changed after the data freeze")
    c.write_new_json(DD / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(DD / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
