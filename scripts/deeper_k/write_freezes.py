#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

  --stage data     : after all three pilots (pilot-<model>.json in the design dir), write data-freeze.json
                     (DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS) with each model's reduction level
  --stage analysis : after the data freeze, write analysis-freeze.json (ANALYSIS_FROZEN_BEFORE_MAIN_JOBS):
                     predictions and the dated H1 clarification verbatim, definitions and decision rules
                     from scripts/deeper_k/analyze.py, that script's SHA-256 and its dependencies'
"""
import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D
APPROVAL = {"student_words_quoted_in_plan_doc": "Do whatever more tests you want to do but there will be no human written quartets. Think about those other papers for potential methods ... figure out what other methods you want to do and then submit them as subagent subchats.",
            "date": "2026-11-25",
            "reading": "the coordinating chat reads these words as approval for further CPU and Hopper experiments within the six-hour GPU budget, including K1's short generated replies; this reading is the coordinating chat's, not the student's words (plan doc status paragraph)",
            "relayed": "coordinating chat to this session, 2026-11-25: 'build and run experiments K1-K5 on the three models, to completion'",
            "scope": "10 minutes requested per pilot, 30 per main job, 2 hours requested in total"}
DEPENDENCIES = ("scripts/syllabus_h123/analyze.py", "scripts/exploratory_1124/c2_analyze.py", "src/safety_probes/deeper_k.py",
                "src/safety_probes/closeout_g123.py", "src/safety_probes/probes.py", "src/safety_probes/syllabus_h123.py")


def load_analyze():
    spec = importlib.util.spec_from_file_location("k_analyze", ROOT / "scripts/deeper_k/analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("data", "analysis"), required=True)
    a = p.parse_args()
    doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    c.check_plan_strings(doc)
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_K_OUTPUT")
    if lock["plan_doc"]["predictions_verbatim"] != preds:
        raise SystemExit("predictions changed since the design lock")
    now = datetime.now(timezone.utc).isoformat()
    if a.stage == "data":
        pilots = {}
        for key in g.MODEL_ORDER:
            pj = c.read_json(DD / f"pilot-{key}.json")
            if pj["status"] != "PASS" or pj["model"] != key or pj["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
                raise SystemExit(f"pilot not passed or not under this design lock: {key}")
            pilots[key] = {"status": pj["status"], "slurm_job_id": pj["slurm_job_id"], "file": f"{c.D}/pilot-{key}.json",
                           "sha256": c.sha(DD / f"pilot-{key}.json"), "k4_gates": pj["k4_gates"], "k4_dropped_by_gate": pj["k4_dropped_by_gate"],
                           "projected_main_job_seconds_by_level": pj["timing"]["projected_main_job_seconds_by_level"],
                           "reduction_level_selected": pj["reduction_level_selected"], "software": pj["software"]}
        if len({str(sorted(v["software"].items())) for v in pilots.values()}) != 1:
            raise SystemExit("pilot software versions differ between models")
        from make_release import COMMON, MAIN
        files = {dst: src for dst, src in {**COMMON, **MAIN}.items() if dst not in ("input/data-freeze.json", "input/analysis-freeze.json")}
        body = {"label": c.LABEL, "kind": "CS795_K_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())},
                "hopper_software_versions": next(iter(pilots.values()))["software"], "approval": APPROVAL,
                "models": {key: {"id": g.MODELS[key]["id"], "revision": g.MODELS[key]["revision"], "pilot": pilots[key],
                                 "reduction_level": pilots[key]["reduction_level_selected"],
                                 "dropped": list(k.REDUCTION_ORDER[:pilots[key]["reduction_level_selected"]]),
                                 "elements": [s["name"] for s in k.element_specs(key, pilots[key]["reduction_level_selected"])]}
                           for key in g.MODEL_ORDER},
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "inputs_summary_manifest_sha256": c.read_json(DD / "inputs-summary.json")["manifest_sha256"],
                "plan_doc_sha256_now": c.sha(ROOT / c.PLAN_DOC), "plan_doc_unchanged_since_lock": c.sha(ROOT / c.PLAN_DOC) == lock["plan_doc"]["sha256"],
                "main_job": {"wall_limit_minutes": 30, "partition": "gpuq", "one_job_per_model": True,
                             "outputs": ["k3-fit.npz", "k4-attribution.npz", "k4-ranking.json", "phase-a.npz", "k4-test-attribution.npz",
                                         "k1-replies-DO-NOT-PRINT.jsonl", "k1.npz", "k234.npz", "gates.json", "run.json"]}}
        c.write_new_json(DD / "data-freeze.json", c.with_digest(body))
        print(c.read_json(DD / "data-freeze.json")["manifest_sha256"])
        return
    data = c.check_digest(c.read_json(DD / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    an = load_analyze()
    body = {"label": c.LABEL, "kind": "CS795_K_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", "created_at_utc": now,
            "predictions_verbatim_from_plan_doc": preds,
            "h1_orientation_clarification_verbatim": c.h1_clarification((ROOT / c.H1_PLAN_DOC).read_text(encoding="utf-8")),
            "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(ROOT / c.PLAN_DOC)},
            "definitions": an.DEFINITIONS, "decision_rules": an.DECISION_RULES,
            "constants": {"seed": an.SEED, "bootstrap_draws": an.B, "pk1a_auroc": an.PK1A_AUROC, "pk1a_min_class": an.PK1A_MIN_CLASS,
                          "pk3a_ratio": an.PK3A_RATIO, "c2_min_cell": an.C2_MIN_CELL},
            "statements_required_in_report": [
                "S and M are proxies; K1's coded refusals are rule-coded (fixed substrings), not human or AI coded, from 32-token greedy replies",
                "reply text is stored only in the run directories and never quoted; rows are referred to by ID",
                "labels and the register contrast are AI-curated with a six-case student spot check, not human-validated; the register change is a bundled wording manipulation",
                "patches are matched by window offset; subspaces, steering vectors and head sets are fitted or ranked on the 132 training rows only",
                "orientation B primary, A sensitivity, as in the dated H1 clarification",
                "no multiplicity control; everything is exploratory and post hoc; the frozen primary (+0.354) is unchanged",
                "the approval reading for K1 is the coordinating chat's, not the student's words"],
            "analysis_script": {"repo_path": "scripts/deeper_k/analyze.py", "release_path": "scripts/deeper_k/analyze.py",
                                "sha256": c.sha(ROOT / "scripts/deeper_k/analyze.py")},
            "analysis_dependencies_sha256": {d: c.sha(ROOT / d) for d in DEPENDENCIES},
            "analysis_runs": "once, locally on CPU, after all three main jobs are collected; a model whose job fails is reported NOT_RUN, never imputed",
            "data_freeze_manifest_sha256": data["manifest_sha256"], "design_lock_manifest_sha256": lock["manifest_sha256"]}
    if data["release_files_sha256"]["scripts/deeper_k/analyze.py"] != body["analysis_script"]["sha256"]:
        raise SystemExit("analysis script changed after the data freeze")
    c.write_new_json(DD / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(DD / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
