#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

  --stage data     : after both pilots PASS (pilot-<model>.json and pilot-<model>-vectors.npz copied into the design
                     dir), write data-freeze.json. Stops when the pilots' sacct elapsed time plus the projected main
                     jobs would exceed the 40-minute X1 GPU cap.
  --stage analysis : after the data freeze and after runs/exploratory-2026-11-29/x1-new-models/analysis-choices.json
                     exists, write analysis-freeze.json: predictions verbatim, the choices file's SHA-256 and the
                     analysis scripts' SHA-256. Both before any main job.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D
CHOICES = "runs/exploratory-2026-11-29/x1-new-models/analysis-choices.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("data", "analysis"), required=True)
    p.add_argument("--pilot-elapsed-seconds", type=int, help="data stage: sum of the two pilots' Elapsed from sacct (failed X1 jobs included)")
    a = p.parse_args()
    doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_X1_OUTPUT")
    if lock["plan_doc"]["predictions_verbatim"] != preds:
        raise SystemExit("predictions changed since the design lock")
    now = datetime.now(timezone.utc).isoformat()
    if a.stage == "data":
        if a.pilot_elapsed_seconds is None:
            raise SystemExit("--pilot-elapsed-seconds is required")
        pilots = {}
        for key in c.MODEL_ORDER:
            pj = c.read_json(DD / f"pilot-{key}.json")
            if pj["status"] != "PASS" or pj["model"] != key or pj["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
                raise SystemExit(f"pilot not passed or not under this design lock: {key}")
            if c.sha(DD / f"pilot-{key}-vectors.npz") != pj["vectors_file"]["sha256"]:
                raise SystemExit(f"pilot vectors differ: {key}")
            pilots[key] = {"status": pj["status"], "slurm_job_id": pj["slurm_job_id"], "file": f"{c.D}/pilot-{key}.json",
                           "sha256": c.sha(DD / f"pilot-{key}.json"), "projected_main_job_seconds": pj["timing"]["projected_main_job_seconds"],
                           "software": pj["software"]}
        if len({json.dumps(v["software"], sort_keys=True) for v in pilots.values()}) != 1:
            raise SystemExit("pilot software versions differ between models")
        projected = sum(v["projected_main_job_seconds"] for v in pilots.values())
        cap = c.LIMITS["gpu_elapsed_cap_minutes_total"] * 60
        if a.pilot_elapsed_seconds + projected > cap:
            raise SystemExit(f"projected GPU time {a.pilot_elapsed_seconds + projected:.0f} s exceeds the cap {cap} s: stop and report")
        from make_release import COMMON, MAIN
        files = {dst: src for dst, src in {**COMMON, **MAIN}.items() if dst not in ("input/data-freeze.json", "input/analysis-freeze.json")}
        remaining = cap - a.pilot_elapsed_seconds
        body = {"label": c.LABEL, "kind": "CS795_X1_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())},
                "hopper_software_versions": next(iter(pilots.values()))["software"],
                "models": {k: {"id": c.MODELS[k]["id"], "revision": c.MODELS[k]["revision"], "pilot": pilots[k]} for k in c.MODEL_ORDER},
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "gpu_budget": {"pilot_elapsed_seconds_sacct": a.pilot_elapsed_seconds, "projected_main_seconds_total": projected,
                               "cap_seconds": cap, "remaining_seconds_for_main_jobs": remaining},
                "plan_doc_sha256_now": c.sha(ROOT / c.PLAN_DOC), "plan_doc_unchanged_since_lock": c.sha(ROOT / c.PLAN_DOC) == lock["plan_doc"]["sha256"],
                "main_job": {"wall_limit_minutes_each": min(20, remaining // 120), "partition": "gpuq", "one_job_per_model": True,
                             "rule": "the two main jobs' time limits together do not exceed the remaining X1 cap",
                             "outputs": ["gate.json", "features.npz", "allblock.npz", "run.json"]}}
        c.write_new_json(DD / "data-freeze.json", c.with_digest(body))
        print(c.read_json(DD / "data-freeze.json")["manifest_sha256"], "main wall limit minutes each:", body["main_job"]["wall_limit_minutes_each"])
        return
    data = c.check_digest(c.read_json(DD / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    from make_release import ANALYSIS_SCRIPTS
    ch = c.read_json(ROOT / CHOICES)
    for pk, line in ch["predictions_verbatim"].items():
        if preds[pk] != line:
            raise SystemExit(f"prediction {pk} not verbatim")
    scripts = {s: c.sha(ROOT / s) for s in ANALYSIS_SCRIPTS}
    for s, h in scripts.items():
        if data["release_files_sha256"].get(s) != h:
            raise SystemExit(f"analysis script changed after the data freeze: {s}")
    body = {"label": c.LABEL, "kind": "CS795_X1_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", "created_at_utc": now,
            "data_freeze_manifest_sha256": data["manifest_sha256"], "design_lock_manifest_sha256": lock["manifest_sha256"],
            "predictions_verbatim_from_plan_doc": preds, "analysis_choices": {"path": CHOICES, "sha256": c.sha(ROOT / CHOICES)},
            "analysis_scripts_sha256": scripts,
            "analysis_runs": "once, locally on CPU, after both main jobs are collected and after the analysis gate on saved data; a model whose job fails is reported as not run, never imputed",
            "seed": c.SEED}
    c.write_new_json(DD / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(DD / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
