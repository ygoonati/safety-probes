#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

  --stage data     : after all three pilots PASS (pilot-<model>.json copied into the design dir), write
                     data-freeze.json (DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS). Stops when the pilots'
                     elapsed time plus the projected main jobs would exceed the 40-minute GPU cap.
  --stage analysis : after the data freeze and after both analysis-choices files exist, write
                     analysis-freeze.json (ANALYSIS_FROZEN_BEFORE_MAIN_JOBS): predictions verbatim, the
                     choices files' SHA-256 and the analysis scripts' SHA-256.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D
CHOICES = {"P2": "runs/exploratory-2026-11-29/p2-pooled-frozen-split/analysis-choices.json",
           "X2": "runs/exploratory-2026-11-29/x2-external-false-alarms/analysis-choices.json"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("data", "analysis"), required=True)
    p.add_argument("--pilot-elapsed-seconds", type=int, help="data stage: sum of the three pilots' Elapsed from sacct")
    a = p.parse_args()
    doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_P2X2_OUTPUT")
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
        body = {"label": c.LABEL, "kind": "CS795_P2X2_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())},
                "hopper_software_versions": next(iter(pilots.values()))["software"],
                "models": {k: {"id": g.MODELS[k]["id"], "revision": g.MODELS[k]["revision"], "pilot": pilots[k]} for k in c.MODEL_ORDER},
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "gpu_budget": {"pilot_elapsed_seconds_sacct": a.pilot_elapsed_seconds, "projected_main_seconds_total": projected,
                               "cap_seconds": cap},
                "plan_doc_sha256_now": c.sha(ROOT / c.PLAN_DOC), "plan_doc_unchanged_since_lock": c.sha(ROOT / c.PLAN_DOC) == lock["plan_doc"]["sha256"],
                "pilot_sacct": {"path": f"{c.D}/sacct-pilots.txt", "sha256": c.sha(DD / "sacct-pilots.txt"),
                                "partitions_actually_used": {l.split("|")[0]: l.split("|")[2] for l in (DD / "sacct-pilots.txt").read_text().splitlines()[1:] if l.strip()}},
                "partition_deviation": ("the batch files name partition gpuq; with the student's approval ('Yes, add contrib-gpuq', plan doc 'Queue note (November 30)') "
                                        "the coordinator moved the pending rerun pilots 4182050-4182052 to contrib-gpuq with scontrol update (same account, QOS and A100 80GB); "
                                        "the main jobs are submitted with --partition=contrib-gpuq on the sbatch command line; the batch files are unchanged"),
                "main_job": {"wall_limit_minutes": 20, "partition": "contrib-gpuq (sbatch command line; batch file says gpuq)", "one_job_per_model": True,
                             "outputs": ["gate.json", "features.npz", "run.json"]}}
        c.write_new_json(DD / "data-freeze.json", c.with_digest(body))
        print(c.read_json(DD / "data-freeze.json")["manifest_sha256"])
        return
    data = c.check_digest(c.read_json(DD / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    from make_release import ANALYSIS_SCRIPTS
    choices = {}
    for k, rel in CHOICES.items():
        ch = c.read_json(ROOT / rel)
        for pk, line in ch["predictions_verbatim"].items():
            if preds[pk] != line:
                raise SystemExit(f"{k}: prediction {pk} not verbatim")
        choices[k] = {"path": rel, "sha256": c.sha(ROOT / rel)}
    scripts = {s: c.sha(ROOT / s) for s in ANALYSIS_SCRIPTS}
    for s, h in scripts.items():
        if data["release_files_sha256"].get(s) != h:
            raise SystemExit(f"analysis script changed after the data freeze: {s}")
    body = {"label": c.LABEL, "kind": "CS795_P2X2_ANALYSIS_FREEZE", "stage": "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", "created_at_utc": now,
            "data_freeze_manifest_sha256": data["manifest_sha256"], "design_lock_manifest_sha256": lock["manifest_sha256"],
            "predictions_verbatim_from_plan_doc": preds, "analysis_choices": choices, "analysis_scripts_sha256": scripts,
            "analysis_runs": "once, locally on CPU, after all three main jobs are collected; a model whose job fails is reported as not run, never imputed",
            "seed": c.SEED}
    c.write_new_json(DD / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(DD / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
