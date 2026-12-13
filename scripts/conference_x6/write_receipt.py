#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result.

Write the receipt after the one X6 job: scheduler accounting of every job of THIS track (names starting cs795-x6-;
failed, timed-out or cancelled ones included), SHA-256 of the inputs, the code and every collected output, and the
GPU cap check (one job, 1,500 s). `sacct.txt` is captured on the Hopper login node with
`sacct -j <id> -X -P -o JobID,JobName,Partition,State,Elapsed,Timelimit,Start,End,ExitCode,AllocTRES`.
A job with no output (timeout or gate failure) is recorded with --not-run; the model is then NOT_RUN.

  write_receipt.py --sacct PATH --output PATH (--run DIR | --not-run REASON)
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_common as c  # noqa: E402


def secs(t):
    d = 0
    if "-" in t:
        dd, t = t.split("-", 1)
        d = int(dd)
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return d * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sacct", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", type=Path)
    g.add_argument("--not-run")
    a = p.parse_args()
    root = c.ROOT
    lines = [l for l in a.sacct.read_text().splitlines() if l.strip()]
    head = lines[0].split("|")
    jobs = [dict(zip(head, l.split("|"))) for l in lines[1:]]
    jobs = [j for j in jobs if j["JobName"].startswith("cs795-x6-")]
    for j in jobs:
        j["elapsed_seconds"] = secs(j["Elapsed"])
        j["timelimit_seconds"] = secs(j["Timelimit"])
    run = None
    if a.run:
        d = a.run.resolve()
        r = c.read_json(d / "run.json")
        files = {f: c.sha(d / f) for f in sorted(q.name for q in d.iterdir() if q.is_file())}
        for f, h in r["files"].items():
            if files.get(f) != h:
                raise SystemExit(f"collected {f} differs from its run.json")
        run = {"run_dir": str(d.relative_to(root)) if root in d.parents else str(d), "slurm_job_id": r["slurm_job_id"],
               "files_sha256": files, "total_seconds_in_job": r["total_seconds"], "load_seconds": r["load_seconds"],
               "forward_seconds_by_set": r["forward_seconds_by_set"], "peak_memory_gib": r["peak_memory_gib"],
               "load_peak_memory_gib": r.get("load_peak_memory_gib"), "gate": r["gate_status"], "rows": r["rows"]}
    dd = root / c.D
    inputs = {n: c.sha(dd / n) for n in sorted(q.name for q in dd.iterdir() if q.is_file() and q.name not in ("receipt.json", "sacct.txt"))}
    code = {str(q.relative_to(root)): c.sha(q) for q in sorted((root / "scripts/conference_x6").glob("*")) if q.is_file()}
    lock = c.read_json(dd / "design-lock.json")
    elapsed = sum(j["elapsed_seconds"] for j in jobs)
    body = {"label": c.LABEL, "kind": "CS795_X6_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "design_lock_manifest_sha256": lock["manifest_sha256"], "sacct_file": str(a.sacct), "sacct_sha256": c.sha(a.sacct),
            "jobs": jobs, "totals": {"requested_wall_seconds": sum(j["timelimit_seconds"] for j in jobs), "elapsed_seconds": elapsed, "jobs": len(jobs)},
            "caps": c.LIMITS, "cap_exceeded": elapsed > c.LIMITS["gpu_elapsed_cap_seconds_total"] or len(jobs) > c.LIMITS["jobs"],
            "inputs_sha256": inputs, "code_sha256": code,
            "code_changed_after_design_lock": sorted(k for k, v in lock["code_sha256"].items() if k.startswith("scripts/conference_x6/")
                                                    and code.get(k) != v),
            "run": run, "not_run_reason": a.not_run,
            "status": f"COMPLETE: {c.MODELS[c.MODEL_KEY]['id']} extracted, gate PASS" if run and run["gate"] == "PASS"
            else f"NOT_RUN: {a.not_run or 'gate not PASS'}"}
    c.write_new_json(a.output, body)
    print(json.dumps({"status": body["status"], **body["totals"], "cap_exceeded": body["cap_exceeded"]}))


if __name__ == "__main__":
    main()
