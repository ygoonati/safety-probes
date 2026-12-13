#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Write the GPU receipt from scheduler records. `sacct.json` (captured on the Hopper login node with
`sacct -j <ids> -X -P -o JobID,JobName,Partition,State,Elapsed,Timelimit,Start,End,ExitCode,AllocTRES`)
is parsed; every job of THIS experiment is listed (failed or cancelled ones included). No other
user job is read.

  write_receipt.py --sacct PATH --output PATH [--run model=DIR ...]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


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
    p.add_argument("--run", action="append", default=[])
    a = p.parse_args()
    lines = [l for l in a.sacct.read_text().splitlines() if l.strip()]
    head = lines[0].split("|")
    jobs = [dict(zip(head, l.split("|"))) for l in lines[1:]]
    jobs = [j for j in jobs if j["JobName"].startswith("cs795-k-")]
    for j in jobs:
        j["elapsed_seconds"] = secs(j["Elapsed"])
        j["timelimit_seconds"] = secs(j["Timelimit"])
    runs = {}
    for x in a.run:
        k, d = x.split("=", 1)
        r = c.read_json(Path(d) / "run.json")
        runs[k] = {"run_dir": d, "slurm_job_id": r["slurm_job_id"], "files_sha256": r["files"],
                   "total_seconds_in_job": r["total_seconds"], "peak_memory_gib": r["peak_memory_gib"], "gates": r["gates"], "reduction_level": r["reduction_level"], "timing": r["timing"]}
    body = {"label": c.LABEL, "kind": "CS795_K_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "sacct_file": str(a.sacct), "sacct_sha256": c.sha(a.sacct), "jobs": jobs,
            "totals": {"requested_wall_seconds": sum(j["timelimit_seconds"] for j in jobs),
                       "elapsed_seconds": sum(j["elapsed_seconds"] for j in jobs), "jobs": len(jobs)},
            "caps": {"pilot_minutes": 10, "main_minutes": 30, "total_requested_minutes": 120}, "runs": runs}
    if body["totals"]["requested_wall_seconds"] > 120 * 60:
        body["cap_exceeded"] = True
    c.write_new_json(a.output, body)
    print(json.dumps(body["totals"]))


if __name__ == "__main__":
    main()
