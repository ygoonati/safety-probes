#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Write the B1 receipt: scheduler records of every cs795-b1-* job (sacct captured on the Hopper login node with
`sacct -j <ids> -X -P -o JobID,JobName,Partition,State,Elapsed,Timelimit,Start,End,ExitCode,AllocTRES`; only
this track's job ids are queried), the 25-minute elapsed cap, and SHA-256 of inputs, code and collected outputs.

  write_receipt.py --sacct PATH --output PATH --release DIR [--release DIR] [--run model=DIR ...]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

CAP_SECONDS = 25 * 60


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
    p.add_argument("--release", action="append", default=[], help="local copy of a release directory (manifest read)")
    p.add_argument("--run", action="append", default=[])
    a = p.parse_args()
    lines = [l for l in a.sacct.read_text().splitlines() if l.strip()]
    head = lines[0].split("|")
    jobs = [dict(zip(head, l.split("|"))) for l in lines[1:]]
    jobs = [j for j in jobs if j["JobName"].startswith("cs795-b1-")]
    for j in jobs:
        j["elapsed_seconds"] = secs(j["Elapsed"])
        j["timelimit_seconds"] = secs(j["Timelimit"])
    runs = {}
    for x in a.run:
        key, d = x.split("=", 1)
        d = Path(d)
        r = c.read_json(d / "run.json")
        present = {q.name: c.sha(q) for q in sorted(d.iterdir()) if q.is_file()}
        runs[key] = {"run_dir": str(d.relative_to(c.ROOT)) if d.is_absolute() else str(d), "slurm_job_id": r["slurm_job_id"],
                     "files_sha256_from_run_json": r["files"], "files_sha256_collected": present,
                     "collected_matches_run_json": all(present.get(n) == h for n, h in r["files"].items()),
                     "total_seconds_in_job": r["total_seconds"], "peak_memory_gib": r["peak_memory_gib"], "gates": r["gates"], "timing": r["timing"]}
    releases = {}
    for rd in a.release:
        man = c.read_json(Path(rd) / "release-manifest.json")
        releases[Path(rd).name] = {"kind": man["kind"], "manifest_sha256": man["manifest_sha256"], "files_sha256": man["files"]}
    dd = c.ROOT / c.D
    inputs = {n: c.sha(dd / n) for n in sorted(x.name for x in dd.iterdir() if x.is_file() and x.name not in ("receipt.json", "sacct.txt"))}
    body = {"label": c.LABEL, "kind": "CS795_B1_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "sacct_file": str(a.sacct), "sacct_sha256": c.sha(a.sacct), "jobs": jobs,
            "totals": {"requested_wall_seconds": sum(j["timelimit_seconds"] for j in jobs),
                       "elapsed_seconds": sum(j["elapsed_seconds"] for j in jobs), "jobs": len(jobs)},
            "caps": {"job_wall_minutes_max": 20, "elapsed_minutes_total_max": 25},
            "cap_exceeded": sum(j["elapsed_seconds"] for j in jobs) > CAP_SECONDS,
            "design_dir_files_sha256": inputs, "releases": releases, "runs": runs}
    c.write_new_json(a.output, body)
    print(json.dumps(body["totals"]))


if __name__ == "__main__":
    main()
