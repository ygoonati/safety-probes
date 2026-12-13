#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X5 extraction (forward passes only); does not replace any frozen result.

Write the receipt: scheduler accounting of every job of THIS track (names starting cs795-x5-; failed or cancelled
ones included), SHA-256 of the inputs, the code and every collected output. `sacct.txt` is captured on the Hopper
login node with
`sacct -j <ids> -X -P -o JobID,JobName,Partition,State,Elapsed,Timelimit,Start,End,ExitCode,AllocTRES`.

  write_receipt.py --sacct PATH --output PATH --run model=DIR [...]
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5_common as c  # noqa: E402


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
    p.add_argument("--not-run", action="append", default=[], help="model=reason (added after the design lock: records a model with no output)")
    a = p.parse_args()
    root = c.ROOT
    lines = [l for l in a.sacct.read_text().splitlines() if l.strip()]
    head = lines[0].split("|")
    jobs = [dict(zip(head, l.split("|"))) for l in lines[1:]]
    jobs = [j for j in jobs if j["JobName"].startswith("cs795-x5-")]
    for j in jobs:
        j["elapsed_seconds"] = secs(j["Elapsed"])
        j["timelimit_seconds"] = secs(j["Timelimit"])
    runs = {}
    for x in a.run:
        k, d = x.split("=", 1)
        d = Path(d).resolve()
        r = c.read_json(d / "run.json")
        files = {f: c.sha(d / f) for f in sorted(q.name for q in d.iterdir() if q.is_file())}
        for f, h in r["files"].items():
            if files.get(f) != h:
                raise SystemExit(f"{k}: collected {f} differs from its run.json")
        runs[k] = {"run_dir": str(d.relative_to(root)) if root in d.parents else str(d),
                   "slurm_job_id": r["slurm_job_id"], "files_sha256": files, "total_seconds_in_job": r["total_seconds"],
                   "peak_memory_gib": r["peak_memory_gib"], "gate": r["gate_status"], "rows": r["rows"]}
    dd = root / c.D
    inputs = {n: c.sha(dd / n) for n in sorted(q.name for q in dd.iterdir() if q.is_file() and q.name not in ("receipt.json", "sacct.txt"))}
    code = {str(q.relative_to(root)): c.sha(q) for q in sorted((root / "scripts/conference_x5").glob("*")) if q.is_file()}
    body = {"label": c.LABEL, "kind": "CS795_X5_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "sacct_file": str(a.sacct), "sacct_sha256": c.sha(a.sacct), "jobs": jobs,
            "totals": {"requested_wall_seconds": sum(j["timelimit_seconds"] for j in jobs),
                       "elapsed_seconds": sum(j["elapsed_seconds"] for j in jobs), "jobs": len(jobs)},
            "caps": c.LIMITS, "cap_exceeded": sum(j["elapsed_seconds"] for j in jobs) > c.LIMITS["gpu_elapsed_cap_seconds_total"],
            "inputs_sha256": inputs, "code_sha256": code, "runs": runs}
    not_run = dict(x.split("=", 1) for x in a.not_run)
    missing = [m for m in c.MODEL_ORDER if m not in runs]
    if sorted(missing) != sorted(not_run):
        raise SystemExit(f"models without a run must be listed with --not-run: {missing}")
    body["not_run"] = not_run
    rel = "scripts/conference_x5/write_receipt.py"
    locked = c.read_json(dd / "design-lock.json")["code_sha256"].get(rel)
    body["receipt_script"] = {"path": rel, "sha256_at_design_lock": locked, "sha256_now": c.sha(root / rel),
                              "changed_after_design_lock": locked != c.sha(root / rel),
                              "change": "added --not-run and the status line, to record models with no output; nothing else changed"}
    body["status"] = ("COMPLETE: all five models extracted" if not missing else
                      f"INCOMPLETE: {len(runs)} of {len(c.MODEL_ORDER)} models extracted; NOT_RUN: " + ", ".join(missing))
    c.write_new_json(a.output, body)
    print(json.dumps({"status": body["status"], **body["totals"]}))


if __name__ == "__main__":
    main()
