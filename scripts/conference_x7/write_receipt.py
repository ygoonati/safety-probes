#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on
up to six models; does not replace any frozen result.

Two uses.
  Wave check (before each wave): wave_allowed per the plan's rule from the sacct accounting of the X7 jobs so far.
      write_receipt.py --wave-check N --sacct PATH          (N = 1, 2 or 3; prints ALLOWED or NOT_ALLOWED, exit 0 / 4)
      (wave 1 with no jobs yet: --sacct may be omitted)
  Receipt (after the last job): scheduler accounting of every job of THIS track (names starting cs795-x7-; failed,
      timed-out or cancelled ones included), SHA-256 of the inputs, the code and every collected output, the ceiling of
      1,800 s and whether it was exceeded, the wave rule per wave, and the models not run.
      write_receipt.py --sacct PATH --output PATH --run model=DIR [...] --not-run model=reason [...]
`sacct.txt` is captured on the Hopper login node with
`sacct -j <ids> -X -P -o JobID,JobName,Partition,State,Elapsed,Timelimit,Start,End,ExitCode,AllocTRES`.
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_common as c  # noqa: E402


def secs(t):
    d = 0
    if "-" in t:
        dd, t = t.split("-", 1)
        d = int(dd)
    parts = [int(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return d * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def read_jobs(path):
    if path is None:
        return []
    lines = [l for l in Path(path).read_text().splitlines() if l.strip()]
    head = lines[0].split("|")
    jobs = [dict(zip(head, l.split("|"))) for l in lines[1:]]
    jobs = [j for j in jobs if j["JobName"].startswith("cs795-x7-")]
    for j in jobs:
        j["elapsed_seconds"] = secs(j["Elapsed"])
        j["timelimit_seconds"] = secs(j["Timelimit"])
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sacct", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--wave-check", type=int, choices=(1, 2, 3))
    p.add_argument("--run", action="append", default=[], help="model=DIR")
    p.add_argument("--not-run", action="append", default=[], help="model=reason")
    a = p.parse_args()
    jobs = read_jobs(a.sacct)
    used = sum(j["elapsed_seconds"] for j in jobs)
    if a.wave_check:
        ok, need = c.wave_allowed(used, a.wave_check - 1)
        print(json.dumps({"wave": a.wave_check, "models": list(c.WAVES[a.wave_check - 1]), "used_seconds": used,
                          "wave_time_limits_seconds": need, "ceiling_seconds": c.CEILING_SECONDS,
                          "decision": "ALLOWED" if ok else "NOT_ALLOWED"}))
        return 0 if ok else 4
    if a.sacct is None or a.output is None:
        raise SystemExit("--sacct and --output are required for the receipt")
    root = c.ROOT
    runs = {}
    for x in a.run:
        k, d = x.split("=", 1)
        d = Path(d).resolve()
        r = c.read_json(d / "run.json")
        if r["model"] != k:
            raise SystemExit(f"{k}: run.json is for {r['model']}")
        files = {f: c.sha(d / f) for f in sorted(q.name for q in d.iterdir() if q.is_file())}
        for f, h in r["files"].items():
            if files.get(f) != h:
                raise SystemExit(f"{k}: collected {f} differs from its run.json")
        runs[k] = {"run_dir": str(d.relative_to(root)) if root in d.parents else str(d), "slurm_job_id": r["slurm_job_id"],
                   "files_sha256": files, "total_seconds_in_job": r["total_seconds"], "load_seconds": r["load_seconds"],
                   "forward_seconds_by_set": r["forward_seconds_by_set"], "peak_memory_gib": r["peak_memory_gib"],
                   "load_peak_memory_gib": r.get("load_peak_memory_gib"), "gate": r["gate_status"], "rows": r["rows"]}
    not_run = dict(x.split("=", 1) for x in a.not_run)
    missing = [m for m in c.MODEL_ORDER if m not in runs]
    if sorted(missing) != sorted(not_run) or set(runs) & set(not_run):
        raise SystemExit(f"every model without a run (and only those) must be listed with --not-run: {missing}")
    dd = root / c.D
    inputs = {n: c.sha(dd / n) for n in sorted(q.name for q in dd.iterdir() if q.is_file() and q.name not in ("receipt.json", "sacct.txt"))}
    code = {str(q.relative_to(root)): c.sha(q) for q in sorted((root / "scripts/conference_x7").glob("*")) if q.is_file()}
    lock = c.read_json(dd / "design-lock.json")
    by_model = {}
    for j in jobs:
        by_model.setdefault(j["JobName"].removeprefix("cs795-x7-main-"), []).append(j["JobID"])
    body = {"label": c.LABEL, "kind": "CS795_X7_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "design_lock_manifest_sha256": lock["manifest_sha256"], "sacct_file": str(a.sacct), "sacct_sha256": c.sha(a.sacct),
            "jobs": jobs, "jobs_by_model": by_model,
            "totals": {"requested_wall_seconds": sum(j["timelimit_seconds"] for j in jobs), "elapsed_seconds": used, "jobs": len(jobs)},
            "ceiling_seconds": c.CEILING_SECONDS, "ceiling_exceeded": used > c.CEILING_SECONDS,
            "more_than_one_job_for_a_model": sorted(m for m, v in by_model.items() if len(v) > 1),
            "limits": c.LIMITS, "inputs_sha256": inputs, "code_sha256": code,
            "code_changed_after_design_lock": sorted(k for k, v in lock["code_sha256"].items() if k.startswith("scripts/conference_x7/")
                                                    and code.get(k) != v),
            "runs": runs, "not_run": not_run,
            "status": ("COMPLETE: all six models extracted" if not missing else
                       f"INCOMPLETE: {len(runs)} of {len(c.MODEL_ORDER)} models extracted; NOT_RUN: " + ", ".join(missing))}
    c.write_new_json(a.output, body)
    print(json.dumps({"status": body["status"], **body["totals"], "ceiling_exceeded": body["ceiling_exceeded"]}))


if __name__ == "__main__":
    main()
