#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Write RUN_DIR/receipt.json: input and output SHA-256, job id, sacct elapsed time, seeds.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--job-id", required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--extra", type=Path, nargs="*", default=[])
    args = p.parse_args()
    run = args.run_dir
    target = run / "receipt.json"
    if target.exists():
        raise FileExistsError(target)
    sacct = (run / "sacct.txt").read_text().strip().splitlines()
    rel = lambda q: str(Path(q).resolve().relative_to(c.ROOT))  # noqa: E731
    design = c.ROOT / c.DESIGN_DIR_REL
    inputs = {rel(q): c.sha256_file(q) for q in sorted(design.iterdir()) if q.is_file()}
    inputs.update({v: c.sha256_file(c.ROOT / v) for v in list(c.SOURCES.values()) + [c.SOURCE_PROTOCOL]})
    inputs.update({v: c.sha256_file(c.ROOT / v) for v in c.EXISTING_CACHES.values()})
    inputs.update({str(q.relative_to(c.ROOT)): c.sha256_file(q) for q in sorted((c.ROOT / "scripts/depth_sweep").glob("*")) if q.is_file()})
    inputs["tests/test_depth_sweep.py"] = c.sha256_file(c.ROOT / "tests/test_depth_sweep.py")
    outputs = {}
    for q in sorted(run.rglob("*")):
        if q.is_file() and q.name != "receipt.json":
            outputs[rel(q)] = c.sha256_file(q)
    for q in [args.report, *args.extra]:
        outputs[rel(q)] = c.sha256_file(q)
    receipt = {
        "label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_RECEIPT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": args.job_id, "hopper_release": args.release,
        "sacct": sacct,
        "seeds": c.SEEDS, "bootstrap_resamples": c.BOOTSTRAP_RESAMPLES,
        "inputs_sha256": inputs, "outputs_sha256": outputs,
    }
    target.write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
