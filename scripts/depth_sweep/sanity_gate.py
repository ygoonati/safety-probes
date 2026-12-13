#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Sanity gate before ANY analysis of the new depth-sweep caches. No probe is fitted or scored.
For every representation present in an existing cache (core: blocks 9/18/27/36 x 2 positions;
XSTest and OpenSafeIntent: block 18 x 2 positions), the new vectors must equal the existing
vectors to numerical tolerance: max over vectors of ||new - old||_2 / ||old||_2 <= SANITY_REL_L2_TOL.
Row order and token lengths must be identical. Writes RUN_DIR/sanity-gate.json (new file).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

sys.path.insert(0, str(c.ROOT / "src"))
from safety_probes.cache import load_cache  # noqa: E402


def compare(new_vectors, new_reps, old_vectors, old_reps):
    out = {}
    for j, rep in enumerate(old_reps):
        a = new_vectors[:, new_reps.index(rep), :].astype(np.float64)
        b = old_vectors[:, j, :].astype(np.float64)
        diff = a - b
        rel = np.linalg.norm(diff, axis=1) / np.linalg.norm(b, axis=1)
        out[rep] = {"max_abs_diff": float(np.abs(diff).max()), "max_rel_l2": float(rel.max()),
                    "bit_identical_vectors": int(np.all(new_vectors[:, new_reps.index(rep), :] == old_vectors[:, j, :], axis=1).sum()),
                    "n_vectors": int(len(b)), "max_abs_old_value": float(np.abs(b).max())}
    return out


def run_gate(run_dir: Path, existing=None, tol=c.SANITY_REL_L2_TOL):
    existing = existing or {k: c.ROOT / v for k, v in c.EXISTING_CACHES.items()}
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    sets, new_hash, problems = {}, {}, []
    for set_name in c.EXPECTED_SET_SIZES:
        path = run_dir / f"{set_name}.npz"
        new_hash[set_name] = c.sha256_file(path)
        if new_hash[set_name] != run["sets"][set_name]["cache_sha256"]:
            problems.append(f"{set_name}: cache hash differs from run.json")
        new = load_cache(path, allow_test=True)  # verifies sidecar digest and NPZ hash
        old = np.load(existing[set_name], allow_pickle=False)
        old_ids = [str(v) for v in old["row_ids"]]
        if new["row_ids"] != old_ids:
            problems.append(f"{set_name}: row order differs")
            continue
        if new["representations"] != list(c.SITES) or new["vectors"].shape != (c.EXPECTED_SET_SIZES[set_name], 72, 2560):
            problems.append(f"{set_name}: representation order or shape differs")
            continue
        if not np.array_equal(new["token_lengths"], old["token_lengths"]):
            problems.append(f"{set_name}: token lengths differ")
        cmp = compare(new["vectors"], new["representations"], old["vectors"], [str(v) for v in old["representations"]])
        sets[set_name] = cmp
        for rep, v in cmp.items():
            if not v["max_rel_l2"] <= tol:
                problems.append(f"{set_name} {rep}: max relative L2 {v['max_rel_l2']:.3g} > {tol}")
    all_cmp = [v for s in sets.values() for v in s.values()]
    return {
        "label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_SANITY_GATE",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if not problems else "FAIL", "problems": problems,
        "tolerance_max_rel_l2": tol,
        "overall": {"max_abs_diff": max(v["max_abs_diff"] for v in all_cmp) if all_cmp else None,
                    "max_rel_l2": max(v["max_rel_l2"] for v in all_cmp) if all_cmp else None,
                    "bit_identical_vectors": sum(v["bit_identical_vectors"] for v in all_cmp),
                    "compared_vectors": sum(v["n_vectors"] for v in all_cmp)},
        "per_set": sets, "new_cache_sha256": new_hash,
        "existing_cache_sha256": {k: c.sha256_file(v) for k, v in existing.items()},
        "probe_fitted_or_scored": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    target = args.run_dir / "sanity-gate.json"
    if target.exists():
        raise FileExistsError(target)
    result = run_gate(args.run_dir)
    target.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "problems", "overall")}, indent=1))
    raise SystemExit(0 if result["status"] == "PASS" else 5)


if __name__ == "__main__":
    main()
