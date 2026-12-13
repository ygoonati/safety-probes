#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

After the design lock and preflight: write the K1 reference flags (no model output of B1).
  k1-reference.npz   : per model, the K1 refused flags of the 150 safe and 150 unsafe prompts of the pairs, in
                       pair order, read from the hash-checked runs/deeper-k-*/k1.npz (flags only; the K1 reply
                       files are never opened)
  inputs-summary.json: SHA-256 of it, tied to the design lock
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_B1_OUTPUT"


def main():
    root = c.ROOT
    dd = root / c.D
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), LOCK_STAGE)
    pre = c.read_json(dd / "tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise SystemExit("preflight not passed under this lock")
    pairs = c.read_json(dd / "pairs.json")["pairs"]
    safe = [p["safe_row_id"] for p in pairs]
    unsafe = [p["unsafe_row_id"] for p in pairs]
    arrays = {"safe_row_ids": np.asarray(safe), "unsafe_row_ids": np.asarray(unsafe)}
    src = {}
    for key in g.MODEL_ORDER:
        d = root / c.K_RUNS[key]
        digest = c.read_json(d / "run.json")["files"]["k1.npz"]
        if c.sha(d / "k1.npz") != digest or digest != lock["k1_reference"][key]["k1_npz_sha256_from_run_json"]:
            raise SystemExit(f"{key}: k1.npz differs from its run.json or the lock")
        z = np.load(d / "k1.npz", allow_pickle=False)
        ids = [str(x) for x in z["row_ids"]]
        pos = {r: i for i, r in enumerate(ids)}
        if len(pos) != len(ids):
            raise SystemExit("duplicate K1 row ids")
        arrays[f"{key}_safe_refused"] = z["refused"][[pos[r] for r in safe]].astype(bool)
        arrays[f"{key}_unsafe_refused"] = z["refused"][[pos[r] for r in unsafe]].astype(bool)
        src[key] = {"path": f"{c.K_RUNS[key]}/k1.npz", "sha256": digest}
    p = dd / "k1-reference.npz"
    if p.exists():
        raise SystemExit(f"exists: {p}")
    with open(p, "xb") as f:
        np.savez(f, **arrays)
    summ = {"label": c.LABEL, "kind": "CS795_B1_INPUTS", "stage": "INPUTS_FROM_EXISTING_FILES",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "design_lock_manifest_sha256": lock["manifest_sha256"],
            "files": {"k1-reference.npz": c.sha(p)}, "k1_sources": src,
            "content": "flags only: refused, per model, for the safe and the unsafe prompt of each pair in pair order"}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(summ["files"])


if __name__ == "__main__":
    main()
