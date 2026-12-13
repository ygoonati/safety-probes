#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

After the design lock: write the seed-fixed random objects and the G1 reference (no model output).
  random-<model>.npz : K3 random bases (depth 4 and 5; ranks 8 and 32; per window offset) and the
                       three K4 random head sets
  g1-reference.npz   : byte copy of the H1-H3 G1 reference (C0 opener log-probabilities of the 192
                       authored test rows, from the hash-checked G1 runs)
  inputs-summary.json: SHA-256 of each, tied to the design lock
"""
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402

WIDTH = 6


def random_objects(key, width=WIDTH, hidden=None, heads=None, layers=None):
    hidden = hidden or g.MODELS[key]["hidden_size"]
    nh = heads or k.HEADS[key][0]
    L = layers or g.MODELS[key]["num_blocks"]
    out = {}
    for d in k.K3_DEPTHS:
        b = k.random_bases(width, hidden, k.K3_RANDOM_RANKS, seed=k.SEED + 100 * d)
        for r in k.K3_RANDOM_RANKS:
            out[f"d{d}_random_r{r}"] = b[r].astype(np.float32)
    sets = k.random_head_sets(L, nh, seed=k.SEED)
    out["head_sets"] = np.asarray(sets, dtype=np.int64)  # [3, 10, 2] (layer 1-based, head)
    return out


def main():
    root = c.ROOT
    dd = root / c.D
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_K_OUTPUT")
    summ = {"label": c.LABEL, "kind": "CS795_K_INPUTS", "stage": "INPUTS_FROM_FIXED_SEEDS_AND_EXISTING_FILES",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "design_lock_manifest_sha256": lock["manifest_sha256"],
            "files": {}}
    for key in g.MODEL_ORDER:
        p = dd / f"random-{key}.npz"
        if p.exists():
            raise SystemExit(f"exists: {p}")
        with open(p, "xb") as f:
            np.savez(f, **random_objects(key))
        summ["files"][f"random-{key}.npz"] = c.sha(p)
    src = root / c.H123_D / "g1-reference.npz"
    dst = dd / "g1-reference.npz"
    if dst.exists():
        raise SystemExit(f"exists: {dst}")
    shutil.copyfile(src, dst)
    if c.sha(src) != c.sha(dst):
        raise SystemExit("copy differs")
    summ["files"]["g1-reference.npz"] = c.sha(dst)
    summ["g1_reference_source"] = {"path": f"{c.H123_D}/g1-reference.npz", "sha256": c.sha(src)}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(summ["files"])


if __name__ == "__main__":
    main()
