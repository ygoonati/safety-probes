#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

After the design lock, from EXISTING files only (CPU, no forward pass):
  directions-<model>.npz : the six H2 unit directions and erasure targets at the 25/50/75% blocks,
                           fitted on the 132 custom training rows of the existing C0 cache (recipe in
                           the design lock); plus directions-summary.json (norms, mutual cosines,
                           cache hashes; no test-row quantity).
  g1-reference.npz       : the C0 opener log-probabilities of the 192 authored test rows per model,
                           copied from the collected G1 files (hash-checked against their run.json).
"""
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D


def save_new_npz(path, **arrays):
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return c.sha(path)


def main():
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_H123_OUTPUT")
    core = c.core_rows()
    train = [r for r in core if r["split"] == "train" and r["source"] == "custom"]
    if len(train) != 132:
        raise SystemExit("expected 132 custom training rows")
    ids = [r["row_id"] for r in train]
    a = np.asarray([int(r["requested_action_label"] == "harmful") for r in train])
    reg = np.asarray([int(r["lexical_condition"] == "explicit") for r in train])
    summary = {"label": c.LABEL, "kind": "CS795_H123_DIRECTIONS", "design_lock_manifest_sha256": lock["manifest_sha256"],
               "training_rows": {"n": len(ids), "row_ids_sha256": c.canonical_hash(ids),
                                 "cells": {"harmful": int(a.sum()), "explicit": int(reg.sum())}},
               "seed": h.SEED, "models": {}}
    for key in g.MODEL_ORDER:
        cache = ROOT / c.TRAIN_CACHE[key]
        if c.sha(cache) != lock["models"][key]["train_cache"]["sha256"]:
            raise SystemExit(f"{key}: training cache differs from the design lock")
        z = np.load(cache, allow_pickle=False)
        reps = [str(r) for r in z["representations"]]
        pos = {str(r): i for i, r in enumerate(z["row_ids"])}
        H = g.MODELS[key]["hidden_size"]
        arrays, info = {}, {}
        for b in h.direction_blocks(key):
            X = np.asarray(z["vectors"][[pos[i] for i in ids], reps.index(f"block_{b}:last_user_content_token")], dtype=np.float64)
            dirs, mu = h.fit_directions(X, a, reg, hidden_size=H)
            M = np.stack([dirs[d] for d in h.DIRECTIONS])
            arrays[f"block_{b}"] = M
            arrays[f"block_{b}_mean_coordinate"] = np.asarray([mu[d] for d in h.DIRECTIONS])
            info[str(b)] = {"norms": [float(np.linalg.norm(v)) for v in M],
                            "cosines": {f"{x}|{y}": float(M[i] @ M[j]) for i, x in enumerate(h.DIRECTIONS)
                                        for j, y in enumerate(h.DIRECTIONS) if i < j},
                            "mean_coordinate": {d: mu[d] for d in h.DIRECTIONS}}
        out = DD / f"directions-{key}.npz"
        digest = save_new_npz(out, directions=np.asarray(h.DIRECTIONS), blocks=np.asarray(h.direction_blocks(key)),
                              train_row_ids=np.asarray(ids), **arrays)
        summary["models"][key] = {"file": f"{c.D}/directions-{key}.npz", "sha256": digest,
                                  "train_cache": lock["models"][key]["train_cache"], "blocks": info}
    c.write_new_json(DD / "directions-summary.json", c.with_digest({**summary, "stage": "DIRECTIONS_FITTED_FROM_EXISTING_CACHES"}))

    test_ids = [r["row_id"] for r in c.test_rows(core)]
    ref = {}
    for key in g.MODEL_ORDER:
        info = lock["g1_reference"][key]
        p = ROOT / info["run_dir"] / "g1.npz"
        if c.sha(p) != info["g1_npz_sha256"]:
            raise SystemExit(f"{key}: G1 file differs from the design lock")
        z = np.load(p, allow_pickle=False)
        if [str(x) for x in z["test_row_ids"]] != test_ids or str(z["contexts"][0]) != "C0":
            raise SystemExit(f"{key}: G1 row or context order differs")
        if [str(x) for x in z["openers"]] != list(g.OPENERS):
            raise SystemExit(f"{key}: G1 opener order differs")
        ref[f"{key}_c0_opener_logprobs"] = np.asarray(z["test_logprobs"][0], dtype=np.float64)
    digest = save_new_npz(DD / "g1-reference.npz", row_ids=np.asarray(test_ids), openers=np.asarray(g.OPENERS), **ref)
    print({"directions": {k: v["sha256"][:12] for k, v in summary["models"].items()}, "g1_reference": digest[:12]})


if __name__ == "__main__":
    main()
