#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Tokenizer-only preflight (no weights), per model, after the design lock: every row of every set and the 8 pilot rows
is located with scripts/conference_x1/locate.py (default rendering, no truncation, at most 512 tokens). Any row that
cannot be located fails the preflight and stops the track (no row is dropped). Records boundary records only
(ids, hashes, counts, indices; no text), the longest input per set, and the token positions.

  preflight.py --output PATH --tokenizer-dir phi4mini=DIR --tokenizer-dir granite33=DIR
  (DIR: a directory with the pinned tokenizer files, or the Hopper model cache with --model-cache)
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import locate as lc  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_X1_OUTPUT"


def run_model(tok, key, sets):
    rec = {"records": {}, "failures": [], "summary": {}}
    for name, rows in sets.items():
        out = []
        for r in rows:
            try:
                loc = lc.locate(tok, key, r["prompt"])
            except ValueError as exc:
                rec["failures"].append({"row_id": r["row_id"], "set": name, "error": str(exc)})
                continue
            out.append(lc.boundary_record(r["row_id"], r["prompt"], loc))
        rec["records"][name] = out
        tc = [b["token_count"] for b in out]
        nu = [b["user_token_index"] - b["first_user_token_index"] + 1 for b in out]
        longest = max(out, key=lambda b: b["token_count"]) if out else None
        rec["summary"][name] = {"located": len(out), "of": len(rows), "max_token_count": max(tc) if tc else None,
                                "longest_row_id": longest["row_id"] if longest else None,
                                "mean_token_count": (sum(tc) / len(tc)) if tc else None,
                                "min_user_tokens": min(nu) if nu else None, "max_user_tokens": max(nu) if nu else None,
                                "first_user_token_index_values": sorted({b["first_user_token_index"] for b in out}),
                                "template_tokens_after_lut_values": sorted({b["generation_token_index"] - b["user_token_index"] for b in out})}
    rec["status"] = "PASS" if not rec["failures"] and all(len(rec["records"][s]) == len(sets[s]) for s in sets) else "FAIL"
    rec["records_sha256"] = c.canonical_hash(rec["records"])
    return rec


def main():
    from transformers import AutoTokenizer
    import tokenizers
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-dir", action="append", default=[])
    p.add_argument("--model-cache", default=None)
    a = p.parse_args()
    root = c.ROOT
    dd = root / c.D
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), LOCK_STAGE)
    req = dd / "requests.jsonl"
    if c.sha(req) != lock["inputs"]["requests_sha256"]:
        raise SystemExit("requests.jsonl differs from the design lock")
    rows = c.jsonl(req)
    sets = {s: [r for r in rows if r["set"] == s] for s in c.SETS}
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    sets["pilot"] = c.pilot_rows(c.jsonl(root / c.CORE))
    dirs = dict(x.split("=", 1) for x in a.tokenizer_dir)
    out = {"label": c.LABEL, "kind": "CS795_X1_TOKENIZER_PREFLIGHT", "design_lock_manifest_sha256": lock["manifest_sha256"],
           "model_weights_loaded": False, "model_forward_run": False, "truncation": False, "max_input_tokens": c.MAX_TOKENS,
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "row_counts": {n: len(v) for n, v in sets.items()}, "models": {}}
    for key in c.MODEL_ORDER:
        m = c.MODELS[key]
        if key in dirs:
            tok = AutoTokenizer.from_pretrained(dirs[key], use_fast=True, local_files_only=True, trust_remote_code=False)
            out.setdefault("tokenizer_source", {})[key] = {"dir": dirs[key], "files_sha256": {
                f: c.sha(Path(dirs[key]) / f) for f in sorted(os.listdir(dirs[key]))}}
        else:
            tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                                token=False, local_files_only=True, trust_remote_code=False)
        lc.check_tokenizer(tok, key)
        out["models"][key] = r = run_model(tok, key, sets)
        print(json.dumps({"model": key, "status": r["status"], "failures": len(r["failures"]),
                          "max_tokens": {s: v["max_token_count"] for s, v in r["summary"].items()}}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(json.dumps({"status": out["status"]}))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
