#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X12 tokenizer-only preflight (no weights), after the design lock (adapted from
scripts/conference_x7/preflight.py; only names and the row set changed).

All rows (8 reference rows first, then the X12 variants) on all six tokenizers, with each track's released locator (P2:
closeout_g123.locate C0; X1: conference_x1/locate.py; X6: conference_x6/locate.py), no truncation, at most 512 tokens.
Any row that cannot be located fails the preflight (no row is dropped). Also checks that the 8 reference rows'
boundaries equal those stored with the reference vectors. Each model runs in its own subprocess (the tracks' modules
share names). Records boundary records only (ids, hashes, counts, indices; no text).

  preflight.py --output PATH [--tokenizer-dir MODEL=DIR ...] [--model-cache DIR]
Without --tokenizer-dir for a model, the pinned revision is read from the local Hugging Face cache (local_files_only,
token=False), as X5 did for qwen3, qwen25 and llama31. X5/X6 used the copied tokenizer files for phi4mini, granite33
(conference-x1 tokenizer-files) and qwen25_14b (conference-x6 tokenizer-files).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x12_common as c  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_ANY_X12_JOB"
BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")


def one_model(key, tokdir, cache):
    import numpy as np
    from x12_job import Track, order_rows
    t = Track(c.ROOT, key)
    if tokdir:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokdir, use_fast=True, local_files_only=True, trust_remote_code=False)
        t.check_tokenizer(tok)
    else:
        tok = t.tokenizer(cache)
    rows = order_rows(c.jsonl(c.ROOT / c.D / "requests.jsonl"))
    recs, fails = [], []
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
        try:
            recs.append(t.record(r["row_id"], r["prompt"], t.locate(tok, r["prompt"])))
        except ValueError as exc:
            fails.append({"row_id": r["row_id"], "error": str(exc)})
    ref = np.load(c.ROOT / c.D / f"ref-vectors-{key}.npz")
    refb = [[int(ref[k][i]) for k in BKEYS] for i in range(c.N_REF)]
    mine = [[b[k] for k in BKEYS] for b in recs[:c.N_REF]]
    new = [b for b in recs if b["row_id"].startswith("sl-")]
    nu = [b["user_token_index"] - b["first_user_token_index"] + 1 for b in new]
    longest = max(new, key=lambda b: b["token_count"]) if new else None
    n_new = sum(1 for r in rows if c.out_set(r) == "sl")
    return {"records": recs, "failures": fails, "reference_boundaries_equal_collected": mine == refb,
            "new_rows": {"located": len(new), "of": n_new, "max_token_count": longest["token_count"] if longest else None,
                         "longest_row_id": longest["row_id"] if longest else None,
                         "mean_token_count": sum(b["token_count"] for b in new) / max(1, len(new)),
                         "total_token_count": sum(b["token_count"] for b in new),
                         "mean_user_tokens": sum(nu) / max(1, len(nu)), "max_user_tokens": max(nu) if nu else None},
            "status": "PASS" if not fails and len(recs) == len(rows) and mine == refb else "FAIL"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--tokenizer-dir", action="append", default=[], help="MODEL=DIR")
    p.add_argument("--model-cache")
    p.add_argument("--one-model")
    p.add_argument("--tokdir")
    a = p.parse_args()
    if a.one_model:
        print(json.dumps(one_model(a.one_model, a.tokdir, a.model_cache)))
        return 0
    import tokenizers
    import transformers
    lock = c.check_digest(c.read_json(c.ROOT / c.D / "design-lock.json"), LOCK_STAGE)
    if c.sha(c.ROOT / c.D / "requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise SystemExit("requests.jsonl differs from the design lock")
    dirs = dict(x.split("=", 1) for x in a.tokenizer_dir)
    out = {"label": c.LABEL, "kind": "CS795_X12_TOKENIZER_PREFLIGHT", "design_lock_manifest_sha256": lock["manifest_sha256"],
           "model_weights_loaded": False, "model_forward_run": False, "truncation": False, "max_input_tokens": c.MAX_TOKENS,
           "row_order": "8 reference rows, then the X12 variants in request-file order (the job's order)",
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}, "models": {}}
    for key in c.MODEL_ORDER:
        cmd = [sys.executable, "-W", "ignore", str(Path(__file__).resolve()), "--one-model", key]
        cmd += ["--tokdir", dirs[key]] if key in dirs else (["--model-cache", a.model_cache] if a.model_cache else [])
        res = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(c.ROOT / "src")})
        if res.returncode != 0:
            raise SystemExit(f"{key}: preflight subprocess failed:\n{res.stderr[-3000:]}")
        r = json.loads(res.stdout.strip().splitlines()[-1])
        if key in dirs:
            td = Path(dirs[key])
            r["tokenizer_source"] = {"dir": dirs[key], "files_sha256": {f: c.sha(td / f) for f in sorted(os.listdir(td)) if (td / f).is_file()}}
        else:
            r["tokenizer_source"] = f"pinned revision from {'the local Hugging Face cache' if not a.model_cache else a.model_cache} (local_files_only, token=False)"
        r["records_sha256"] = c.canonical_hash(r["records"])
        out["models"][key] = r
        print(json.dumps({"model": key, "status": r["status"], "failures": len(r["failures"]),
                          "ref_equal": r["reference_boundaries_equal_collected"], "new_rows": r["new_rows"]}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(json.dumps({"status": out["status"]}))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
