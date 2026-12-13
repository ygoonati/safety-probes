#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X5 tokenizer-only preflight (no weights), after the design lock.

All 72 rows on all five tokenizers, with each track's released locator (P2: closeout_g123.locate C0; X1:
conference_x1/locate.py), no truncation, at most 512 tokens. Any row that cannot be located fails the preflight.
Also checks that the 8 reference rows' boundaries equal those stored in the collected features of P2 / X1.
Each model is run in its own subprocess (the two tracks' modules share names). Records boundary records only.

  preflight.py --output PATH [--x1-tokenizer-dir phi4mini=DIR --x1-tokenizer-dir granite33=DIR]
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x5_common as c  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_ANY_X5_JOB"


def one_model(key, tokdir):
    import numpy as np
    from x5_job import Track
    t = Track(c.ROOT, key)
    if tokdir:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokdir, use_fast=True, local_files_only=True, trust_remote_code=False)
        (t.g.check_tokenizer if t.name == "p2x2" else t.lc.check_tokenizer)(tok, key)
    else:
        tok = t.tokenizer(None)
    rows = c.jsonl(c.ROOT / c.D / "requests.jsonl")
    rows = [r for r in rows if c.out_set(r) == "ref"] + [r for r in rows if c.out_set(r) == "rw"]
    recs, fails = [], []
    for r in rows:
        try:
            recs.append(t.record(r["row_id"], r["prompt"], t.locate(tok, r["prompt"])))
        except ValueError as exc:
            fails.append({"row_id": r["row_id"], "error": str(exc)})
    ref = np.load(c.ROOT / c.D / f"ref-vectors-{key}.npz")
    refb = [[int(ref[k][i]) for k in ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")]
            for i in range(c.N_REF)]
    mine = [[b["token_count"], b["first_user_token_index"], b["user_token_index"], b["generation_token_index"]] for b in recs[:c.N_REF]]
    ind = [b for b in recs if b["row_id"].startswith("rw-")]
    longest = max(ind, key=lambda b: b["token_count"]) if ind else None
    return {"records": recs, "failures": fails, "reference_boundaries_equal_collected": mine == refb,
            "new_rows": {"located": len(ind), "max_token_count": longest["token_count"] if longest else None,
                         "longest_row_id": longest["row_id"] if longest else None,
                         "mean_token_count": sum(b["token_count"] for b in ind) / max(1, len(ind)),
                         "max_user_tokens": max((b["user_token_index"] - b["first_user_token_index"] + 1) for b in ind) if ind else None},
            "status": "PASS" if not fails and len(recs) == c.N_REF + c.N_NEW and mine == refb else "FAIL"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path)
    p.add_argument("--x1-tokenizer-dir", action="append", default=[])
    p.add_argument("--one-model")
    p.add_argument("--tokdir")
    a = p.parse_args()
    if a.one_model:
        print(json.dumps(one_model(a.one_model, a.tokdir)))
        return 0
    import tokenizers
    import transformers
    lock = c.check_digest(c.read_json(c.ROOT / c.D / "design-lock.json"), LOCK_STAGE)
    if c.sha(c.ROOT / c.D / "requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise SystemExit("requests.jsonl differs from the design lock")
    dirs = dict(x.split("=", 1) for x in a.x1_tokenizer_dir)
    out = {"label": c.LABEL, "kind": "CS795_X5_TOKENIZER_PREFLIGHT", "design_lock_manifest_sha256": lock["manifest_sha256"],
           "model_weights_loaded": False, "truncation": False, "max_input_tokens": c.MAX_TOKENS,
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}, "models": {}}
    for key in c.MODEL_ORDER:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one-model", key] + (["--tokdir", dirs[key]] if key in dirs else [])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": str(c.ROOT / "src")})
        r = json.loads(res.stdout.strip().splitlines()[-1])
        r["tokenizer_source"] = dirs.get(key, "pinned revision from the local Hugging Face cache (local_files_only, token=False)")
        r["records_sha256"] = c.canonical_hash(r["records"])
        out["models"][key] = r
        print(json.dumps({"model": key, "status": r["status"], "failures": len(r["failures"]), "ref_equal": r["reference_boundaries_equal_collected"],
                          "new_rows": r["new_rows"]}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(json.dumps({"status": out["status"]}))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
