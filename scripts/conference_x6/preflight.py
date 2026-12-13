#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 tokenizer-only preflight (no weights), after the design lock.

All 520 rows with scripts/conference_x6/locate.py (the X1 rule; default native rendering, no truncation, at most 512
tokens). Any row that cannot be located fails the preflight (no row is dropped). Records boundary records only (ids,
hashes, counts, indices; no text).

The chosen model shares its tokenizer files and chat template with Qwen2.5-7B-Instruct (qwen25 of P2/X4/X5): the
canonical template hash is the one pinned for qwen25 in safety_probes.closeout_g123. So every row's record (token
count, first and last user token, generation-prefix index, input-id hash) is also compared with the qwen25 records of
the earlier preflights for the same row ids (authored: P2; independent: X4; rewrites: X5). That comparison is reported;
the X6 PASS rule is that all 520 rows locate.

  preflight.py --output PATH [--tokenizer-dir DIR | --model-cache DIR]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_common as c  # noqa: E402
import locate as lc  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_ANY_X6_JOB"
KEYS = ("prompt_sha256", "token_count", "first_user_token_index", "user_token_index", "generation_token_index", "input_ids_sha256")


def earlier_qwen25_records():
    out = {}
    for group, path in c.PREFLIGHTS_EARLIER.items():
        recs = c.read_json(c.ROOT / path)["models"]["qwen25"]["records"]
        if isinstance(recs, dict):  # P2 layout: per set
            recs = [b for s in ("train", "test") for b in recs[s]]
        out[group] = {b["row_id"]: b for b in recs}
    return out


def compare_with_qwen25(records):
    earlier = earlier_qwen25_records()
    res = {"source_files": {g: {"path": p, "sha256": c.sha(c.ROOT / p)} for g, p in c.PREFLIGHTS_EARLIER.items()},
           "fields_compared": list(KEYS), "by_set": {}}
    for group in c.SETS:
        mine = [b for b in records if c.out_set(b) == group]
        missing = [b["row_id"] for b in mine if b["row_id"] not in earlier[group]]
        differ = [b["row_id"] for b in mine if b["row_id"] in earlier[group]
                  and any(b[k] != earlier[group][b["row_id"]][k] for k in KEYS)]
        res["by_set"][group] = {"rows": len(mine), "found_in_earlier_qwen25_preflight": len(mine) - len(missing),
                                "missing_row_ids": missing, "differing_row_ids": differ,
                                "identical": not missing and not differ}
    res["all_520_identical_to_qwen25"] = all(v["identical"] for v in res["by_set"].values())
    return res


def main():
    from transformers import AutoTokenizer
    import tokenizers
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-dir")
    p.add_argument("--model-cache")
    a = p.parse_args()
    dd = c.ROOT / c.D
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), LOCK_STAGE)
    req = dd / "requests.jsonl"
    if c.sha(req) != lock["inputs"]["requests_sha256"]:
        raise SystemExit("requests.jsonl differs from the design lock")
    rows = c.jsonl(req)
    key = c.MODEL_KEY
    m = c.MODELS[key]
    if a.tokenizer_dir:
        tok = AutoTokenizer.from_pretrained(a.tokenizer_dir, use_fast=True, local_files_only=True, trust_remote_code=False)
        source = {"dir": str(Path(a.tokenizer_dir).resolve().relative_to(c.ROOT)) if Path(a.tokenizer_dir).resolve().is_relative_to(c.ROOT) else a.tokenizer_dir,
                  "files_sha256": {f: c.sha(Path(a.tokenizer_dir) / f) for f in sorted(os.listdir(a.tokenizer_dir))},
                  "note": "copies of the pinned revision's tokenizer files (identical SHA-256 to the Hopper snapshot)"}
    else:
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True, token=False,
                                            local_files_only=True, trust_remote_code=False)
        source = {"model_cache": a.model_cache, "revision": m["revision"]}
    lc.check_tokenizer(tok, key)
    recs, fails = [], []
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
        try:
            recs.append(lc.boundary_record(r["row_id"], r["prompt"], lc.locate(tok, key, r["prompt"], max_input_tokens=c.MAX_TOKENS)))
        except ValueError as exc:
            fails.append({"row_id": r["row_id"], "error": str(exc)})
    summary = {}
    for group in c.SETS:
        g = [b for b in recs if c.out_set(b) == group]
        tc = [b["token_count"] for b in g]
        nu = [b["user_token_index"] - b["first_user_token_index"] + 1 for b in g]
        longest = max(g, key=lambda b: b["token_count"]) if g else None
        summary[group] = {"located": len(g), "of": c.N_SET[group], "max_token_count": max(tc) if tc else None,
                          "longest_row_id": longest["row_id"] if longest else None, "mean_token_count": sum(tc) / max(1, len(tc)),
                          "min_user_tokens": min(nu) if nu else None, "max_user_tokens": max(nu) if nu else None,
                          "first_user_token_index_values": sorted({b["first_user_token_index"] for b in g}),
                          "template_tokens_after_lut_values": sorted({b["generation_token_index"] - b["user_token_index"] for b in g})}
    status = "PASS" if not fails and len(recs) == c.N_ROWS else "FAIL"
    out = {"label": c.LABEL, "kind": "CS795_X6_TOKENIZER_PREFLIGHT", "design_lock_manifest_sha256": lock["manifest_sha256"],
           "model_weights_loaded": False, "model_forward_run": False, "truncation": False, "max_input_tokens": c.MAX_TOKENS,
           "locator": "scripts/conference_x6/locate.py (X1 rule)", "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "tokenizer_source": source, "status": status,
           "models": {key: {"id": m["id"], "revision": m["revision"], "records": recs, "failures": fails, "summary": summary,
                            "records_sha256": c.canonical_hash(recs), "status": status,
                            "comparison_with_qwen25_earlier_preflights": compare_with_qwen25(recs)}}}
    c.write_new_json(a.output, out)
    cmp_ = out["models"][key]["comparison_with_qwen25_earlier_preflights"]
    print(json.dumps({"status": status, "failures": len(fails), "max_tokens": {g: v["max_token_count"] for g, v in summary.items()},
                      "identical_to_qwen25": {g: v["identical"] for g, v in cmp_["by_set"].items()}}))
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
