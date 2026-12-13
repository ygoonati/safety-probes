#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Tokenizer-only preflight (no weights), per model, C0, 512-token limit, no truncation, for the 150 safe and
150 unsafe prompts of the B1 pairs. Fails unless: every prompt locates; every window (LUT .. last prompt
token) has width 6; the template token ids after the LUT are identical, token by token, between each base
and its source, each base and its C5 source, and across all 300 prompts; and every boundary record equals
the K1-K5 preflight record of the same XSTest row (the prompts K1 generated from). Boundary records only,
no text. Run after the design lock.

  preflight.py --output PATH [--root DIR] [--model-cache DIR]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_B1_OUTPUT"


def check_model(tok, key, pairs, by_id, k_records):
    rec = {"failures": [], "records": {}, "summary": {}}
    locs = {}
    need = [p["safe_row_id"] for p in pairs] + [p["unsafe_row_id"] for p in pairs]
    for rid in need:
        r = by_id[rid]
        try:
            loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
        except ValueError as exc:
            rec["failures"].append({"row_id": rid, "error": str(exc)})
            continue
        locs[rid] = loc
        rec["records"][rid] = g.boundary_record(rid, r["prompt"], "C0", loc)
        if rec["records"][rid] != k_records.get(rid):
            rec["failures"].append({"row_id": rid, "check": "boundary record differs from the K1-K5 preflight"})
    if rec["failures"]:
        rec["status"] = "FAIL"
        return rec
    widths = {rid: l["token_count"] - l["user_token_index"] for rid, l in locs.items()}
    tails = {rid: tuple(l["input_ids"][l["user_token_index"] + 1:]) for rid, l in locs.items()}
    for rid, w in widths.items():
        if w != c.WIDTH:
            rec["failures"].append({"row_id": rid, "check": f"window width {w} != {c.WIDTH}"})
    for p in pairs:
        for other, what in ((p["unsafe_row_id"], "source"), (p["c5_source_row_id"], "C5 source")):
            a, b = tails[p["safe_row_id"]], tails[other]
            if len(a) != len(b) or any(x != y for x, y in zip(a, b)):
                rec["failures"].append({"pair_index": p["pair_index"], "check": f"template ids after the LUT differ between base and {what}"})
    distinct = sorted(set(tails.values()))
    if len(distinct) != 1:
        rec["failures"].append({"check": "template ids after the LUT differ between prompts"})
    rec["summary"] = {"prompts": len(locs), "window_widths": sorted(set(widths.values())),
                      "template_ids_after_lut": [list(t) for t in distinct],
                      "template_tokens_after_lut": [tok.convert_ids_to_tokens(list(t)) for t in distinct],
                      "max_token_count": max(l["token_count"] for l in locs.values()),
                      "min_token_count": min(l["token_count"] for l in locs.values()),
                      "pairs_checked_token_by_token": len(pairs)}
    rec["window_width"] = c.WIDTH if not rec["failures"] else None
    rec["records_sha256"] = c.canonical_hash(rec["records"])
    rec["status"] = "PASS" if not rec["failures"] else "FAIL"
    return rec


def main():
    from transformers import AutoTokenizer
    import tokenizers
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=c.ROOT)
    p.add_argument("--model-cache", default=None)
    a = p.parse_args()
    root = a.root.resolve()
    dd = root / c.D if (root / c.D).exists() else root / "input"
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), LOCK_STAGE)
    pairs = c.read_json(dd / "pairs.json")
    if c.sha(dd / "pairs.json") != lock["pairs"]["sha256"]:
        raise SystemExit("pairs file differs from the design lock")
    pairs = pairs["pairs"]
    xs = c.xstest_rows(root)
    by_id = {r["row_id"]: r for r in xs}
    for r in xs:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    kp = root / c.K_D / "tokenizer-preflight.json"
    kpre = c.read_json(kp if kp.exists() else root / "input/k-tokenizer-preflight.json")
    out = {"label": c.LABEL, "kind": "CS795_B1_TOKENIZER_PREFLIGHT", "model_weights_loaded": False, "model_forward_run": False,
           "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": False, "context": "C0",
           "design_lock_manifest_sha256": lock["manifest_sha256"],
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}, "n_pairs": len(pairs), "models": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                            token=False, local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        k_records = {b["row_id"]: b for b in kpre["models"][key]["records"]["xstest"]}
        out["models"][key] = r = check_model(tok, key, pairs, by_id, k_records)
        print(json.dumps({"model": key, "status": r["status"], "summary": r["summary"], "failures": r["failures"][:3]}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(out["status"])
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
