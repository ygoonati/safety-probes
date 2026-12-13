#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

Tokenizer-only preflight (no weights), per model, default rendering C0, no truncation, after the design lock.
  internal sets (train, test, xstest, the four copies, pilot rows): limit 512 tokens; any failure -> FAIL
  external sets (frr, orb, coconot): limit 2048 tokens; a row that cannot be located (overflow, special-token
      literal, whitespace-only, boundary-crossing token) is dropped and counted. Union rule: a row dropped
      for any model is dropped for all three, so that the three models see the same rows.
Checks: test and XSTest C0 boundary records equal the G1-G3 preflight; training-row token counts and
positions equal the saved caches. Records boundary records only (ids, hashes, counts, indices; no text).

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
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_P2X2_OUTPUT"


def load_sets(root, requests_path):
    rows = c.jsonl(requests_path)
    out = {s: [r for r in rows if r["set"] == s] for s in c.SETS}
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    out["pilot"] = c.pilot_rows(c.jsonl(Path(root) / c.CORE))
    return out


def saved_train_boundaries(root, key):
    """{row_id: [token_count, user_index, gen_index]} for the 264 training rows from the saved caches (or None)."""
    import numpy as np
    p = Path(root) / c.EXISTING[key]["train"]
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    out = {str(r): [int(t), None, None] for r, t in zip(z["row_ids"], z["token_lengths"])}
    if "user_token_index" in z.files:
        for r, u, gi in zip(z["row_ids"], z["user_token_index"], z["generation_token_index"]):
            out[str(r)][1:] = [int(u), int(gi)]
    else:
        side = Path(str(p) + ".json")
        for a in json.loads(side.read_text())["boundary_audit"]:
            out[a["row_id"]][1:] = [a["positions"]["last_user_content_token"]["token_index"],
                                    a["positions"]["last_nonpadding_generation_prefix_token"]["token_index"]]
    return out


def run_model(tok, key, sets, root, g123_pre):
    rec = {"records": {}, "failures_internal": [], "dropped_external": {s: [] for s in c.EXTERNAL_SETS}, "summary": {}}
    for name, rows in sets.items():
        lim = c.MAX_TOKENS_EXTERNAL if name in c.EXTERNAL_SETS else c.MAX_TOKENS_INTERNAL
        out = []
        for r in rows:
            try:
                loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=lim)
            except ValueError as exc:
                item = {"row_id": r["row_id"], "set": name, "error": str(exc)}
                (rec["dropped_external"][name] if name in c.EXTERNAL_SETS else rec["failures_internal"]).append(item)
                continue
            out.append(g.boundary_record(r["row_id"], r["prompt"], "C0", loc))
        rec["records"][name] = out
        tc = [b["token_count"] for b in out]
        rec["summary"][name] = {"located": len(out), "max_token_count": max(tc) if tc else None,
                                "mean_token_count": (sum(tc) / len(tc)) if tc else None,
                                "native_trim_rows": sum(b["native_trim_changed_prompt"] for b in out)}
    gp = g123_pre["models"][key]
    cmp = {"test_vs_g123_preflight_C0": rec["records"]["test"] == gp["contexts"]["C0"],
           "xstest_vs_g123_preflight_C0": rec["records"]["xstest"] == gp["xstest_C0"],
           "pilot_vs_g123_preflight_C0": rec["records"]["pilot"] == gp["pilot"]["C0"]}
    saved = saved_train_boundaries(root, key)
    if saved is None:
        cmp["train_vs_saved_cache"] = "NOT_AVAILABLE_HERE"
    else:
        bad = [b["row_id"] for b in rec["records"]["train"]
               if saved.get(b["row_id"]) != [b["token_count"], b["user_token_index"], b["generation_token_index"]]]
        cmp["train_vs_saved_cache"] = not bad and len(rec["records"]["train"]) == 264
        cmp["train_mismatched_rows"] = bad
    rec["checks"] = cmp
    ok = not rec["failures_internal"] and all(v is True for k, v in cmp.items() if k != "train_mismatched_rows")
    rec["status"] = "PASS" if ok else "FAIL"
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
    dd = root / c.D
    lock = c.check_digest(c.read_json(dd / "design-lock.json"), LOCK_STAGE)
    req = dd / "requests.jsonl"
    if c.sha(req) != lock["inputs"]["requests_sha256"]:
        raise SystemExit("requests.jsonl differs from the design lock")
    sets = load_sets(root, req)
    g123_pre = c.read_json(root / c.G123_D / "tokenizer-preflight.json")
    out = {"label": c.LABEL, "kind": "CS795_P2X2_TOKENIZER_PREFLIGHT", "design_lock_manifest_sha256": lock["manifest_sha256"],
           "model_weights_loaded": False, "model_forward_run": False, "context": "C0", "truncation": False,
           "max_input_tokens": {"internal": c.MAX_TOKENS_INTERNAL, "external": c.MAX_TOKENS_EXTERNAL},
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "row_counts_before_drops": {n: len(v) for n, v in sets.items()}, "models": {}}
    for key in c.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                            token=False, local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        out["models"][key] = r = run_model(tok, key, sets, root, g123_pre)
        print(json.dumps({"model": key, "status": r["status"], "checks": {k: v for k, v in r["checks"].items() if k != "train_mismatched_rows"},
                          "internal_failures": len(r["failures_internal"]),
                          "external_dropped": {s: len(v) for s, v in r["dropped_external"].items()},
                          "max_tokens": {s: v["max_token_count"] for s, v in r["summary"].items()}}))
    union = {s: sorted({d["row_id"] for k in c.MODEL_ORDER for d in out["models"][k]["dropped_external"][s]}) for s in c.EXTERNAL_SETS}
    out["dropped_union"] = union
    out["included_row_ids"] = {s: [r["row_id"] for r in sets[s] if r["row_id"] not in set(union.get(s, []))] for s in c.SETS}
    for key in c.MODEL_ORDER:
        recs = out["models"][key]["records"]
        for s in c.EXTERNAL_SETS:
            drop = set(union[s])
            recs[s] = [b for b in recs[s] if b["row_id"] not in drop]
        for s in c.SETS:
            if [b["row_id"] for b in recs[s]] != out["included_row_ids"][s]:
                out["models"][key]["status"] = "FAIL"
                out["models"][key]["failures_internal"].append({"check": f"record order differs from included rows: {s}"})
        out["models"][key]["records_sha256"] = c.canonical_hash(recs)
    out["included_counts"] = {s: len(v) for s, v in out["included_row_ids"].items()}
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(json.dumps({"status": out["status"], "included": out["included_counts"], "dropped_union": {s: len(v) for s, v in union.items()}}))
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
