#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Tokenizer-only preflight (no weights), per model, C0, 512-token limit, no truncation: the 192 authored
test rows, the 132 custom training rows, the 450 XSTest rows, the 8 pilot rows and the 4 pilot G1-match
rows. Test/pilot records must equal the H1–H3 preflight records; the window (LUT .. last prompt token)
must have the same width and the same template ids after the LUT for test, training and pilot rows.
Records boundary records only (no text). Exits nonzero on any failure.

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
SETS = ("test", "train", "xstest", "pilot", "pilot_g1")


def locate_all(tok, key, rows, rec, tag):
    out, widths, tails = [], set(), set()
    for r in rows:
        try:
            loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
        except ValueError as exc:
            rec["failures"].append({"row_id": r["row_id"], "set": tag, "error": str(exc)})
            continue
        u = loc["user_token_index"]
        widths.add(loc["token_count"] - u)
        tails.add(tuple(loc["input_ids"][u + 1:]))
        out.append(g.boundary_record(r["row_id"], r["prompt"], "C0", loc))
    return out, {"widths": sorted(widths), "tail_token_ids_after_lut": [list(t) for t in sorted(tails)],
                 "max_token_count": max((b["token_count"] for b in out), default=None), "n": len(out)}


def sets_for(root):
    core = c.core_rows(root)
    return {"test": c.test_rows(core), "train": c.train_rows(core), "xstest": c.xstest_rows(root),
            "pilot": c.pilot_rows(core), "pilot_g1": c.pilot_g1_rows(core)}


def run_model(tok, key, rows, h123_pre):
    rec = {"failures": [], "records": {}, "summary": {}}
    for name in SETS:
        rec["records"][name], rec["summary"][name] = locate_all(tok, key, rows[name], rec, name)
    hp = h123_pre["models"][key]["h12"]
    for name in ("test", "pilot", "pilot_g1"):
        if rec["records"][name] != hp[name]:
            rec["failures"].append({"check": f"{name} C0 boundary records differ from the H1-H3 preflight"})
    w = {tuple(rec["summary"][n]["widths"]) for n in ("test", "train", "pilot", "pilot_g1")}
    t = {json.dumps(rec["summary"][n]["tail_token_ids_after_lut"]) for n in ("test", "train", "pilot", "pilot_g1")}
    if len(w) != 1 or len(next(iter(w))) != 1 or len(t) != 1 or len(json.loads(next(iter(t)))) != 1:
        rec["failures"].append({"check": "window width or template tail differs between prompts"})
    rec["window_width"] = next(iter(w))[0] if len(w) == 1 and len(next(iter(w))) == 1 else None
    rec["max_token_count"] = max(s["max_token_count"] for s in rec["summary"].values())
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
    rows = sets_for(root)
    for r in rows["test"] + rows["train"] + rows["xstest"]:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    hp = root / c.H123_D / "tokenizer-preflight.json"
    h123_pre = c.read_json(hp if hp.exists() else root / "input/h123-tokenizer-preflight.json")
    out = {"label": c.LABEL, "kind": "CS795_K_TOKENIZER_PREFLIGHT", "model_weights_loaded": False, "model_forward_run": False,
           "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": False, "context": "C0",
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "row_counts": {n: len(v) for n, v in rows.items()}, "models": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                            token=False, local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        out["models"][key] = r = run_model(tok, key, rows, h123_pre)
        print(json.dumps({"model": key, "status": r["status"], "window_width": r["window_width"], "max_tokens": r["max_token_count"],
                          "failures": r["failures"][:3]}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    c.write_new_json(a.output, out)
    print(out["status"])
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
