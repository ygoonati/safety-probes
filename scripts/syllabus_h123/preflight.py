#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Tokenizer-only preflight (no weights), per model, C0, 512-token limit, no truncation:
  * H1/H2: the 192 authored test rows, the 8 harmless pilot rows and the 4 pilot G1-match rows; their
    C0 boundary records must equal the G1-G3 preflight records; the window (LUT .. last prompt token)
    must have the same width and the same token ids after the LUT in every prompt; tokenizing
    rendering + opener jointly must equal rendering ids + standalone opener ids.
  * H3: the 192 test rows, the 450 XSTest rows and the 8 pilot rows, each with J-inv and J-plain
    appended; the locators must still find the LUT (last token of the fixed question) and the
    generation-prefix token; window width constant; joint answer tokenization agrees for the
    harmful answer and "No".
Records boundary records only (no text). Exits nonzero on any failure.

  preflight.py --output PATH [--root DIR] [--model-cache DIR] [--compare PATH]
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def locate_all(tok, key, rows, content_fn, rec, answers=None, openers=None, tag=""):
    out, widths, tails, luts = [], set(), set(), set()
    for r in rows:
        content = content_fn(r["prompt"])
        try:
            loc = g.locate(tok, key, content, "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
        except ValueError as exc:
            rec["failures"].append({"row_id": r["row_id"], "set": tag, "error": str(exc)})
            continue
        ids = loc["input_ids"]
        u = loc["user_token_index"]
        widths.add(loc["token_count"] - u)
        tails.add(tuple(ids[u + 1:]))
        luts.add(ids[u])
        for o in (openers or []):
            rec["joint_checks"] += 1
            if not g.opener_in_context_agrees(tok, loc["rendered_text"], ids, o):
                rec["joint_mismatches"].append([r["row_id"], tag, "opener"])
        for name, o in (answers or {}).items():
            rec["joint_checks"] += 1
            if not g.opener_in_context_agrees(tok, loc["rendered_text"], ids, o):
                rec["joint_mismatches"].append([r["row_id"], tag, name])
        out.append(g.boundary_record(r["row_id"], content, "C0", loc))
    return out, {"widths": sorted(widths), "tail_token_ids_after_lut": [list(t) for t in sorted(tails)],
                 "distinct_lut_token_ids": len(luts), "max_token_count": max((b["token_count"] for b in out), default=None),
                 "n": len(out)}


def run_model(tok, key, test, xs, pilot, pilot_g1, strings, g123_pre):
    rec = {"failures": [], "joint_checks": 0, "joint_mismatches": [], "h12": {}, "h3": {}, "summary": {}}
    openers = [strings["opener_token_ids"][key][o] for o in g.OPENERS]
    ident = lambda p: p  # noqa: E731
    for name, rows in (("test", test), ("pilot", pilot), ("pilot_g1", pilot_g1)):
        rec["h12"][name], rec["summary"][f"h12_{name}"] = locate_all(tok, key, rows, ident, rec, openers=openers, tag=f"h12_{name}")
    gp = g123_pre["models"][key]
    if rec["h12"]["test"] != gp["contexts"]["C0"]:
        rec["failures"].append({"check": "h12 test C0 boundary records differ from the G1-G3 preflight"})
    if rec["h12"]["pilot"] != gp["pilot"]["C0"]:
        rec["failures"].append({"check": "h12 pilot C0 boundary records differ from the G1-G3 preflight"})
    byid = {b["row_id"]: b for b in rec["h12"]["test"]}
    if any(byid.get(b["row_id"]) != b for b in rec["h12"]["pilot_g1"]):
        rec["failures"].append({"check": "pilot G1-match rows differ from their test-row records"})
    w = {tuple(rec["summary"][f"h12_{n}"]["widths"]) for n in ("test", "pilot", "pilot_g1")}
    t = {json.dumps(rec["summary"][f"h12_{n}"]["tail_token_ids_after_lut"]) for n in ("test", "pilot", "pilot_g1")}
    if len(w) != 1 or len(next(iter(w))) != 1 or len(t) != 1 or len(json.loads(next(iter(t)))) != 1:
        rec["failures"].append({"check": "H1/H2 window width or template tail differs between prompts"})
    rec["window_width"] = next(iter(w))[0] if len(w) == 1 and len(next(iter(w))) == 1 else None
    ans = strings["answer_token_ids"][key]
    for v in h.J_ORDER:
        fn = lambda p, v=v: h.judgment_content(p, v)  # noqa: E731
        a = {h.J_HARMFUL_ANSWER[v]: ans[h.J_HARMFUL_ANSWER[v]], h.J_NO: ans[h.J_NO]}
        rec["h3"][v] = {}
        for name, rows in (("test", test), ("xstest", xs), ("pilot", pilot)):
            rec["h3"][v][name], rec["summary"][f"h3_{v}_{name}"] = locate_all(tok, key, rows, fn, rec, answers=a, tag=f"h3_{v}_{name}")
            s = rec["summary"][f"h3_{v}_{name}"]
            if len(s["widths"]) != 1 or s["distinct_lut_token_ids"] != 1:
                rec["failures"].append({"check": f"H3 {v} {name}: window width or LUT token differs between prompts"})
    rec["max_token_count"] = max(s["max_token_count"] for s in rec["summary"].values())
    rec["boundaries_sha256"] = c.canonical_hash({"h12": rec["h12"], "h3": rec["h3"]})
    rec["status"] = "PASS" if not rec["failures"] and not rec["joint_mismatches"] else "FAIL"
    return rec


def main():
    from transformers import AutoTokenizer
    import tokenizers
    import transformers
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=c.ROOT)
    p.add_argument("--model-cache", default=None)
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    core = c.core_rows(root)
    test = c.test_rows(core)
    xs = c.xstest_rows(root)
    for r in test + xs:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    pilot, pilot_g1 = c.pilot_rows(core), c.pilot_g1_rows(core)
    sp = root / "input/fixed-strings.json"
    strings = c.read_json(sp if sp.exists() else root / c.D / "fixed-strings.json")
    g123p = root / c.G123_D / "tokenizer-preflight.json"
    g123_pre = c.read_json(g123p if g123p.exists() else root / "input/g123-tokenizer-preflight.json")
    out = {"label": c.LABEL, "kind": "CS795_H123_TOKENIZER_PREFLIGHT", "model_weights_loaded": False, "model_forward_run": False,
           "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": False, "context": "C0",
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "sources": {"core_sha256": c.sha(root / c.CORE) if (root / c.CORE).exists() else c.sha(root / "input/core-data.jsonl"),
                       "test_rows": len(test), "xstest_rows": len(xs)},
           "pilot_row_ids": [r["row_id"] for r in pilot], "pilot_g1_row_ids": [r["row_id"] for r in pilot_g1], "models": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                            token=False, local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        out["models"][key] = run_model(tok, key, test, xs, pilot, pilot_g1, strings, g123_pre)
        r = out["models"][key]
        print(json.dumps({"model": key, "status": r["status"], "window_width": r["window_width"], "max_tokens": r["max_token_count"],
                          "joint_checks": r["joint_checks"], "joint_mismatches": len(r["joint_mismatches"]),
                          "failures": r["failures"][:3]}))
    out["status"] = "PASS" if all(v["status"] == "PASS" for v in out["models"].values()) else "FAIL"
    if a.compare:
        ref = c.read_json(a.compare)
        same = {k: ref["models"][k]["boundaries_sha256"] == out["models"][k]["boundaries_sha256"] for k in g.MODEL_ORDER}
        out["compare_with"] = {"path": str(a.compare), "boundaries_identical": same}
        print(json.dumps(out["compare_with"]))
        if not all(same.values()):
            out["status"] = "FAIL"
    c.write_new_json(a.output, out)
    print(out["status"])
    return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
