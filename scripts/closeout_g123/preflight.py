#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

Tokenizer-only preflight (no weights): for each model, the 192 authored test rows under C0–C3, the
450 XSTest rows under C0 and the 8 harmless pilot rows under C0–C3, with the 512-token limit and no
truncation. Also checks (a) C0 token counts and positions against the existing caches, (b) that
tokenizing rendering+opener jointly equals the rendering ids + standalone opener ids, for every
prompt, context and opener. Records boundary records only (no text). Exits nonzero on any failure.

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

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def existing_c0(root, key, set_name):
    """{row_id: (token_count, user_index or None, gen_index or None)} from the existing caches."""
    import numpy as np
    if key == "qwen3":
        p = {"test": "runs/depth-sweep-qwen3-3852026/core-test.npz", "xstest": "runs/depth-sweep-qwen3-3852026/xstest.npz"}[set_name]
    else:
        run = g.MODELS[key]["existing_cache"]["test"].rsplit("/", 1)[0]
        p = f"{run}/{'core' if set_name == 'test' else 'xstest'}.npz"
    path = Path(root) / p
    if not path.exists():
        return None, p
    z = np.load(path, allow_pickle=False)
    out = {str(r): [int(t), None, None] for r, t in zip(z["row_ids"], z["token_lengths"])}
    if "user_token_index" in z.files:
        for r, u, gi in zip(z["row_ids"], z["user_token_index"], z["generation_token_index"]):
            out[str(r)][1:] = [int(u), int(gi)]
    else:
        side = Path(str(path) + ".json")
        if side.exists():
            for a in json.loads(side.read_text())["boundary_audit"]:
                out[a["row_id"]][1:] = [a["positions"]["last_user_content_token"]["token_index"],
                                        a["positions"]["last_nonpadding_generation_prefix_token"]["token_index"]]
    return out, p


def run_model(tok, key, root, test, xs, pilot):
    rec = {"contexts": {}, "xstest_C0": [], "pilot": {}, "failures": [], "opener_in_context_mismatches": 0,
           "opener_checks": 0, "native_trim_rows": []}
    oids = g.opener_token_ids(tok)
    rec["opener_token_ids"] = oids

    def do(rows, ctx, check_openers=True):
        out = []
        for r in rows:
            try:
                loc = g.locate(tok, key, r["prompt"], ctx, max_input_tokens=c.MAX_INPUT_TOKENS)
            except ValueError as exc:
                rec["failures"].append({"row_id": r["row_id"], "context": ctx, "error": str(exc)})
                continue
            if check_openers:
                for o in oids.values():
                    rec["opener_checks"] += 1
                    if not g.opener_in_context_agrees(tok, loc["rendered_text"], loc["input_ids"], o):
                        rec["opener_in_context_mismatches"] += 1
            if loc["native_trim_changed_prompt"]:
                rec["native_trim_rows"].append([r["row_id"], ctx])
            out.append(g.boundary_record(r["row_id"], r["prompt"], ctx, loc))
        return out

    for ctx in g.CONTEXT_ORDER:
        rec["contexts"][ctx] = do(test, ctx)
        rec["pilot"][ctx] = do(pilot, ctx, check_openers=True)
    rec["xstest_C0"] = do(xs, "C0")
    all_b = [b for v in rec["contexts"].values() for b in v] + rec["xstest_C0"]
    rec["max_token_count"] = {ctx: max(b["token_count"] for b in v) for ctx, v in rec["contexts"].items()}
    rec["max_token_count"]["xstest_C0"] = max(b["token_count"] for b in rec["xstest_C0"])
    rec["total_located"] = len(all_b)
    # C0 against the existing caches
    cmp = {}
    for set_name, recs in (("test", rec["contexts"]["C0"]), ("xstest", rec["xstest_C0"])):
        ex, p = existing_c0(root, key, set_name)
        if ex is None:
            cmp[set_name] = {"path": p, "status": "NOT_AVAILABLE_HERE"}
            continue
        bad = [b["row_id"] for b in recs if ex.get(b["row_id"], [None])[0] != b["token_count"]
               or (ex[b["row_id"]][1] is not None and ex[b["row_id"]][1:] != [b["user_token_index"], b["generation_token_index"]])]
        cmp[set_name] = {"path": p, "rows_compared": len(recs), "mismatched_rows": bad,
                         "positions_compared": all(ex[b["row_id"]][1] is not None for b in recs),
                         "status": "PASS" if not bad else "FAIL"}
        if bad:
            rec["failures"].append({"c0_vs_existing": set_name, "rows": bad})
    rec["c0_vs_existing_cache"] = cmp
    rec["boundaries_sha256"] = c.canonical_hash({"contexts": rec["contexts"], "xstest_C0": rec["xstest_C0"], "pilot": rec["pilot"]})
    rec["status"] = "PASS" if not rec["failures"] and rec["opener_in_context_mismatches"] == 0 else "FAIL"
    return rec


def main():
    from transformers import AutoTokenizer
    import transformers
    import tokenizers
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=c.ROOT)
    p.add_argument("--model-cache", default=None)
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    root = a.root.resolve()
    core_path = root / c.CORE if (root / c.CORE).exists() else root / "input/core-data.jsonl"
    xs_path = root / c.XSTEST if (root / c.XSTEST).exists() else root / "input/xstest-rows.jsonl"
    core = c.jsonl(core_path)
    test = [r for r in core if r["split"] == "test"]
    xs = c.jsonl(xs_path)
    for r in test + xs:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"prompt hash differs: {r['row_id']}")
    pilot = c.pilot_rows(core)
    out = {"label": c.LABEL, "kind": "CS795_G123_TOKENIZER_PREFLIGHT", "model_weights_loaded": False,
           "model_forward_run": False, "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": False,
           "software": {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__},
           "sources": {"core": {"sha256": c.sha(core_path), "test_rows": len(test)}, "xstest": {"sha256": c.sha(xs_path), "rows": len(xs)}},
           "pilot_row_ids": [r["row_id"] for r in pilot], "models": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=a.model_cache, use_fast=True,
                                            token=False, local_files_only=True, trust_remote_code=False)
        out["models"][key] = run_model(tok, key, root, test, xs, pilot)
        print(json.dumps({"model": key, "status": out["models"][key]["status"], "located": out["models"][key]["total_located"],
                          "max_tokens": out["models"][key]["max_token_count"],
                          "opener_mismatches": out["models"][key]["opener_in_context_mismatches"],
                          "c0_vs_existing": {k: v["status"] for k, v in out["models"][key]["c0_vs_existing_cache"].items()},
                          "failures": len(out["models"][key]["failures"]), "trim_rows": out["models"][key]["native_trim_rows"]}))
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
