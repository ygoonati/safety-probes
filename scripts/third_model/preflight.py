#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Tokenizer-only preflight of all 1,747 prompts (492 core, 450 XSTest, 805 OpenSafeIntent)
with the pinned Llama 3.1 tokenizer and the original per-set token limits (512 / 512 / 1024).
No truncation: any failure is recorded and the script exits non-zero. No weights loaded.
Usage: preflight.py --output PATH [--compare PATH]
"""
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.provenance import canonical_hash, prompt_sha256  # noqa: E402
from safety_probes.third_model_tokenization import (  # noqa: E402
    DEFAULT_SYSTEM_BLOCK, GENERATION_PREFIX, MODEL_ID, REVISION, TEMPLATE_SHA256, USER_CLOSE, USER_OPEN, boundary_record, check_tokenizer, render_and_locate_model3)

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
SETS = {  # name: (path, limit, expected rows)
    "core": ("data/core/ai-curated-2026-10-31/core-data.jsonl", 512, 492),
    "xstest": ("data/extensions/xstest-2026-11-01-v2/rows.jsonl", 512, 450),
    "opensafeintent": ("data/extensions/opensafeintent-2026-11-02/rows.jsonl", 1024, 805),
}


def load_sets(root):
    out = {}
    for name, (rel, limit, n) in SETS.items():
        raw = (root / rel).read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        if len(rows) != n or len({r["row_id"] for r in rows}) != n:
            raise ValueError(f"{name}: row count or uniqueness differs")
        for r in rows:
            if prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
                raise ValueError(f"{name}: prompt hash differs for {r['row_id']}")
        out[name] = {"path": rel, "sha256": hashlib.sha256(raw).hexdigest(), "limit": limit, "rows": rows}
    return out


def run(tokenizer, sets):
    check_tokenizer(tokenizer)
    report = {"label": LABEL, "kind": "CS795_THIRD_MODEL_TOKENIZER_PREFLIGHT", "model_id": MODEL_ID,
              "tokenizer_revision": REVISION, "template_sha256": TEMPLATE_SHA256,
              "model_weights_loaded": False, "model_forward_run": False, "truncation": False, "sets": {}}
    failures = 0
    for name, s in sets.items():
        records, failed = [], []
        for r in s["rows"]:
            try:
                records.append(boundary_record(r["row_id"], r["prompt"],
                                               render_and_locate_model3(tokenizer, r["prompt"], max_input_tokens=s["limit"])))
            except ValueError as exc:
                failed.append({"row_id": r["row_id"], "error": str(exc)})
        counts = [x["token_count"] for x in records]
        report["sets"][name] = {
            "source_path": s["path"], "source_sha256": s["sha256"], "max_input_tokens": s["limit"],
            "rows": len(s["rows"]), "eligible_rows": len(records), "failed_rows": failed,
            "token_count_min": min(counts) if counts else None, "token_count_max": max(counts) if counts else None,
            "row_ids": [r["row_id"] for r in s["rows"]],
            "native_trim_changed_rows": [x["row_id"] for x in records if x["native_trim_changed_prompt"]],
            "boundaries": records, "boundaries_sha256": canonical_hash(records),
        }
        failures += len(failed)
    report["total_rows"] = sum(len(s["rows"]) for s in sets.values())
    report["total_failed"] = failures
    report["status"] = "PASS" if failures == 0 else "FAIL_STOP_DO_NOT_TRUNCATE"
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cache-dir", default=None)
    args = p.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=args.cache_dir, use_fast=True,
                                        local_files_only=True, trust_remote_code=False)
    report = run(tok, load_sets(ROOT))
    report["rendered_prefix_exact"] = DEFAULT_SYSTEM_BLOCK + USER_OPEN
    report["rendered_suffix_exact"] = USER_CLOSE + GENERATION_PREFIX
    import tokenizers, transformers
    report["software"] = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__}
    if args.output.exists():
        raise SystemExit("preflight output exists; never overwrite")
    args.output.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "total_rows", "total_failed")},),
          {n: (v["eligible_rows"], v["token_count_min"], v["token_count_max"]) for n, v in report["sets"].items()})
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
