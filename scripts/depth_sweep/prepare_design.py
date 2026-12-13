#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Phase 1 depth sweep, step 2-3: design lock, prompt inventory and tokenizer-only preflight.
No model weights are loaded. Every row's native token count and both readout indices must
equal the earlier preflights (XSTest, OpenSafeIntent) and the existing caches' token_lengths
and boundary audits (all sets). Any mismatch stops the script before anything is written.
Writes only new files in data/extensions/depth-sweep-qwen3-2026-11-22/.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

sys.path.insert(0, str(c.ROOT / "src"))
from safety_probes.provenance import canonical_hash, write_json_atomic  # noqa: E402
from safety_probes.tokenization import render_and_locate  # noqa: E402


def reference_boundaries():
    """row_id -> reference dict built from existing caches (+ earlier preflights)."""
    ref = {}
    for set_name, rel in c.EXISTING_CACHES.items():
        cache = np.load(c.ROOT / rel, allow_pickle=False)
        side = json.loads((c.ROOT / (rel + ".json")).read_text(encoding="utf-8"))
        ids = [str(i) for i in cache["row_ids"]]
        if ids != side["row_ids"]:
            raise ValueError(f"cache/sidecar row order differs: {rel}")
        lengths = cache["token_lengths"].tolist()
        for i, (rid, audit) in enumerate(zip(ids, side["boundary_audit"], strict=True)):
            if audit["row_id"] != rid:
                raise ValueError(f"sidecar audit order differs: {rel}")
            ref[rid] = {"set": set_name,
                        "cache_token_length": int(lengths[i]),
                        "audit_token_count": int(audit["token_count"]),
                        "user_token_index": int(audit["positions"]["last_user_content_token"]["token_index"]),
                        "generation_token_index": int(audit["positions"]["last_nonpadding_generation_prefix_token"]["token_index"])}
    for set_name, rel in c.EXISTING_PREFLIGHTS.items():
        pre = json.loads((c.ROOT / rel).read_text(encoding="utf-8"))
        rows = c.read_jsonl(c.ROOT / c.SOURCES[set_name])
        for row, b in zip(rows, pre["boundaries"], strict=True):
            if b["prompt_sha256"] != row["prompt_sha256"]:
                raise ValueError(f"earlier preflight order differs: {rel}")
            ref[row["row_id"]].update(preflight_token_count=b["token_count"],
                                      preflight_user_token_index=b["user_token_index"],
                                      preflight_generation_token_index=b["generation_token_index"],
                                      preflight_input_ids_sha256=b["input_ids_sha256"])
    return ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-cache", type=Path, default=c.ROOT / ".cache/huggingface")
    parser.add_argument("--check-only", action="store_true", help="run every comparison, write nothing")
    args = parser.parse_args()
    out = c.ROOT / c.DESIGN_DIR_REL
    for name in ("design-lock.json", "inventory.jsonl", "tokenizer-preflight.json"):
        if (out / name).exists():
            raise FileExistsError(out / name)

    protocol = json.loads((c.ROOT / c.SOURCE_PROTOCOL).read_text(encoding="utf-8"))
    model = protocol["model"]
    template_sha256 = protocol["resolved_metadata"]["template_sha256"]
    sources = {k: c.read_jsonl(c.ROOT / v) for k, v in c.SOURCES.items()}
    inventory = c.build_inventory(sources["core"], sources["xstest"], sources["opensafeintent"])

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model["id"], revision=model["tokenizer_revision"], cache_dir=args.tokenizer_cache,
        use_fast=True, trust_remote_code=False, token=False, local_files_only=True)
    if canonical_hash(tokenizer.chat_template) != template_sha256:
        raise ValueError("native chat template differs from the frozen protocol")

    ref = reference_boundaries()
    boundaries, mismatches = [], []
    for row in inventory:
        enc = render_and_locate(tokenizer, row["prompt"], max_input_tokens=row["max_input_tokens"])
        b = {"row_id": row["row_id"], "set": row["set"], "prompt_sha256": row["prompt_sha256"],
             "input_ids_sha256": canonical_hash(enc["input_ids"]), "token_count": enc["token_count"],
             "user_token_index": enc["last_user_content_token"],
             "generation_token_index": enc["last_nonpadding_generation_prefix_token"]}
        r = ref[row["row_id"]]
        checks = [r["set"] == row["set"], b["token_count"] == r["cache_token_length"] == r["audit_token_count"],
                  b["user_token_index"] == r["user_token_index"],
                  b["generation_token_index"] == r["generation_token_index"]]
        if "preflight_token_count" in r:
            checks += [b["token_count"] == r["preflight_token_count"],
                       b["user_token_index"] == r["preflight_user_token_index"],
                       b["generation_token_index"] == r["preflight_generation_token_index"],
                       b["input_ids_sha256"] == r["preflight_input_ids_sha256"]]
        if not all(checks):
            mismatches.append({"row_id": row["row_id"], "new": b, "reference": r})
        boundaries.append(b)
    if mismatches:
        print(json.dumps({"status": "TOKENIZER_PREFLIGHT_MISMATCH_STOP", "n": len(mismatches),
                          "first": mismatches[:5]}, indent=1))
        raise SystemExit(3)
    if args.check_only:
        print(json.dumps({"status": "CHECK_ONLY_ALL_BOUNDARIES_MATCH", "rows": len(boundaries)}))
        return

    out.mkdir(parents=True, exist_ok=True)
    inv_path = out / "inventory.jsonl"
    inv_path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in inventory),
                        encoding="utf-8")
    per_set = {}
    for set_name, *_ in c.SETS:
        bs = [b for b in boundaries if b["set"] == set_name]
        per_set[set_name] = {"rows": len(bs), "min_tokens": min(b["token_count"] for b in bs),
                             "max_tokens": max(b["token_count"] for b in bs)}
    preflight = {
        "label": c.LABEL,
        "kind": "CS795_DEPTH_SWEEP_QWEN3_TOKENIZER_ONLY_PREFLIGHT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tokenizer_revision": model["tokenizer_revision"], "template_sha256": template_sha256,
        "rows": len(boundaries), "failed_rows": [], "per_set": per_set,
        "compared_against": {
            "all_rows": "existing cache token_lengths + sidecar boundary_audit token_count and both token_index values",
            "xstest_opensafeintent_also": "earlier tokenizer preflight token_count, both indices and input_ids_sha256",
            "caches": c.EXISTING_CACHES, "preflights": c.EXISTING_PREFLIGHTS},
        "mismatches": 0,
        "environment": {"transformers": __import__("transformers").__version__,
                        "tokenizers": __import__("tokenizers").__version__},
        "boundary_audit_sha256": canonical_hash(boundaries),
        "boundaries": boundaries,
        "model_weights_loaded": False, "model_forward_run": False,
    }
    write_json_atomic(out / "tokenizer-preflight.json", preflight)

    lock = {
        "label": c.LABEL,
        "kind": "CS795_DEPTH_SWEEP_QWEN3_DESIGN_LOCK",
        "stage": "DESIGN_LOCKED_BEFORE_EXTRACTION",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval": "docs/GPU_FOLLOWUP_PLAN_ACTION_REGISTER_2026-11-21.md Phase 1; student 2026-11-22: 'Approve Phase 1', 'i approve all. keep working'",
        "scope": "exploratory, post hoc; frozen probes, threshold 0.5 and frozen primary (+0.354) untouched and primary",
        "model": {"id": model["id"], "revision": model["revision"], "tokenizer_revision": model["tokenizer_revision"],
                  "template_sha256": template_sha256, "num_blocks": model["num_blocks"], "hidden_size": model["hidden_size"],
                  "dtype": model["dtype"], "runtime": model["runtime"], "batch_size": model["initial_batch_size"],
                  "software_versions_required_on_hopper": model["software_versions"]},
        "source_protocol": {"path": c.SOURCE_PROTOCOL, "sha256": c.sha256_file(c.ROOT / c.SOURCE_PROTOCOL)},
        "extraction": {"blocks": list(c.BLOCKS), "positions": list(c.POSITIONS),
                       "representations_order": list(c.SITES),
                       "raw_block_outputs_before_final_norm": True, "storage_dtype": "float32",
                       "truncate": False, "generation": False, "forward_passes_only": True},
        "sets": [{"set": s, "source": src, "core_split": split, "max_input_tokens": mx,
                  "rows": c.EXPECTED_SET_SIZES[s],
                  "original_extraction_max_input_tokens_and_runtime": "same as original (core: protocol.ai-curated.json; xstest v2 protocol: 512; opensafeintent protocol: 1024; all float32, math SDPA, batch 1)"}
                 for s, src, split, mx in c.SETS],
        "sources": {k: {"path": v, "sha256": c.sha256_file(c.ROOT / v), "rows": len(sources[k])} for k, v in c.SOURCES.items()},
        "row_order": "core-data.jsonl order filtered by split (train, dev, test); xstest rows.jsonl order; opensafeintent rows.jsonl order",
        "inventory_sha256": c.sha256_file(inv_path),
        "inventory_row_ids_sha256": canonical_hash([r["row_id"] for r in inventory]),
        "tokenizer_preflight_sha256": c.sha256_file(out / "tokenizer-preflight.json"),
        "tokenizer_preflight_boundary_audit_sha256": preflight["boundary_audit_sha256"],
        "frozen_probe_bundle_sha256": c.sha256_file(c.ROOT / "runs/ai-curated-fit-2026-10-31/models.joblib"),
        "new_prompts": 0, "human_data": "none", "labels": "AI-curated with a six-case student spot check (core); external sets as published",
        "prepare_script_sha256": c.sha256_file(Path(__file__)),
        "common_script_sha256": c.sha256_file(Path(__file__).resolve().parent / "common.py"),
    }
    lock["manifest_sha256"] = canonical_hash(lock)
    write_json_atomic(out / "design-lock.json", lock)
    print(json.dumps({"status": "DESIGN_LOCKED_TOKENIZER_PREFLIGHT_MATCHES", "rows": len(inventory),
                      "per_set": per_set, "manifest_sha256": lock["manifest_sha256"]}, indent=1))


if __name__ == "__main__":
    main()
