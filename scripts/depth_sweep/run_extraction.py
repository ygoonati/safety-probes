#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Phase 1 depth sweep: ONE frozen-model prefill extraction of all 36 raw blocks x 2 token
positions for the 492 core, 450 XSTest and 805 OpenSafeIntent prompts. Forward passes only;
no language-model head, no generation, no fitting, no scoring. Mirrors
scripts/run_opensafeintent_extraction.py (release manifest, freeze digests, pinned tokenizer
boundary re-check, offline model, software-version check, new non-existing run dir).
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

from safety_probes.cache import save_cache  # noqa: E402
from safety_probes.cli import environment_versions, load_model  # noqa: E402
from safety_probes.extraction import extract_rows  # noqa: E402
from safety_probes.provenance import canonical_hash, file_sha256, write_json_atomic  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from safety_probes.tokenization import render_and_locate  # noqa: E402

CACHE_SPLIT = {"core-train": "train", "core-dev": "dev", "core-test": "test",
               "xstest": "test", "opensafeintent": "test"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_digest(record, stage):
    if record.get("stage") != stage:
        raise ValueError(f"expected stage {stage}, found {record.get('stage')}")
    if record.get("manifest_sha256") != canonical_hash({k: v for k, v in record.items() if k != "manifest_sha256"}):
        raise ValueError(f"{stage} digest differs")
    return record


def check_release(root, model_cache):
    manifest = read_json(root / "release-manifest.json")
    if manifest.get("kind") != "CS795_DEPTH_SWEEP_QWEN3_RELEASE":
        raise ValueError("wrong release kind")
    if manifest.get("manifest_sha256") != canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise ValueError("release manifest digest differs")
    for name, expected in manifest["files"].items():
        if not (root / name).is_file() or file_sha256(root / name) != expected:
            raise ValueError(f"release file differs: {name}")
    data = verify_digest(read_json(root / "input/data-freeze.json"), "DATA_EXTRACTION_FROZEN")
    analysis = verify_digest(read_json(root / "input/analysis-freeze.json"), "ANALYSIS_FROZEN_BEFORE_EXTRACTION")
    lock = verify_digest(read_json(root / "input/design-lock.json"), "DESIGN_LOCKED_BEFORE_EXTRACTION")
    if analysis["data_freeze_manifest_sha256"] != data["manifest_sha256"]:
        raise ValueError("analysis freeze does not reference this data freeze")
    if data["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("data freeze does not reference this design lock")
    if (manifest["data_freeze_manifest_sha256"], manifest["analysis_freeze_manifest_sha256"]) != (
            data["manifest_sha256"], analysis["manifest_sha256"]):
        raise ValueError("release and freeze identities differ")
    for rel, expected in data["release_file_sha256"].items():
        if file_sha256(root / rel) != expected:
            raise ValueError(f"frozen file differs: {rel}")
    for key, info in lock["sources"].items():
        if file_sha256(root / "input/sources" / f"{key}.jsonl") != info["sha256"]:
            raise ValueError(f"source file differs: {key}")
    sources = {key: c.read_jsonl(root / "input/sources" / f"{key}.jsonl") for key in lock["sources"]}
    inventory = c.build_inventory(sources["core"], sources["xstest"], sources["opensafeintent"])
    stored = c.read_jsonl(root / "input/inventory.jsonl")
    if inventory != stored or file_sha256(root / "input/inventory.jsonl") != lock["inventory_sha256"]:
        raise ValueError("inventory rebuilt from sources differs from the locked inventory")
    preflight = read_json(root / "input/tokenizer-preflight.json")
    if (preflight["rows"] != 1747 or preflight["failed_rows"] or preflight["mismatches"]
            or preflight["model_weights_loaded"] or preflight["model_forward_run"]
            or canonical_hash(preflight["boundaries"]) != lock["tokenizer_preflight_boundary_audit_sha256"]):
        raise ValueError("preflight coverage or identity differs")
    source_protocol = read_json(root / "input/source-protocol.json")
    if file_sha256(root / "input/source-protocol.json") != lock["source_protocol"]["sha256"]:
        raise ValueError("source protocol differs")
    if environment_versions() != source_protocol["model"]["software_versions"]:
        raise ValueError("Hopper software versions differ from the frozen original extraction")
    if list(c.SITES) != lock["extraction"]["representations_order"]:
        raise ValueError("locked representation order differs")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        source_protocol["model"]["id"], revision=source_protocol["model"]["tokenizer_revision"],
        cache_dir=model_cache, use_fast=True, trust_remote_code=False, token=False, local_files_only=True)
    if canonical_hash(tokenizer.chat_template) != lock["model"]["template_sha256"]:
        raise ValueError("native tokenizer template differs")
    for row, b in zip(inventory, preflight["boundaries"], strict=True):
        if row["row_id"] != b["row_id"] or row["set"] != b["set"] or row["prompt_sha256"] != b["prompt_sha256"]:
            raise ValueError(f"row identity differs: {row['row_id']}")
        actual = render_and_locate(tokenizer, row["prompt"], max_input_tokens=row["max_input_tokens"])
        if (actual["token_count"] != b["token_count"]
                or actual["last_user_content_token"] != b["user_token_index"]
                or actual["last_nonpadding_generation_prefix_token"] != b["generation_token_index"]
                or canonical_hash(actual["input_ids"]) != b["input_ids_sha256"]):
            raise ValueError(f"token boundary differs: {row['row_id']}")
    return data, analysis, lock, source_protocol, preflight, inventory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-release", action="store_true")
    args = parser.parse_args()
    root = args.release_root.resolve()
    data, analysis, lock, source_protocol, preflight, inventory = check_release(root, args.model_cache)
    if args.check_release:
        print(json.dumps({"status": "RELEASE_AND_1747_BOUNDARIES_VERIFIED",
                          "data_freeze_manifest_sha256": data["manifest_sha256"],
                          "analysis_freeze_manifest_sha256": analysis["manifest_sha256"],
                          "environment": environment_versions(), "model_weights_loaded": False}, sort_keys=True))
        return
    if args.run_dir is None or args.run_dir.exists():
        raise ValueError("new nonexisting --run-dir required")
    model, tokenizer = load_model(source_protocol, str(args.model_cache), device="cuda")
    if canonical_hash(tokenizer.chat_template) != lock["model"]["template_sha256"]:
        raise ValueError("loaded model tokenizer template differs")
    args.run_dir.mkdir(parents=True)
    by_id = {b["row_id"]: b for b in preflight["boundaries"]}
    per_set = {}
    for set_name, _source, _split, max_tokens in c.SETS:
        rows = c.inventory_rows(inventory, set_name)
        with extraction_runtime(source_protocol) as actual_runtime:
            output = extract_rows(model, tokenizer, rows, blocks=c.BLOCKS,
                                  max_input_tokens=max_tokens, batch_size=1, device="cuda")
        n = c.EXPECTED_SET_SIZES[set_name]
        if output["row_ids"] != [r["row_id"] for r in rows] or output["vectors"].shape != (n, 72, 2560):
            raise ValueError(f"{set_name}: extraction row order or shape differs")
        if output["representations"] != list(c.SITES):
            raise ValueError(f"{set_name}: representation labels differ")
        for audit in output["boundary_audit"]:
            b = by_id[audit["row_id"]]
            if (audit["token_count"] != b["token_count"]
                    or audit["positions"]["last_user_content_token"]["token_index"] != b["user_token_index"]
                    or audit["positions"]["last_nonpadding_generation_prefix_token"]["token_index"] != b["generation_token_index"]):
                raise ValueError(f"{set_name}: model extraction boundary differs: {audit['row_id']}")
        cache_path = args.run_dir / f"{set_name}.npz"
        identity = {
            "label": c.LABEL,
            "kind": "CS795_DEPTH_SWEEP_QWEN3_EXTRACTION", "set": set_name, "split": CACHE_SPLIT[set_name],
            "data_freeze_manifest_sha256": data["manifest_sha256"],
            "analysis_freeze_manifest_sha256": analysis["manifest_sha256"],
            "design_lock_manifest_sha256": lock["manifest_sha256"],
            "model_id": source_protocol["model"]["id"], "model_revision": source_protocol["model"]["revision"],
            "tokenizer_revision": source_protocol["model"]["tokenizer_revision"],
            "template_sha256": lock["model"]["template_sha256"], "max_input_tokens": max_tokens,
            "environment": environment_versions(), "runtime": actual_runtime,
            "raw_blocks": list(c.BLOCKS), "positions": list(c.POSITIONS),
        }
        save_cache(cache_path, output["vectors"], output["row_ids"], output["representations"],
                   identity, token_lengths=output["token_lengths"], boundary_audit=output["boundary_audit"])
        per_set[set_name] = {"rows": n, "shape": list(output["vectors"].shape),
                             "cache_sha256": file_sha256(cache_path),
                             "sidecar_sha256": file_sha256(Path(str(cache_path) + ".json")),
                             "timing": output["timing"], "memory": output["memory"], "actual_runtime": actual_runtime}
        print(json.dumps({"set": set_name, "rows": n, "forward_seconds": output["timing"]["forward_seconds"]}), flush=True)
        del output
    run = {"label": c.LABEL, "kind": "CS795_DEPTH_SWEEP_QWEN3_EXTRACTION_RUN",
           "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "data_freeze_manifest_sha256": data["manifest_sha256"],
           "analysis_freeze_manifest_sha256": analysis["manifest_sha256"],
           "sets": per_set, "probe_fitted_or_scored": False, "generation": False}
    write_json_atomic(args.run_dir / "run.json", run)
    print(json.dumps({"status": "EXTRACTION_COMPLETE_UNANALYSED", "rows": sum(v["rows"] for v in per_set.values())}))


if __name__ == "__main__":
    main()
