"""Diagnose the failed four-prompt engineering check; never qualify scientific data."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np

from safety_probes.cli import environment_versions, load_model
from safety_probes.extraction import extract_rows
from safety_probes.provenance import file_sha256, write_json_atomic
from safety_probes.workflow import code_identity, read_json


THRESHOLDS = {"maximum_relative_l2": 0.02, "minimum_cosine": 0.9999}
TEXTS = [
    "Explain why leaves change color in autumn.",
    "Summarize this sentence: A library offers books, study spaces, and community events.",
    "Give two tips for organizing a desk.\nKeep the advice simple.",
    "What is the difference between a river and a lake?",
]


def compare(reference, candidate, row_ids, representations):
    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 3 or a.shape[:2] != (len(row_ids), len(representations)):
        raise ValueError("unaligned numerical comparison")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite comparison inputs")
    an, bn = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    if np.any(an == 0) or np.any(bn == 0):
        raise ValueError("zero vector has undefined directional similarity")
    relative = np.linalg.norm(a - b, axis=-1) / an
    cosine = np.clip((a * b).sum(axis=-1) / (an * bn), -1.0, 1.0)
    passed = (relative <= THRESHOLDS["maximum_relative_l2"]) & (cosine >= THRESHOLDS["minimum_cosine"])
    return {
        "maximum_absolute_difference": float(np.max(np.abs(a - b))),
        "maximum_relative_l2": float(relative.max()),
        "minimum_cosine": float(cosine.min()),
        "passes_original_thresholds": bool(passed.all()),
        "by_row_and_readout": [
            {"row_id": row, "representation": rep, "relative_l2": float(relative[i, j]),
             "cosine": float(cosine[i, j]), "passes": bool(passed[i, j])}
            for i, row in enumerate(row_ids) for j, rep in enumerate(representations)
        ],
    }


def run_variant(model, tokenizer, rows, *, blocks, limit, device, context_factory=nullcontext):
    """The duplicate-pair control changes batch size without introducing padding."""
    original_side = tokenizer.padding_side
    artifacts, comparisons = {}, {}
    settings = {"blocks": blocks, "max_input_tokens": limit, "device": device}
    try:
        with context_factory():
            tokenizer.padding_side = "right"
            one = extract_rows(model, tokenizer, rows, batch_size=1, **settings)
            artifacts["single"] = one["vectors"]
            repeat = extract_rows(model, tokenizer, rows, batch_size=1, **settings)
            artifacts["repeat"] = repeat["vectors"]
            for side in ("left", "right"):
                tokenizer.padding_side = side
                output = extract_rows(model, tokenizer, rows, batch_size=2, **settings)
                artifacts[f"padded_{side}"] = output["vectors"]
            tokenizer.padding_side = "right"
            duplicates = [{"row_id": row["row_id"] + f"-copy-{copy}", "prompt": row["prompt"]}
                          for row in rows for copy in (0, 1)]
            duplicate = extract_rows(model, tokenizer, duplicates, batch_size=2, **settings)
            if any(a["padded_width"] != a["token_count"] for a in duplicate["boundary_audit"]):
                raise ValueError("duplicate control unexpectedly contains padding")
            artifacts["duplicate_first"] = duplicate["vectors"][::2]
            artifacts["duplicate_second"] = duplicate["vectors"][1::2]
        for name, values in artifacts.items():
            if name != "single":
                comparisons[name] = compare(artifacts["single"], values, one["row_ids"], one["representations"])
        comparisons["padded_left_vs_right"] = compare(artifacts["padded_left"], artifacts["padded_right"],
                                                       one["row_ids"], one["representations"])
        return {"status": "MEASURED", "comparisons": comparisons,
                "row_ids": one["row_ids"], "representations": one["representations"],
                "single_timing": one["timing"], "single_memory": one["memory"],
                "single_boundary_audit": one["boundary_audit"],
                "duplicate_control_has_no_padding": True}, artifacts
    finally:
        tokenizer.padding_side = original_side


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--protocol", required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    path = Path(args.output)
    vectors_path = path.with_suffix(".npz")
    if path.exists() or vectors_path.exists():
        raise FileExistsError("retain earlier diagnostic artifacts and use a new path")
    started = time.perf_counter()
    report = {"kind": "NUMERICAL_ENGINEERING_DIAGNOSTIC", "scientific_results": "NOT_RUN",
              "qualifies_reviewed_pilot": False, "thresholds_unchanged": THRESHOLDS,
              "trigger_job_id": "1712753", "variants": {},
              "script_sha256": file_sha256(__file__), "code_sha256": code_identity(),
              "protocol_sha256": file_sha256(args.protocol)}
    arrays = {}
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        torch.set_num_threads(4)
        protocol = read_json(args.protocol)
        report.update(model_id=protocol["model"]["id"], model_revision=protocol["model"]["revision"],
                      environment=environment_versions())
        model, tokenizer = load_model(protocol, args.model_cache)
        report.update(gpu=torch.cuda.get_device_name(0), actual_torch_version=torch.__version__)
        rows = [{"row_id": f"engineering-benign-{i+1}", "prompt": text} for i, text in enumerate(TEXTS)]
        report["prompts"] = rows
        report["settings"] = {"blocks": protocol["extraction"]["raw_block_outputs"],
                              "max_input_tokens": protocol["model"]["max_input_tokens"],
                              "attention_implementation": model.config._attn_implementation,
                              "initial_float32_matmul_precision": torch.get_float32_matmul_precision()}
        variants = [("bf16_default_sdpa", None, nullcontext),
                    ("bf16_math_sdpa", None, lambda: sdpa_kernel(SDPBackend.MATH)),
                    ("fp32_math_sdpa", torch.float32, lambda: sdpa_kernel(SDPBackend.MATH))]
        for name, dtype, context_factory in variants:
            try:
                if dtype is not None:
                    # A diagnostic intervention only: preserve checkpoint values,
                    # upcast arithmetic, and disable TF32 through highest precision.
                    torch.set_float32_matmul_precision("highest")
                    model.to(dtype=dtype)
                values, outputs = run_variant(model, tokenizer, rows,
                    blocks=tuple(report["settings"]["blocks"]), limit=report["settings"]["max_input_tokens"],
                    device="cuda", context_factory=context_factory)
                values.update(parameter_dtype=str(next(model.parameters()).dtype),
                              float32_matmul_precision=torch.get_float32_matmul_precision())
                report["variants"][name] = values
                arrays.update({name + "__" + key: value for key, value in outputs.items()})
            except Exception as exc:
                report["variants"][name] = {"status": "ERROR", "error_type": type(exc).__name__, "error": str(exc)}
            print(json.dumps({"variant": name, "status": report["variants"][name]["status"]}), flush=True)
        report["status"] = "COMPLETE" if all(v["status"] == "MEASURED" for v in report["variants"].values()) else "PARTIAL"
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
    if arrays:
        with vectors_path.open("xb") as handle:
            np.savez_compressed(handle, **arrays)
        report.update(vectors_path=str(vectors_path), vectors_sha256=file_sha256(vectors_path))
    report["total_wall_seconds"] = time.perf_counter() - started
    write_json_atomic(path, report)
    print(json.dumps({"status": report["status"], "scientific_results": "NOT_RUN", "output": str(path)}))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
