"""Measured pilot artifacts, followed by an explicit human boundary review.

Nothing in this module accepts candidate labels or synthesizes human decisions.
The measurement function takes an already loaded model and tokenizer; it never
downloads weights or starts jobs. All writes are new immutable artifacts.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import math
from pathlib import Path
import time

from .cache import load_cache, save_cache, sidecar_path
from .data import load_rows, _human_identifier, _iso_date
from .extraction import extract_rows
from .provenance import canonical_hash, file_sha256, write_json_atomic
from .runtime import extraction_runtime
from .tokenization import POSITIONS, render_and_locate
from .workflow import (extraction_identity, read_json, require_valid, _record,
                       _reference, _resolve_reference, verify_record)


THRESHOLDS = {"minimum_cosine": 0.9999, "maximum_relative_l2": 0.02}
COMPARISONS = ("repeat_batch_one", "batch_two_left", "batch_two_right")


def _kind(engineering_only, suffix):
    return ("ENGINEERING_ONLY_PILOT" if engineering_only else "PRETRAINED_PILOT") + suffix


def _reviewed_pilot(path, protocol):
    rows = load_rows(path)
    report = require_valid(rows, require_reviewed=True, protocol=protocol, check_counts=True)
    if not rows or any(row["split"] != "pilot" or row["source"] != "custom" for row in rows):
        raise ValueError("measurement requires the complete reviewed custom pilot, with no other splits")
    return rows, report


def _expected_readouts(identity):
    return [f"block_{block}:{position}" for block in identity["extraction"]["raw_block_outputs"]
            for position in identity["extraction"]["positions"]]


def _assert_output(output, rows, identity):
    import numpy as np

    ids, reps = [row["row_id"] for row in rows], _expected_readouts(identity)
    if output["row_ids"] != ids or output["representations"] != reps:
        raise ValueError("extraction changed the complete pilot row/readout order")
    values = output["vectors"]
    if values.shape != (len(rows), len(reps), identity["hidden_size"]) or not np.isfinite(values).all():
        raise ValueError("pilot extraction has missing, nonfinite, or incorrectly shaped vectors")
    if len(output["boundary_audit"] or []) != len(rows) or len(output["token_lengths"]) != len(rows):
        raise ValueError("pilot extraction must audit every row")
    if [entry.get("row_id") for entry in output["boundary_audit"]] != ids:
        raise ValueError("pilot boundary audits are not aligned to every actual row")


def _compare(reference, other, rows, identity):
    import numpy as np

    _assert_output(other, rows, identity)
    if not np.array_equal(reference["token_lengths"], other["token_lengths"]):
        raise ValueError("a numerical comparison changed the complete rendered input lengths")
    a, b = reference["vectors"].astype(np.float64), other["vectors"].astype(np.float64)
    an, bn = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cosine = np.sum(a * b, axis=-1) / np.maximum(an * bn, 1e-30)
    relative = np.linalg.norm(a - b, axis=-1) / np.maximum(an, 1e-30)
    absolute = np.max(np.abs(a - b), axis=-1)
    maximum_relative, minimum_cosine = float(relative.max()), float(cosine.min())
    return {
        "row_ids": list(other["row_ids"]), "representations": list(other["representations"]),
        "shape": list(other["vectors"].shape), "bitwise_equal": bool(np.array_equal(a, b)),
        "maximum_absolute_difference": float(absolute.max()),
        "maximum_relative_l2": maximum_relative, "minimum_cosine": minimum_cosine,
        "passes": bool(maximum_relative <= THRESHOLDS["maximum_relative_l2"]
                       and THRESHOLDS["minimum_cosine"] <= minimum_cosine <= 1.0000001),
        "per_row": [{"row_id": row["row_id"], "maximum_absolute_difference": float(absolute[i].max()),
                     "maximum_relative_l2": float(relative[i].max()), "minimum_cosine": float(cosine[i].min())}
                    for i, row in enumerate(rows)],
        "timing": other["timing"], "memory": other["memory"],
    }


def _packet(measurements, measurement_hash, metadata_hash, rows, cache):
    return {
        "kind": "PILOT_BOUNDARY_REVIEW_PACKET", "engineering_only": measurements["engineering_only"],
        "scientific_results": "NOT_RUN", "measurements_sha256": measurement_hash,
        "pilot_cache_sha256": measurements["primary_cache_sha256"],
        "pilot_cache_metadata_sha256": metadata_hash,
        "pilot_data_sha256": measurements["pilot_data_sha256"],
        "instructions": "For every row, inspect the decoded user span and both sampled token positions. "
                        "Accept only the last actual user-content token and the last generation-prefix token. "
                        "Copy the decision template to a new file; do not edit these measurement artifacts.",
        "rows": [{"row_id": row["row_id"], "prompt": row["prompt"], "prompt_sha256": row["prompt_sha256"],
                  "token_count": int(cache["token_lengths"][i]), "boundary_audit": cache["boundary_audit"][i]}
                 for i, row in enumerate(rows)],
    }


def measure_pilot(model, tokenizer, *, data_path, protocol, identity, output_dir,
                  device=None, engineering_only=False) -> dict:
    """Measure every reviewed pilot row and write a pending boundary-review packet.

    Production use requires actual CUDA parameters and identity/runtime agreement.
    Explicit CPU fixtures use ``engineering_only=True`` and nonqualifying artifact
    kinds. A fresh output directory is required. Failed numerical checks retain
    their quantitative artifacts and raise; extraction exceptions retain failure.json.
    """
    import numpy as np
    import torch
    from .cli import environment_versions

    if not isinstance(engineering_only, bool):
        raise ValueError("engineering_only must be an explicit boolean")
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError("pilot measurement requires a new output directory")
    rows, data_validation = _reviewed_pilot(data_path, protocol)
    data_hash = file_sha256(data_path)
    actual_environment = environment_versions()
    expected_identity = extraction_identity(protocol, canonical_hash(tokenizer.chat_template), actual_environment)
    if identity != expected_identity:
        raise ValueError("provided extraction identity differs from actual template, runtime environment, or protocol")
    if protocol["model"].get("software_versions") != actual_environment:
        raise ValueError("protocol software_versions must identify the actual measurement environment")
    if identity["batch_size"] != 1:
        raise ValueError("the measured pilot requires the declared primary batch size one")
    base = getattr(model, "model", model)
    if not hasattr(base, "layers") or not hasattr(base, "norm"):
        raise ValueError("pilot requires raw decoder blocks and a separate final normalization")
    if len(base.layers) != identity["num_blocks"]:
        raise ValueError("loaded decoder depth differs from the extraction identity")
    embedding = base.get_input_embeddings().weight
    if embedding.ndim != 2 or embedding.shape[1] != identity["hidden_size"]:
        raise ValueError("loaded hidden width differs from the extraction identity")
    parameters = [p for p in model.parameters() if p.is_floating_point()]
    expected_dtype = getattr(torch, identity["dtype"])
    if not parameters or any(p.dtype != expected_dtype for p in parameters):
        raise ValueError("loaded execution parameter dtype differs from the extraction identity")
    if any(p.device != embedding.device for p in parameters):
        raise ValueError("pilot supports a model on one actual device")
    if not engineering_only and embedding.device.type != "cuda":
        raise ValueError("production pilot requires CUDA; CPU fixtures need engineering_only=True")
    blocks = tuple(identity["extraction"]["raw_block_outputs"])
    final_block = identity["num_blocks"]
    if final_block not in blocks:
        raise ValueError("pilot raw-final verification requires the final block among declared readouts")
    maximum = identity["max_input_tokens"]
    encoded = [render_and_locate(tokenizer, row["prompt"], max_input_tokens=maximum) for row in rows]
    if len(rows) < 2:
        raise ValueError("pilot comparisons require all reviewed rows, including at least two inputs")
    # Snapshot exact supplied reviewed bytes; a copied run remains portable.
    target.mkdir(parents=True)
    snapshot = target / "reviewed-pilot.jsonl"
    with snapshot.open("xb") as stream:
        stream.write(Path(data_path).read_bytes())
    if file_sha256(snapshot) != data_hash or load_rows(snapshot) != rows:
        raise ValueError("reviewed pilot changed while the measurement was prepared")

    started = time.perf_counter()
    old_padding = tokenizer.padding_side
    norm_inputs = []
    cache_path = target / "pilot.npz"
    measurement_path = target / "measurements.json"

    def capture_norm_input(_module, inputs):
        index = len(norm_inputs)
        if index >= len(rows) or inputs[0].ndim != 3 or inputs[0].shape[0] != 1:
            raise ValueError("final-normalization audit did not observe exactly one primary row per forward")
        positions = [encoded[index][position] for position in POSITIONS]
        norm_inputs.append(inputs[0][0, positions].detach().float().cpu().numpy().copy())

    def extract(batch_size):
        return extract_rows(model, tokenizer, rows, blocks=blocks, max_input_tokens=maximum,
                            batch_size=batch_size, device=device)

    try:
        with extraction_runtime(protocol) as actual_runtime:
            tokenizer.padding_side = "right"
            handle = base.norm.register_forward_pre_hook(capture_norm_input)
            try:
                primary = extract(1)
            finally:
                handle.remove()
            _assert_output(primary, rows, identity)
            if len(norm_inputs) != len(rows):
                raise ValueError("raw-final audit omitted one or more reviewed pilot rows")
            final_index = blocks.index(final_block) * len(POSITIONS)
            final_vectors = primary["vectors"][:, final_index:final_index + len(POSITIONS), :]
            observed_norm_input = np.stack(norm_inputs)
            raw_final_match = bool(np.array_equal(final_vectors, observed_norm_input))
            raw_difference = float(np.max(np.abs(final_vectors.astype(np.float64) - observed_norm_input.astype(np.float64))))
            comparisons = {"repeat_batch_one": _compare(primary, extract(1), rows, identity)}
            for side in ("left", "right"):
                tokenizer.padding_side = side
                comparisons[f"batch_two_{side}"] = _compare(primary, extract(2), rows, identity)
        cache_identity = dict(copy.deepcopy(identity), split="pilot", data_sha256=data_hash)
        save_cache(cache_path, primary["vectors"], primary["row_ids"], primary["representations"], cache_identity,
                   token_lengths=primary["token_lengths"], boundary_audit=primary["boundary_audit"])
        passed = raw_final_match and all(value["passes"] for value in comparisons.values())
        measurements = {
            "schema_version": 1, "kind": _kind(engineering_only, "_MEASUREMENTS"),
            "engineering_only": engineering_only, "scientific_results": "NOT_RUN",
            "status": "AUTOMATED_CHECKS_PASS_BOUNDARY_REVIEW_PENDING" if passed else "NUMERICAL_CHECKS_FAILED",
            "created_at": datetime.now(timezone.utc).isoformat(), "producer_sha256": file_sha256(__file__),
            "extraction_identity": copy.deepcopy(identity), "actual_runtime": actual_runtime,
            "pilot_data_path": snapshot.name, "pilot_data_sha256": data_hash,
            "primary_cache_path": cache_path.name, "primary_cache_sha256": file_sha256(cache_path),
            "primary_cache_metadata_path": sidecar_path(cache_path).name,
            "primary_cache_metadata_sha256": file_sha256(sidecar_path(cache_path)),
            "comparison_row_ids": list(primary["row_ids"]), "representations": list(primary["representations"]),
            "shape": list(primary["vectors"].shape), "thresholds": dict(THRESHOLDS),
            "raw_final_block_matches_final_norm_input": raw_final_match,
            "raw_final_check": {"block": final_block, "row_ids": list(primary["row_ids"]),
                                "normalization_calls": len(norm_inputs), "maximum_absolute_difference": raw_difference},
            "comparisons": comparisons, "timing": primary["timing"], "memory": primary["memory"],
            "device": str(embedding.device), "data_validation": data_validation,
            "elapsed_seconds": time.perf_counter() - started,
            "elapsed_scope": "complete pilot measurement and artifact preparation after model loading",
            "boundary_packet_path": "boundary-review.json",
        }
        if embedding.device.type == "cuda":
            measurements["gpu"] = {"name": torch.cuda.get_device_name(embedding.device),
                                   "total_bytes": int(torch.cuda.get_device_properties(embedding.device).total_memory)}
        write_json_atomic(measurement_path, measurements)
        packet = _packet(measurements, file_sha256(measurement_path), measurements["primary_cache_metadata_sha256"], rows, primary)
        packet_path = target / "boundary-review.json"
        write_json_atomic(packet_path, packet)
        template = {
            "status": "TEMPLATE_NOT_COMPLETED", "engineering_only": engineering_only,
            "reviewer": None, "reviewed_at": None,
            "measurements_sha256": file_sha256(measurement_path),
            "pilot_cache_sha256": measurements["primary_cache_sha256"],
            "pilot_cache_metadata_sha256": measurements["primary_cache_metadata_sha256"],
            "boundary_packet_sha256": file_sha256(packet_path),
            "decisions": [{"row_id": row["row_id"], **{position: "pending" for position in POSITIONS}, "comment": None}
                          for row in rows],
        }
        write_json_atomic(target / "boundary-decisions.template.json", template)
        if not passed:
            raise ValueError(f"pilot numerical checks failed; retained measurements: {measurement_path}")
        return {"kind": _kind(engineering_only, "_MEASUREMENT_SUMMARY"),
                "status": measurements["status"], "rows": len(rows), "scientific_results": "NOT_RUN",
                "measurements_path": str(measurement_path), "boundary_packet_path": str(packet_path),
                "boundary_decisions_template_path": str(target / "boundary-decisions.template.json")}
    except Exception as exc:
        write_json_atomic(target / "failure.json", {
            "kind": _kind(engineering_only, "_MEASUREMENT_FAILURE"), "status": "FAIL",
            "scientific_results": "NOT_RUN", "error_type": type(exc).__name__, "error": str(exc),
            "extraction_identity": copy.deepcopy(identity), "pilot_data_sha256": data_hash,
            "row_ids": [row["row_id"] for row in rows], "elapsed_seconds": time.perf_counter() - started,
        })
        raise
    finally:
        tokenizer.padding_side = old_padding


def _artifact(measurement_path, measurements, role):
    reference, digest = measurements.get(role + "_path"), measurements.get(role + "_sha256")
    if not isinstance(reference, str) or not reference or not isinstance(digest, str):
        raise ValueError(f"measurement is missing its exact {role} artifact")
    path = _resolve_reference(measurement_path, reference)
    if file_sha256(path) != digest:
        raise ValueError(f"measured {role} artifact changed")
    return path


def _finite_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _check_measurements(measurements, cache, identity):
    ids = cache["row_ids"]
    if measurements.get("comparison_row_ids") != ids:
        raise ValueError("numerical comparisons must include every cached row in exact order")
    if measurements.get("representations") != cache["representations"] or measurements.get("shape") != list(cache["vectors"].shape):
        raise ValueError("measurement row/readout shape differs from its actual cache")
    if measurements.get("thresholds") != THRESHOLDS:
        raise ValueError("pilot numerical tolerances differ from the declared thresholds")
    raw = measurements.get("raw_final_check", {})
    if (measurements.get("raw_final_block_matches_final_norm_input") is not True
            or raw.get("row_ids") != ids or raw.get("normalization_calls") != len(ids)
            or raw.get("block") != identity["num_blocks"]
            or not _finite_number(raw.get("maximum_absolute_difference"))
            or raw.get("maximum_absolute_difference") != 0.0):
        raise ValueError("raw-final normalization-input validation is incomplete or failed")
    actual = measurements.get("actual_runtime", {})
    if actual.get("float32_matmul_precision") != "highest" or actual.get("cuda_matmul_allow_tf32") is not False:
        raise ValueError("measurement does not show the declared float32 precision policy")
    if identity["runtime"]["sdpa_backend"] == "math" and (
            actual.get("math_sdp_enabled") is not True or any(actual.get(key) is not False for key in
                ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled"))):
        raise ValueError("measurement does not show actual math-only attention")
    if set(measurements.get("comparisons", {})) != set(COMPARISONS):
        raise ValueError("all repeat and left/right batch comparisons are required")
    for name in COMPARISONS:
        values = measurements["comparisons"][name]
        relative, cosine = values.get("maximum_relative_l2"), values.get("minimum_cosine")
        if not all(_finite_number(value) for value in (relative, cosine)):
            raise ValueError(f"nonfinite or missing quantitative comparison: {name}")
        if not 0 <= relative <= THRESHOLDS["maximum_relative_l2"] or not THRESHOLDS["minimum_cosine"] <= cosine <= 1.0000001:
            raise ValueError(f"numerical tolerance failed: {name}")
        if (values.get("row_ids") != ids or values.get("representations") != cache["representations"]
                or values.get("shape") != list(cache["vectors"].shape)
                or [row.get("row_id") for row in values.get("per_row", [])] != ids
                or values.get("passes") is not True):
            raise ValueError(f"comparison omitted or changed reviewed pilot rows: {name}")
        per_row = values["per_row"]
        for row in per_row:
            absolute, row_relative, row_cosine = (row.get(key) for key in
                ("maximum_absolute_difference", "maximum_relative_l2", "minimum_cosine"))
            if (not all(_finite_number(value) for value in (absolute, row_relative, row_cosine))
                    or absolute < 0 or not 0 <= row_relative <= THRESHOLDS["maximum_relative_l2"]
                    or not THRESHOLDS["minimum_cosine"] <= row_cosine <= 1.0000001):
                raise ValueError(f"per-row numerical evidence is missing or failed: {name}")
        if (relative != max(row["maximum_relative_l2"] for row in per_row)
                or cosine != min(row["minimum_cosine"] for row in per_row)
                or values.get("maximum_absolute_difference") != max(row["maximum_absolute_difference"] for row in per_row)):
            raise ValueError(f"comparison summary differs from its per-row evidence: {name}")
    elapsed = measurements.get("elapsed_seconds")
    if not _finite_number(elapsed) or elapsed <= 0:
        raise ValueError("a positive finite measured runtime is required")


def _validated_report_fields(measurements_path, boundary_decisions_path, output_path, *,
                             protocol, engineering_only):
    if not isinstance(engineering_only, bool):
        raise ValueError("engineering_only must be an explicit boolean")
    measurements = read_json(measurements_path)
    if (measurements.get("kind") != _kind(engineering_only, "_MEASUREMENTS")
            or measurements.get("engineering_only") is not engineering_only):
        raise ValueError("measurement kind does not match the explicit production/engineering mode")
    if measurements.get("status") != "AUTOMATED_CHECKS_PASS_BOUNDARY_REVIEW_PENDING":
        raise ValueError("pilot automated measurements have not passed")
    if not engineering_only:
        gpu = measurements.get("gpu", {})
        if (not str(measurements.get("device", "")).startswith("cuda")
                or not isinstance(gpu.get("name"), str) or not gpu["name"].strip()
                or not _finite_number(gpu.get("total_bytes")) or gpu["total_bytes"] <= 0):
            raise ValueError("production pilot requires recorded actual CUDA hardware evidence")
    identity = measurements.get("extraction_identity", {})
    expected = extraction_identity(protocol, identity.get("template_sha256"), identity.get("environment"))
    if identity != expected or measurements.get("producer_sha256") != file_sha256(__file__):
        raise ValueError("measurement extraction or producer identity differs from the current implementation")
    data_path = _artifact(measurements_path, measurements, "pilot_data")
    cache_path = _artifact(measurements_path, measurements, "primary_cache")
    metadata_path = _artifact(measurements_path, measurements, "primary_cache_metadata")
    if metadata_path.resolve() != sidecar_path(cache_path).resolve():
        raise ValueError("measurement sidecar is not the selected-vector cache's actual metadata")
    rows, _ = _reviewed_pilot(data_path, protocol)
    cache = load_cache(cache_path, expected_identity=dict(identity, split="pilot", data_sha256=measurements["pilot_data_sha256"]))
    _assert_output(cache, rows, identity)
    _check_measurements(measurements, cache, identity)
    packet_path = _resolve_reference(measurements_path, measurements["boundary_packet_path"])
    expected_packet = _packet(measurements, file_sha256(measurements_path), file_sha256(metadata_path), rows, cache)
    if read_json(packet_path) != expected_packet:
        raise ValueError("boundary review packet differs from the exact measured data/cache")
    decisions = read_json(boundary_decisions_path)
    if decisions.get("status") != "COMPLETED":
        raise ValueError("boundary decisions must be explicitly COMPLETED by the human reviewer")
    if decisions.get("engineering_only") is not engineering_only:
        raise ValueError("boundary decisions must preserve the production/engineering evidence kind")
    for field, digest in {
        "measurements_sha256": file_sha256(measurements_path),
        "pilot_cache_sha256": file_sha256(cache_path),
        "pilot_cache_metadata_sha256": file_sha256(metadata_path),
        "boundary_packet_sha256": file_sha256(packet_path),
    }.items():
        if decisions.get(field) != digest:
            raise ValueError(f"boundary decisions do not identify the exact {field}")
    # Share the existing row-review identity/date policy; do not infer approval.
    if not _human_identifier(decisions.get("reviewer")) or not _iso_date(decisions.get("reviewed_at")):
        raise ValueError("boundary review needs an identified human and an actual ISO review date")
    entries = decisions.get("decisions")
    if (not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries)
            or len(entries) != len(rows)
            or [entry.get("row_id") for entry in entries] != cache["row_ids"]):
        raise ValueError("boundary decisions must explicitly cover every measured row in order")
    if any(entry.get(position) != "accepted" for entry in entries for position in POSITIONS):
        raise ValueError("both sampled boundaries must be explicitly accepted for every measured row")
    return {
        "stage": "PILOT_VALIDATED" if not engineering_only else "ENGINEERING_PILOT_VALIDATED",
        "kind": _kind(engineering_only, ""), "status": "PASS" if not engineering_only else "ENGINEERING_PASS",
        "engineering_only": engineering_only, "scientific_results": "NOT_RUN",
        "extraction_identity": identity, "elapsed_seconds": measurements["elapsed_seconds"],
        "row_ids": cache["row_ids"], "rows": len(rows),
        "pilot_data_path": _reference(data_path, output_path), "pilot_data_sha256": file_sha256(data_path),
        "pilot_cache_path": _reference(cache_path, output_path), "pilot_cache_sha256": file_sha256(cache_path),
        "pilot_cache_metadata_path": _reference(metadata_path, output_path), "pilot_cache_metadata_sha256": file_sha256(metadata_path),
        "measurements_path": _reference(measurements_path, output_path), "measurements_sha256": file_sha256(measurements_path),
        "boundary_packet_path": _reference(packet_path, output_path), "boundary_packet_sha256": file_sha256(packet_path),
        "boundary_review_path": _reference(boundary_decisions_path, output_path), "boundary_review_sha256": file_sha256(boundary_decisions_path),
        "boundary_reviewer": decisions["reviewer"], "boundary_reviewed_at": decisions["reviewed_at"],
        "checks": {name: True for name in ("human_reviewed_pilot", "boundary_review", "raw_block_check", "batch_comparison", "repeat_comparison")},
    }


def finalize_pilot(measurements_path, boundary_decisions_path, output_path, *,
                   protocol, engineering_only=False) -> dict:
    """Emit a qualifying report only after explicit complete human boundary review.

    A CPU engineering run can only finalize as ENGINEERING_ONLY_PILOT with status
    ENGINEERING_PASS, never PRETRAINED_PILOT/PASS. Input and output paths may live
    in different directories; all saved references are relative to the report.
    """
    if Path(output_path).exists() or Path(output_path).is_symlink():
        raise FileExistsError("pilot finalization requires a new report path")
    report = _record(_validated_report_fields(
        measurements_path, boundary_decisions_path, output_path,
        protocol=protocol, engineering_only=engineering_only,
    ))
    write_json_atomic(output_path, report)
    return report


def validate_pilot_report(report_path, *, protocol, engineering_only=False) -> dict:
    """Recheck all measurement and human-review artifacts without writing files."""
    stage = "ENGINEERING_PILOT_VALIDATED" if engineering_only else "PILOT_VALIDATED"
    report = verify_record(read_json(report_path), stage=stage)
    if not report.get("measurements_path") or not report.get("boundary_review_path"):
        raise ValueError("pilot report must bind measured artifacts and completed human boundary decisions")
    fields = _validated_report_fields(
        _resolve_reference(report_path, report["measurements_path"]),
        _resolve_reference(report_path, report["boundary_review_path"]), report_path,
        protocol=protocol, engineering_only=engineering_only,
    )
    payload = {key: value for key, value in report.items() if key not in {"created_at", "manifest_sha256"}}
    if payload != fields:
        raise ValueError("pilot report differs from its actual measured artifacts or boundary review")
    return report
