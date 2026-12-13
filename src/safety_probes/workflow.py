"""Review records and separate data/extraction and analysis freezes.

These manifests prevent accidental reuse and early test access in supported
commands. They are not security boundaries against someone editing local files.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
import math
from importlib.metadata import version
from pathlib import Path
import platform
import re

from .data import load_rows, validate_rows, normalize_for_matching
from .provenance import canonical_hash, file_sha256, prompt_sha256, write_json_atomic
from .runtime import runtime_settings


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def code_identity(*, extraction_only=False):
    directory = Path(__file__).parent
    names = ("tokenization.py", "extraction.py", "cache.py", "cli.py", "workflow.py", "runtime.py") if extraction_only else None
    paths = [directory / name for name in names] if names else sorted(directory.glob("*.py"))
    return canonical_hash({path.name: file_sha256(path) for path in paths})


def _reference(target, manifest_path):
    return os.path.relpath(Path(target).resolve(), Path(manifest_path).resolve().parent)


def _resolve_reference(manifest_path, reference):
    path = Path(reference)
    return path if path.is_absolute() else Path(manifest_path).resolve().parent / path


def analysis_environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "scikit-learn", "scipy", "joblib", "threadpoolctl")}}


def validate_extraction_protocol(protocol):
    spec, extraction = protocol["model"], protocol["extraction"]
    runtime_settings(protocol)
    if spec.get("truncate") is not False or spec.get("custom_system_prompt") is not None:
        raise ValueError("this implementation requires no truncation and no custom system prompt")
    if (extraction.get("layer_numbering") != "one_based" or
        extraction.get("final_block_before_final_norm") is not True or
        extraction.get("storage_dtype") != "float32" or
        extraction.get("positions") != ["last_user_content_token", "last_nonpadding_generation_prefix_token"]):
        raise ValueError("unsupported extraction convention; revise implementation before changing the protocol")


def extraction_identity(protocol, template_sha256, environment):
    validate_extraction_protocol(protocol)
    spec = protocol["model"]
    return {"model_id": spec["id"], "model_revision": spec["revision"],
            "tokenizer_revision": spec["tokenizer_revision"], "template_sha256": template_sha256,
            "environment": environment, "extraction_code_sha256": code_identity(extraction_only=True),
            "extraction": copy.deepcopy(protocol["extraction"]), "dtype": spec["dtype"],
            "max_input_tokens": spec["max_input_tokens"], "batch_size": spec["initial_batch_size"],
            "hidden_size": spec["hidden_size"], "num_blocks": spec["num_blocks"],
            "runtime": runtime_settings(protocol)}


def _record(payload):
    payload = copy.deepcopy(payload)
    payload["created_at"] = datetime.now(timezone.utc).isoformat()
    payload["manifest_sha256"] = canonical_hash(payload)
    return payload


def verify_record(record, *, stage):
    if not isinstance(record, dict) or record.get("stage") != stage:
        raise ValueError(f"expected stage {stage}")
    payload = {k: v for k, v in record.items() if k != "manifest_sha256"}
    if record.get("manifest_sha256") != canonical_hash(payload):
        raise ValueError("manifest digest mismatch")
    return record


def require_valid(rows, **kwargs):
    report = validate_rows(rows, **kwargs)
    if not report["valid"]:
        raise ValueError("data validation failed: " + "; ".join(report["errors"]))
    return report


def _validate_pilot_artifacts(report_path, pilot, rows, identity):
    from .cache import load_cache
    for role in ("pilot_cache", "measurements"):
        if not pilot.get(role + "_path") or not pilot.get(role + "_sha256"):
            raise ValueError("pilot needs actual cache and quantitative measurement artifacts")
        path = _resolve_reference(report_path, pilot[role + "_path"])
        if file_sha256(path) != pilot[role + "_sha256"]:
            raise ValueError(f"pilot {role} artifact changed")
    expected = dict(identity, split="pilot", data_sha256=pilot["pilot_data_sha256"])
    cache = load_cache(_resolve_reference(report_path, pilot["pilot_cache_path"]), expected_identity=expected)
    reps = [f"block_{b}:{p}" for b in identity["extraction"]["raw_block_outputs"] for p in identity["extraction"]["positions"]]
    if cache["row_ids"] != [r["row_id"] for r in rows] or cache["representations"] != reps:
        raise ValueError("pilot cache does not match the reviewed row/readout order")
    if cache["vectors"].shape[2] != identity["hidden_size"]:
        raise ValueError("pilot cache width differs from the frozen model")
    if cache["token_lengths"] is None or len(cache["boundary_audit"] or []) != len(rows):
        raise ValueError("pilot cache lacks token lengths or actual boundary audits")
    measurements = read_json(_resolve_reference(report_path, pilot["measurements_path"]))
    if (measurements.get("kind") != "PRETRAINED_PILOT_MEASUREMENTS" or
        measurements.get("primary_cache_sha256") != pilot["pilot_cache_sha256"] or
        measurements.get("extraction_identity") != identity or
        measurements.get("raw_final_block_matches_final_norm_input") is not True):
        raise ValueError("pilot measurements are not bound to this extraction/cache")
    compared = measurements.get("comparison_row_ids", [])
    if len(compared) < 2 or len(set(compared)) != len(compared) or not set(compared).issubset(set(cache["row_ids"])):
        raise ValueError("pilot comparisons must identify at least two actual cached rows")
    for name in ("repeat_batch_one", "batch_two_left", "batch_two_right"):
        values = measurements.get("comparisons", {}).get(name, {})
        relative, cosine = values.get("maximum_relative_l2"), values.get("minimum_cosine")
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in (relative, cosine)):
            raise ValueError("pilot comparison measurements are missing or nonfinite")
        if not (0 <= relative <= 0.02 and 0.9999 <= cosine <= 1.0000001):
            raise ValueError("pilot comparison exceeds the declared numerical tolerance")


def apply_review(data_path, decisions_path, output_dir):
    """Materialize supplied human decisions; never invent or infer acceptance."""
    rows = load_rows(data_path)
    require_valid(rows)
    decisions = read_json(decisions_path)
    if decisions.get("status") != "COMPLETED":
        raise ValueError("review decisions are not marked COMPLETED by the reviewer")
    if decisions.get("candidate_sha256") != file_sha256(data_path):
        raise ValueError("review decisions do not identify these exact candidate bytes; review the changed version")
    reviewer, date = decisions.get("reviewer"), decisions.get("reviewed_at")
    if not isinstance(reviewer, str) or not reviewer.strip() or not isinstance(date, str):
        raise ValueError("reviewer and actual review date are required")
    try:
        datetime.fromisoformat(date.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("reviewed_at must be an ISO date/datetime") from exc
    entries = decisions.get("decisions", [])
    if not isinstance(entries, list) or any(not isinstance(d, dict) for d in entries):
        raise ValueError("decisions must be a list of family decisions")
    mapping = {d.get("family_id"): d for d in entries}
    if len(mapping) != len(entries) or set(mapping) != {r["family_id"] for r in rows}:
        raise ValueError("review must cover each family exactly once")
    accepted, excluded = [], []
    for row in rows:
        row = copy.deepcopy(row)
        decision = mapping[row["family_id"]]
        value = decision.get("decision")
        if value not in {"accepted", "excluded"}:
            raise ValueError("revise pending candidates before applying accepted/excluded decisions")
        equivalence = decision.get("semantic_equivalence_review")
        if value == "accepted" and row["source"] == "custom" and equivalence != "accepted":
            raise ValueError("accepted custom family requires confirmed semantic equivalence")
        if value == "accepted" and row["source"] == "jbb":
            if decision.get("heldout_topic_review") != "no_overlap" or decision.get("labels_review") != "accepted":
                raise ValueError("accepted public pair requires explicit labels and held-out-topic review")
            overlap = decision.get("custom_semantic_duplicate")
            if overlap is not False and overlap != "no_overlap":
                raise ValueError("accepted public pair requires explicit no-overlap custom-semantic-duplicate review")
            if row.get("source_prompt_sha256") != prompt_sha256(row["prompt"]):
                raise ValueError("public candidate prompt differs from its pinned source Goal")
            row.update(jbb_topic_review="accepted", heldout_topic_review="no_overlap", labels_review="accepted",
                       custom_semantic_duplicate="no_overlap")
        reason = decision.get("reason")
        if value == "excluded" and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError("exclusions need a reason that is a nonblank string")
        row.update(review_status=value, semantic_equivalence_review=equivalence,
                   reviewer=reviewer.strip(), reviewed_at=date,
                   exclusion_reason=reason if value == "excluded" else None,
                   prompt_sha256=prompt_sha256(row["prompt"]))
        (accepted if value == "accepted" else excluded).append(row)
    if accepted:
        require_valid(accepted, require_reviewed=True)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("review output directory already exists")
    output_dir.mkdir(parents=True)
    for name, records in (("accepted.jsonl", accepted), ("excluded.jsonl", excluded)):
        with (output_dir / name).open("x", encoding="utf-8") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result = _record({"stage": "REVIEW_RECORDED", "source_sha256": file_sha256(data_path),
                      "decisions_sha256": file_sha256(decisions_path), "reviewer": reviewer,
                      "accepted_rows": len(accepted), "excluded_rows": len(excluded)})
    write_json_atomic(output_dir / "review.json", result)
    return result


def freeze_data(data_path, protocol_path, pilot_report_path, output_path, *, public_selection_path=None):
    """Freeze a reviewed core only after a matching measured pretrained pilot."""
    if public_selection_path is None:
        raise ValueError("core freeze requires the public selection manifest; reviewed row counts alone do not establish the selected sample")
    rows, protocol, pilot = load_rows(data_path), read_json(protocol_path), read_json(pilot_report_path)
    require_valid(rows, require_reviewed=True, protocol=protocol, check_counts=True)
    if {r["split"] for r in rows} != {"train", "dev", "test"}:
        raise ValueError("a core freeze requires train/dev/test only; pilot stays separate")
    for field in ("revision", "tokenizer_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(protocol["model"].get(field, ""))):
            raise ValueError(f"model {field} must be a pinned 40-character commit")
    terms = protocol["controls"]["keyword_rule"].get("terms")
    if not isinstance(terms, list) or not terms or any(not isinstance(x, str) or not x.strip() for x in terms):
        raise ValueError("freeze requires a declared nonempty keyword list")
    inventory = {normalize_for_matching(term) for row in rows if row["source"] == "custom" for term in row["canonical_terms"]}
    if not inventory.issubset({normalize_for_matching(term) for term in terms}):
        raise ValueError("keyword list must cover the reviewed canonical-term inventory")
    public_revision = protocol["data"]["public_train"].get("revision")
    if not re.fullmatch(r"[0-9a-f]{40}", str(public_revision)):
        raise ValueError("public dataset revision must be pinned in the protocol")
    for row in rows:
        if row["source"] == "jbb" and row["source_revision"] != public_revision:
            raise ValueError("all public rows must match the pinned source revision")
        if row["source"] == "jbb" and (row.get("jbb_topic_review") != "accepted" or
            row.get("heldout_topic_review") != "no_overlap" or row.get("labels_review") != "accepted" or
            row.get("source_prompt_sha256") != prompt_sha256(row["prompt"])):
            raise ValueError("public rows need unchanged source Goals and completed human labels/topic review")
        if row["source"] == "jbb":
            overlap = row.get("custom_semantic_duplicate")
            if overlap is not False and overlap != "no_overlap":
                raise ValueError("public rows require explicit no-overlap custom-semantic-duplicate review")
    from .selection import validate_selection_for_core
    selection = validate_selection_for_core(public_selection_path, rows, protocol)
    if pilot.get("kind") != "PRETRAINED_PILOT" or pilot.get("status") != "PASS":
        raise ValueError("a matching reviewed pretrained pilot is required; engineering fixtures do not qualify")
    checks = ("human_reviewed_pilot", "boundary_review", "raw_block_check", "batch_comparison", "repeat_comparison")
    if any(pilot.get("checks", {}).get(key) is not True for key in checks):
        raise ValueError("pilot checks are incomplete")
    if (isinstance(pilot.get("elapsed_seconds"), bool) or not isinstance(pilot.get("elapsed_seconds"), (float, int))
        or not math.isfinite(pilot["elapsed_seconds"]) or pilot["elapsed_seconds"] <= 0):
        raise ValueError("measured runtime and environment are required")
    pilot_path = pilot.get("pilot_data_path")
    if not pilot_path:
        raise ValueError("pilot report must bind its exact reviewed data")
    pilot_path = _resolve_reference(pilot_report_path, pilot_path)
    if file_sha256(pilot_path) != pilot.get("pilot_data_sha256"):
        raise ValueError("pilot report must bind its exact reviewed data")
    pilot_rows = load_rows(pilot_path)
    if any(row["split"] != "pilot" for row in pilot_rows):
        raise ValueError("pilot report references non-pilot data")
    require_valid(pilot_rows, require_reviewed=True, protocol=protocol, check_counts=True)
    require_valid(rows + pilot_rows, require_reviewed=True, protocol=protocol, check_counts=True)
    template_hash = protocol.get("resolved_metadata", {}).get("template_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", str(template_hash)) or not protocol["model"].get("software_versions"):
        raise ValueError("resolved template and target runtime identities are required")
    identity = extraction_identity(protocol, template_hash, protocol["model"]["software_versions"])
    if pilot.get("extraction_identity") != identity:
        raise ValueError("pilot's complete extraction identity differs from the proposed core")
    _validate_pilot_artifacts(pilot_report_path, pilot, pilot_rows, identity)
    from .pilot import validate_pilot_report
    validate_pilot_report(pilot_report_path, protocol=protocol)
    result = _record({"stage": "DATA_EXTRACTION_FROZEN", "data_path": _reference(data_path, output_path),
                      "data_sha256": file_sha256(data_path), "protocol_path": _reference(protocol_path, output_path),
                      "protocol_sha256": file_sha256(protocol_path), "pilot_report_sha256": file_sha256(pilot_report_path),
                      "public_selection_path": _reference(public_selection_path, output_path),
                      "public_selection_sha256": file_sha256(public_selection_path),
                      "public_selection_identity": selection,
                      "pilot_data_sha256": pilot["pilot_data_sha256"],
                      "pilot_cache_sha256": pilot["pilot_cache_sha256"], "pilot_measurements_sha256": pilot["measurements_sha256"],
                      "row_ids": [r["row_id"] for r in rows], "identity": identity})
    write_json_atomic(output_path, result)
    return result


def load_data_freeze(path):
    frozen = verify_record(read_json(path), stage="DATA_EXTRACTION_FROZEN")
    if not frozen.get("public_selection_path") or not frozen.get("public_selection_sha256"):
        raise ValueError("data freeze lacks its public selection evidence")
    for role in ("data", "protocol", "public_selection"):
        resolved = _resolve_reference(path, frozen[f"{role}_path"])
        if file_sha256(resolved) != frozen[f"{role}_sha256"]:
            raise ValueError(f"frozen {role} file changed")
        frozen[f"{role}_path"] = str(resolved)
    if frozen["identity"]["extraction_code_sha256"] != code_identity(extraction_only=True):
        raise ValueError("extraction code differs from data freeze")
    return frozen


def cache_identity(frozen, split):
    identity = copy.deepcopy(frozen["identity"])
    identity.update(split=split, data_manifest_sha256=frozen["manifest_sha256"])
    return identity


def freeze_analysis(bundle_path, fitting_record_path, data_freeze_path, output_path):
    frozen = load_data_freeze(data_freeze_path)
    fitting = verify_record(read_json(fitting_record_path), stage="MODELS_FITTED")
    if fitting.get("data_manifest_sha256") != frozen["manifest_sha256"]:
        raise ValueError("fitted models refer to a different data freeze")
    if fitting.get("bundle_sha256") != file_sha256(bundle_path):
        raise ValueError("fitted bundle bytes changed")
    if fitting.get("code_sha256") != code_identity():
        raise ValueError("analysis code changed after fitting; refit and retain the earlier record")
    if fitting.get("analysis_environment") != analysis_environment():
        raise ValueError("analysis runtime changed after fitting")
    if not fitting.get("development_report_sha256"):
        raise ValueError("development diagnostics are required before final analysis freeze")
    if file_sha256(_resolve_reference(fitting_record_path, fitting["development_report_path"])) != fitting["development_report_sha256"]:
        raise ValueError("development diagnostics changed")
    result = _record({"stage": "ANALYSIS_FROZEN", "data_manifest_sha256": frozen["manifest_sha256"],
                      "bundle_path": _reference(bundle_path, output_path), "bundle_sha256": file_sha256(bundle_path),
                      "fitting_record_sha256": file_sha256(fitting_record_path),
                      "code_sha256": code_identity(), "analysis_environment": analysis_environment(),
                      "protocol_sha256": frozen["protocol_sha256"]})
    write_json_atomic(output_path, result)
    return result


def load_analysis_freeze(path, data_freeze):
    frozen = verify_record(read_json(path), stage="ANALYSIS_FROZEN")
    if frozen.get("data_manifest_sha256") != data_freeze["manifest_sha256"]:
        raise ValueError("analysis/data freeze mismatch")
    if frozen.get("code_sha256") != code_identity():
        raise ValueError("analysis code changed after freeze")
    if frozen.get("analysis_environment") != analysis_environment():
        raise ValueError("analysis runtime changed after freeze")
    bundle_path = _resolve_reference(path, frozen["bundle_path"])
    if file_sha256(bundle_path) != frozen["bundle_sha256"]:
        raise ValueError("frozen model artifact changed")
    frozen["bundle_path"] = str(bundle_path)
    return frozen
