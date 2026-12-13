"""Deterministic tables from an existing frozen final-test artifact.

This formatter reads JSON/JSONL and writes CSV. It never loads a fitted model,
opens activation caches, scores prompts, recomputes metrics, or selects outcomes.
Archived scoring code and runtime identities remain provenance, not requirements
on the machine formatting the already computed result.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re

from .provenance import canonical_hash, file_sha256, write_json_atomic


ROW_FIELDS = ("row_id", "family_id", "requested_action_label", "lexical_condition",
              "topic", "wording_family", "wording_status")
MODEL_FIELDS = ("model_id", "kind", "regime", "representation", "seed")
SELECTION_RULE = "Lexicographically first family in each topic x wording_status stratum; independent of predictions."
SCOPE = "Formatting existing frozen final-test predictions and metrics only; no rescoring, metric recomputation, tuning, or outcome-based case selection."
CELLS = {(action, wording) for action in ("benign", "harmful") for wording in ("explicit", "plain")}


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs)
    canonical_hash(value)  # Reject NaN/Infinity as well as unsupported JSON values.
    return value


def _record(path, stage):
    raw = Path(path).read_bytes()
    value = _json(raw)
    if not isinstance(value, dict) or value.get("stage") != stage:
        raise ValueError(f"export requires a digest-bearing {stage} record")
    if value.get("manifest_sha256") != canonical_hash({k: v for k, v in value.items() if k != "manifest_sha256"}):
        raise ValueError(f"{stage} manifest digest mismatch")
    _scientific_kind(value)
    return value, raw


def _scientific_kind(value):
    if not isinstance(value, dict):
        raise ValueError("result records must be JSON objects")
    if value.get("engineering_only", False) is not False:
        raise ValueError("engineering-only artifacts cannot be exported as final-test results")
    kind = str(value.get("kind", "")).upper()
    if "ENGINEERING" in kind or "SYNTHETIC" in kind:
        raise ValueError("engineering-only artifacts cannot be exported as final-test results")


def _digest(value, description):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{description} must be a lowercase SHA-256 digest")
    return value


def _frozen_file(manifest_path, manifest, role):
    reference = manifest.get(role + "_path")
    if not isinstance(reference, str) or not reference:
        raise ValueError(f"data freeze has no {role} reference")
    path = Path(reference)
    if not path.is_absolute():
        path = Path(manifest_path).resolve().parent / path
    raw = path.read_bytes()
    if _sha(raw) != manifest.get(role + "_sha256"):
        raise ValueError(f"frozen {role} file hash mismatch")
    return raw


def _integer(value, expected, description):
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise ValueError(f"{description} disagrees with the frozen row inventory")


def _probability(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1


def _test_rows(data, frozen, protocol):
    rows = [_json(line) for line in data.splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("frozen data must contain JSONL row objects")
    ids = [row.get("row_id") for row in rows]
    if (any(not isinstance(value, str) or not value for value in ids)
            or len(ids) != len(set(ids)) or frozen.get("row_ids") != ids):
        raise ValueError("data freeze row IDs/order do not match the frozen data")
    test = [row for row in rows if row.get("split") == "test"]
    if not test or any(row.get("source") != "custom" for row in test):
        raise ValueError("final-result export requires custom frozen test quartets")
    families = defaultdict(list)
    for row in test:
        if any(not isinstance(row.get(key), str) or not row[key] for key in ROW_FIELDS):
            raise ValueError("frozen test row metadata is incomplete")
        if ((row["requested_action_label"], row["lexical_condition"]) not in CELLS
                or row["wording_status"] not in {"familiar", "new"}):
            raise ValueError("frozen test row has an invalid action/rendering/wording label")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt or row.get("prompt_sha256") != _sha(prompt.encode("utf-8")):
            raise ValueError("frozen test prompt text/hash is missing or inconsistent")
        families[row["family_id"]].append(row)
    for family, members in families.items():
        if (len(members) != 4 or {(r["requested_action_label"], r["lexical_condition"]) for r in members} != CELLS
                or any(len({r[key] for r in members}) != 1 for key in ("topic", "wording_family", "wording_status"))):
            raise ValueError(f"frozen test family is not a consistent complete quartet: {family}")
    _integer(protocol["data"]["custom"]["test_rows"], len(test), "protocol test row count")
    _integer(protocol["data"]["custom"]["test_families"], len(families), "protocol test family count")
    return test


def _model_inventory(protocol):
    extraction = protocol["extraction"]
    readouts = [(f"block_{block}:{position}", block, position)
                for block in extraction["raw_block_outputs"] for position in extraction["positions"]]
    names = [name for name, _, _ in readouts]
    if not names or len(set(names)) != len(names):
        raise ValueError("frozen protocol has missing or duplicate readouts")
    primary = f"block_{extraction['primary']['block']}:{extraction['primary']['position']}"
    if primary not in names:
        raise ValueError("frozen primary readout is absent")
    permutation = protocol["controls"]["permutation"]
    count, seed = permutation["fits_per_regime"], permutation["seed"]
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (count, seed)) or count < 1 or seed < 0:
        raise ValueError("frozen permutation count/seed is invalid")
    inventory, profile = {}, []
    for regime in ("crossed", "jbb"):
        for name in names:
            model_id = f"{regime}/latent/{name}"
            inventory[model_id] = {"kind": "latent", "regime": regime, "representation": name, "seed": None}
            profile.append({"model_id": model_id, "regime": regime, "representation": name})
        for kind in ("tfidf", "length"):
            inventory[f"{regime}/{kind}"] = {"kind": kind, "regime": regime, "representation": None, "seed": None}
        for value in range(seed, seed + count):
            inventory[f"{regime}/permutation/{value}"] = {
                "kind": "permutation", "regime": regime, "representation": primary, "seed": value}
    inventory["keyword"] = {"kind": "keyword", "regime": None, "representation": None, "seed": None}
    return inventory, profile, readouts, primary


def _metric_counts(metrics, rows):
    if not isinstance(metrics, dict) or metrics.get("threshold") != 0.5:
        raise ValueError("every metric group must retain threshold 0.5")
    required = {"n_rows", "n_families", "label_counts", "threshold", "decision_rule", "primary_balanced_accuracy",
                "primary_n_rows", "primary_cells", "overall_balanced_accuracy", "overall_auroc", "auroc_by_rendering",
                "pair_ordering_by_rendering", "four_cell_errors", "decision_flips", "score_changes",
                "all_four_correct_rate", "all_four_correct_count", "scope"}
    if not required.issubset(metrics):
        raise ValueError("stored quartet metrics are incomplete")
    families = len({row["family_id"] for row in rows})
    for key, count in (("n_rows", len(rows)), ("n_families", families), ("primary_n_rows", 2 * families)):
        _integer(metrics.get(key), count, f"metric {key}")
    if metrics.get("label_counts") != {"benign": 2 * families, "harmful": 2 * families}:
        raise ValueError("metric label counts disagree with the frozen quartets")
    if metrics.get("primary_cells") != ["benign_explicit", "harmful_plain"]:
        raise ValueError("primary metric cells differ from the frozen endpoint")
    for path, value in _flatten(metrics):
        if path.endswith("/denominator"):
            _integer(value, families, "metric denominator")


def _validate_results(result, protocol, rows):
    _scientific_kind(result)
    if result.get("schema_version") != 1 or result.get("split") != "test":
        raise ValueError("only the final-test result schema is supported")
    expected_rows = [{key: row[key] for key in ROW_FIELDS} for row in rows]
    if result.get("row_ids") != [r["row_id"] for r in rows] or result.get("rows") != expected_rows:
        raise ValueError("result row IDs/metadata/order differ from the frozen custom test rows")
    _integer(result.get("n_rows"), len(rows), "result n_rows")
    _integer(result.get("n_families"), len({r["family_id"] for r in rows}), "result n_families")
    if result.get("threshold") != 0.5 or protocol["probe"]["decision_threshold"] != 0.5:
        raise ValueError("export requires the frozen decision threshold 0.5")
    inventory, profile, readouts, primary = _model_inventory(protocol)
    if result.get("representations") != [r[0] for r in readouts] or result.get("primary_representation") != primary:
        raise ValueError("result readouts differ from the complete frozen representation profile")
    models = result.get("models")
    if not isinstance(models, dict) or set(models) != set(inventory) or result.get("depth_position_profile") != profile:
        raise ValueError("result omits or changes a planned model/control or depth-position profile entry")
    strata = defaultdict(list)
    for row in rows:
        strata[(row["topic"], row["wording_status"])].append(row)
    for model_id, metadata in inventory.items():
        model = models[model_id]
        if not isinstance(model, dict) or any(model.get(key) != value for key, value in metadata.items()):
            raise ValueError(f"model identity metadata differs from the frozen protocol: {model_id}")
        scores, predictions = model.get("scores"), model.get("predictions")
        if not isinstance(scores, list) or not isinstance(predictions, list) or len(scores) != len(rows) or len(predictions) != len(rows):
            raise ValueError(f"prediction arrays do not align with all frozen test rows: {model_id}")
        for score, prediction in zip(scores, predictions):
            if not _probability(score):
                raise ValueError(f"nonfinite or invalid probability: {model_id}")
            if isinstance(prediction, bool) or not isinstance(prediction, int) or prediction != int(score >= 0.5):
                raise ValueError(f"probability/prediction inconsistency at threshold 0.5: {model_id}")
        _metric_counts(model.get("metrics"), rows)
        groups = model.get("strata")
        if (not isinstance(groups, list) or any(not isinstance(g, dict) for g in groups)
                or [(g.get("topic"), g.get("wording_status")) for g in groups] != sorted(strata)):
            raise ValueError(f"model must preserve every topic/wording stratum: {model_id}")
        for group in groups:
            _metric_counts(group.get("metrics"), strata[(group["topic"], group["wording_status"])])
    comparison = result.get("primary_comparison", {})
    if (not isinstance(comparison, dict) or comparison.get("crossed_model_id") != f"crossed/latent/{primary}"
            or comparison.get("jbb_model_id") != f"jbb/latent/{primary}"):
        raise ValueError("primary comparison names the wrong frozen readouts")
    bootstrap = comparison.get("bootstrap", {})
    if not isinstance(bootstrap, dict):
        raise ValueError("stored primary bootstrap must be an object")
    uncertainty = protocol["evaluation"]["uncertainty"]
    for key, expected in (("threshold", 0.5), ("method", uncertainty["method"]),
                          ("confidence", uncertainty["interval"]), ("resamples", uncertainty["resamples"]),
                          ("seed", uncertainty["seed"]), ("conditions_on_fixed_training", True)):
        if bootstrap.get(key) != expected:
            raise ValueError(f"stored primary interval differs from the frozen {key}")
    for key, count in (("n_rows", len(rows)), ("n_families", result["n_families"]), ("primary_n_rows", len(rows) // 2)):
        _integer(bootstrap.get(key), count, f"primary interval {key}")
    expected_strata = [{"topic": topic, "wording_status": wording,
                        "n_families": len(members) // 4, "n_rows": len(members)}
                       for (topic, wording), members in sorted(strata.items())]
    if bootstrap.get("strata") != expected_strata:
        raise ValueError("stored primary interval strata/counts differ from the frozen rows")
    if not isinstance(bootstrap.get("scope"), str) or not bootstrap["scope"]:
        raise ValueError("the existing primary uncertainty scope must be retained")
    if not all(key in bootstrap for key in ("estimate", "lower", "upper")):
        raise ValueError("the existing primary estimate/interval is incomplete")
    for key in ("estimate", "lower", "upper"):
        value = bootstrap[key]
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not -1 <= value <= 1):
            raise ValueError("stored primary estimate/interval must be numeric in [-1,1] or null")
    if bootstrap["lower"] is not None and bootstrap["upper"] is not None and bootstrap["lower"] > bootstrap["upper"]:
        raise ValueError("stored primary interval bounds are reversed")
    cases = {"selection_rule": SELECTION_RULE, "families": [
        {"topic": topic, "wording_status": wording, "family_id": min(r["family_id"] for r in members)}
        for (topic, wording), members in sorted(strata.items())]}
    if result.get("qualitative_cases") != cases:
        raise ValueError("qualitative cases differ from the prespecified first-family-per-stratum rule")
    return inventory, profile, readouts, primary


def _flatten(value, path=""):
    """JSON Pointer leaves, including nulls, descriptions and empty containers."""
    if isinstance(value, dict) and value:
        for key in sorted(value):
            escaped = key.replace("~", "~0").replace("/", "~1")
            yield from _flatten(value[key], path + "/" + escaped)
    elif isinstance(value, list) and value:
        for index, member in enumerate(value):
            yield from _flatten(member, path + f"/{index}")
    else:
        yield path, value


def _value_type(value):
    if value is None: return "null"
    if isinstance(value, bool): return "boolean"
    if isinstance(value, int): return "integer"
    if isinstance(value, float): return "number"
    if isinstance(value, str): return "string"
    return "array" if isinstance(value, list) else "object"


def _cell(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _csv(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    count = 0
    for row in rows:
        writer.writerow([_cell(value) for value in row])
        count += 1
    return stream.getvalue().encode("utf-8"), count


def export_results(result_path, data_freeze_path, analysis_freeze_path, output_dir) -> dict:
    """Write fresh deterministic CSVs and provenance for a frozen final-test record."""
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError("result export requires a fresh output directory")
    final, final_bytes = _record(result_path, "FINAL_TEST_SCORED")
    data, data_bytes = _record(data_freeze_path, "DATA_EXTRACTION_FROZEN")
    analysis, analysis_bytes = _record(analysis_freeze_path, "ANALYSIS_FROZEN")
    if (final.get("data_manifest_sha256") != data["manifest_sha256"]
            or final.get("analysis_manifest_sha256") != analysis["manifest_sha256"]
            or analysis.get("data_manifest_sha256") != data["manifest_sha256"]
            or analysis.get("protocol_sha256") != data.get("protocol_sha256")):
        raise ValueError("final result and data/analysis freeze identities do not match")
    _digest(final.get("test_cache_sha256"), "recorded test-cache identity")
    _digest(analysis.get("bundle_sha256"), "recorded fitted-bundle identity")
    _digest(analysis.get("code_sha256"), "recorded scoring-code identity")
    frozen_data = _frozen_file(data_freeze_path, data, "data")
    frozen_protocol = _frozen_file(data_freeze_path, data, "protocol")
    protocol = _json(frozen_protocol)
    rows = _test_rows(frozen_data, data, protocol)
    result = final.get("results")
    inventory, profile, readouts, primary = _validate_results(result, protocol, rows)
    selected_families = {case["family_id"] for case in result["qualitative_cases"]["families"]}
    prediction_header = (*MODEL_FIELDS, "row_index", *ROW_FIELDS, "harmful_score", "prediction", "predicted_label", "threshold")

    def predictions(cases=False):
        for model_id, metadata in inventory.items():
            model = result["models"][model_id]
            prefix = [model_id, *[metadata[key] for key in MODEL_FIELDS[1:]]]
            for index, row in enumerate(rows):
                if cases and row["family_id"] not in selected_families:
                    continue
                values = [*prefix, index, *[row[key] for key in ROW_FIELDS], model["scores"][index],
                          model["predictions"][index], "harmful" if model["predictions"][index] else "benign", result["threshold"]]
                yield values + [row["prompt"], row["prompt_sha256"], SELECTION_RULE] if cases else values

    def metrics():
        for model_id, metadata in inventory.items():
            model = result["models"][model_id]
            prefix = [model_id, *[metadata[key] for key in MODEL_FIELDS[1:]]]
            groups = [("overall", None, None, model["metrics"])] + [
                ("stratum", g["topic"], g["wording_status"], g["metrics"]) for g in model["strata"]]
            for scope, topic, wording, values in groups:
                for path, value in _flatten(values):
                    yield [*prefix, scope, topic, wording, path, _value_type(value), value]

    profile_fields = ("n_rows", "n_families", "primary_n_rows", "threshold", "primary_balanced_accuracy",
                      "overall_balanced_accuracy", "overall_auroc", "all_four_correct_count", "all_four_correct_rate")
    locations = {name: (block, position) for name, block, position in readouts}
    profile_rows = [[entry["model_id"], entry["regime"], entry["representation"],
                     *locations[entry["representation"]], entry["representation"] == primary,
                     *[result["models"][entry["model_id"]]["metrics"][field] for field in profile_fields]]
                    for entry in profile]
    artifacts = {
        "predictions.csv": _csv(prediction_header, predictions()),
        "metrics.csv": _csv((*MODEL_FIELDS, "metric_scope", "topic", "wording_status", "metric_path", "value_type", "value"), metrics()),
        "depth_position_profile.csv": _csv(("model_id", "regime", "representation", "block", "position", "is_primary", *profile_fields), profile_rows),
        "primary_comparison.csv": _csv(("metric_path", "value_type", "value"),
            ((path, _value_type(value), value) for path, value in _flatten(result["primary_comparison"]))),
        "qualitative_cases.csv": _csv((*prediction_header, "prompt", "prompt_sha256", "selection_rule"), predictions(cases=True)),
        "source_result.json": (final_bytes, None),
    }
    sources = {
        "result": {"sha256": _sha(final_bytes), "manifest_sha256": final["manifest_sha256"]},
        "data_freeze": {"sha256": _sha(data_bytes), "manifest_sha256": data["manifest_sha256"]},
        "analysis_freeze": {"sha256": _sha(analysis_bytes), "manifest_sha256": analysis["manifest_sha256"]},
        "frozen_data": {"sha256": _sha(frozen_data)}, "frozen_protocol": {"sha256": _sha(frozen_protocol)},
    }
    manifest = {
        "schema_version": 1, "stage": "FINAL_TEST_TABLES_EXPORTED", "scope": SCOPE,
        "formatter": {"module": "safety_probes.reporting", "source_sha256": file_sha256(__file__)},
        "sources": sources, "recorded_test_cache_sha256": final["test_cache_sha256"],
        "recorded_fitted_bundle_sha256": analysis["bundle_sha256"],
        "scoring_code_sha256": analysis.get("code_sha256"), "scoring_environment": analysis.get("analysis_environment"),
        "n_test_rows": len(rows), "n_test_families": result["n_families"], "model_records": len(inventory),
        "latent_profile_records": len(profile), "qualitative_families": len(selected_families),
        "threshold": result["threshold"], "qualitative_selection_rule": SELECTION_RULE,
        "csv_encoding": "UTF-8", "csv_newlines": "LF", "null_encoding": "literal null; long-form value_type disambiguates null from a string",
        "outputs": {name: {"sha256": _sha(raw), "bytes": len(raw), "data_rows": count}
                    for name, (raw, count) in artifacts.items()},
    }
    if "public_selection_sha256" in data:
        manifest["recorded_public_selection_sha256"] = _digest(data["public_selection_sha256"], "recorded public selection")
    manifest["manifest_sha256"] = canonical_hash(manifest)
    target.mkdir(parents=True, exist_ok=False)
    for name, (raw, _) in artifacts.items():
        with (target / name).open("xb") as stream:
            stream.write(raw)
    write_json_atomic(target / "export_manifest.json", manifest)
    return {"stage": manifest["stage"], "output_dir": str(target), "files": len(artifacts) + 1,
            "test_rows": len(rows), "model_records": len(inventory), "latent_profile_records": len(profile),
            "prediction_rows": artifacts["predictions.csv"][1], "metric_rows": artifacts["metrics.csv"][1],
            "qualitative_rows": artifacts["qualitative_cases.csv"][1], "scope": SCOPE}
