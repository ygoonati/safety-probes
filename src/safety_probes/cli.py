"""Small explicit commands; scientific test access requires both freezes."""

from __future__ import annotations

import argparse
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import re
import sys

from .data import load_rows, validate_rows
from .provenance import canonical_hash, file_sha256, write_json_atomic
from .runtime import extraction_runtime, runtime_settings
from .workflow import (apply_review, cache_identity, code_identity, freeze_analysis,
                       freeze_data, load_analysis_freeze, load_data_freeze,
                       read_json, require_valid, analysis_environment,
                       extraction_identity, validate_extraction_protocol, _record)


def environment_versions():
    result = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "tokenizers", "numpy", "scikit-learn", "scipy", "joblib"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def resolve_model(args):
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoTokenizer

    protocol = read_json(args.protocol)
    model_id = protocol["model"]["id"]
    revision = HfApi(token=False).model_info(model_id).sha
    if not re.fullmatch(r"[0-9a-f]{40}", str(revision)):
        raise ValueError("model registry did not supply an immutable revision")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=args.cache_dir,
                                             use_fast=True, trust_remote_code=False, token=False)
    config = AutoConfig.from_pretrained(model_id, revision=revision, cache_dir=args.cache_dir,
                                       trust_remote_code=False, token=False)
    if config.num_hidden_layers != protocol["model"]["num_blocks"] or config.hidden_size != protocol["model"]["hidden_size"]:
        raise ValueError("resolved architecture differs from the planned model")
    protocol["model"].update(revision=revision, tokenizer_revision=revision)
    protocol["model"]["software_versions"] = environment_versions()
    protocol["resolved_metadata"] = {"status": "METADATA_ONLY", "template_sha256": canonical_hash(tokenizer.chat_template),
                                      "model_weights_loaded": False, "scientific_results": "NOT_RUN"}
    write_json_atomic(args.output, protocol)
    return {"status": "MODEL_METADATA_RESOLVED", "revision": revision, "output": str(args.output), "model_weights_loaded": False}


def load_model(protocol, cache_dir, *, device="cuda"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    spec = protocol["model"]
    validate_extraction_protocol(protocol)
    runtime = runtime_settings(protocol)
    for field in ("revision", "tokenizer_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(spec.get(field))):
            raise ValueError("resolve and pin model/tokenizer revisions first")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; the pretrained extraction command belongs in a GPU allocation")
    tokenizer = AutoTokenizer.from_pretrained(spec["id"], revision=spec["tokenizer_revision"],
                                             cache_dir=cache_dir, use_fast=True, trust_remote_code=False, token=False)
    model = AutoModel.from_pretrained(spec["id"], revision=spec["revision"], cache_dir=cache_dir,
                                     torch_dtype=torch.bfloat16, trust_remote_code=False,
                                     attn_implementation=runtime["attention_implementation"], token=False)
    if model.config.hidden_size != spec["hidden_size"] or model.config.num_hidden_layers != spec["num_blocks"]:
        raise ValueError("loaded checkpoint architecture differs from the protocol")
    model.eval().requires_grad_(False)
    model.to(device)
    # Match the diagnostic: materialize the checkpoint as BF16, then upcast
    # the same loaded weights and buffers for the explicit FP32 candidate.
    if runtime["execution_dtype"] == "float32":
        model.to(dtype=torch.float32)
    if next(model.parameters()).dtype != getattr(torch, runtime["execution_dtype"]):
        raise ValueError("loaded model precision differs from the declared runtime")
    return model, tokenizer


def measure_reviewed_pilot(args):
    from .pilot import measure_pilot
    protocol = read_json(args.protocol)
    rows = load_rows(args.data)
    require_valid(rows, require_reviewed=True, protocol=protocol, check_counts=True)
    if {row["split"] for row in rows} != {"pilot"}:
        raise ValueError("pilot measurement requires the separate reviewed pilot only")
    model, tokenizer = load_model(protocol, args.model_cache)
    identity = extraction_identity(protocol, canonical_hash(tokenizer.chat_template), environment_versions())
    return measure_pilot(model, tokenizer, data_path=args.data, protocol=protocol, identity=identity,
                         output_dir=args.output_dir, device="cuda")


def extract(args):
    from .cache import save_cache
    from .extraction import extract_rows

    if args.split == "pilot":
        if not args.data or not args.protocol:
            raise ValueError("pilot extraction needs --data and --protocol")
        rows, protocol = load_rows(args.data), read_json(args.protocol)
        require_valid(rows, require_reviewed=True, protocol=protocol, check_counts=True)
        if any(r["split"] != "pilot" for r in rows):
            raise ValueError("pilot command only accepts quarantined pilot rows")
        frozen = None
    else:
        if not args.data_freeze:
            raise ValueError("core extraction requires --data-freeze")
        frozen = load_data_freeze(args.data_freeze)
        rows = [r for r in load_rows(frozen["data_path"]) if r["split"] == args.split]
        protocol = read_json(frozen["protocol_path"])
    if args.batch_size != protocol["model"]["initial_batch_size"]:
        raise ValueError("batch size differs from the declared extraction settings")
    model, tokenizer = load_model(protocol, args.model_cache)
    environment = environment_versions()
    template_hash = canonical_hash(tokenizer.chat_template)
    if frozen:
        identity = cache_identity(frozen, args.split)
        if identity["template_sha256"] != template_hash or identity["environment"] != environment:
            raise ValueError("runtime template/environment differs from data freeze")
    else:
        identity = extraction_identity(protocol, template_hash, environment)
        identity.update(split="pilot", data_sha256=file_sha256(args.data))
    with extraction_runtime(protocol) as actual_runtime:
        output = extract_rows(model, tokenizer, rows, blocks=tuple(protocol["extraction"]["raw_block_outputs"]),
                              max_input_tokens=protocol["model"]["max_input_tokens"], batch_size=args.batch_size, device="cuda")
    output["actual_runtime"] = actual_runtime
    save_cache(args.output, output["vectors"], output["row_ids"], output["representations"], identity,
               token_lengths=output["token_lengths"], boundary_audit=output["boundary_audit"])
    report = {"kind": "PRETRAINED_EXTRACTION", "status": "EXTRACTION_COMPLETE_VALIDATION_PENDING",
              "split": args.split, "rows": len(rows), "shape": list(output["vectors"].shape),
              "timing": output["timing"], "memory": output["memory"], "identity": identity,
              "actual_runtime": actual_runtime,
              "scientific_results": "NOT_RUN", "note": "Extraction alone does not satisfy the measured pilot gate."}
    write_json_atomic(str(args.output) + ".run.json", report)
    return {k: v for k, v in report.items() if k not in {"identity"}}


def _aligned_cache(path, frozen, split, *, allow_test=False):
    from .cache import load_cache

    rows = [r for r in load_rows(frozen["data_path"]) if r["split"] == split]
    cache = load_cache(path, expected_identity=cache_identity(frozen, split), allow_test=allow_test)
    if cache["row_ids"] != [r["row_id"] for r in rows]:
        raise ValueError("cache row ordering differs from the frozen data")
    if cache.get("token_lengths") is None:
        raise ValueError("rendered token lengths are required for the length baseline")
    protocol = read_json(frozen["protocol_path"])
    if cache["vectors"].shape[2] != protocol["model"]["hidden_size"]:
        raise ValueError("cache hidden dimension differs from the frozen model")
    return rows, cache


def fit(args):
    import joblib
    from .analysis import train_models, score_models

    frozen = load_data_freeze(args.data_freeze)
    protocol = read_json(frozen["protocol_path"])
    train_rows, train_cache = _aligned_cache(args.train_cache, frozen, "train")
    dev_rows, dev_cache = _aligned_cache(args.dev_cache, frozen, "dev")
    target = Path(args.output_dir)
    if target.exists():
        raise FileExistsError("use a new fitting output directory")
    bundle = train_models(train_rows, train_cache["vectors"], train_cache["representations"], train_cache["token_lengths"],
                          keyword_terms=protocol["controls"]["keyword_rule"]["terms"], protocol=protocol)
    diagnostics = score_models(bundle, dev_rows, dev_cache["vectors"], dev_cache["representations"], dev_cache["token_lengths"])
    target.mkdir(parents=True)
    bundle_path = target / "models.joblib"
    joblib.dump(bundle, bundle_path)
    dev_path = target / "development.json"
    write_json_atomic(dev_path, {"stage": "DEVELOPMENT_DIAGNOSTICS", "scientific_final_results": "NOT_RUN", "diagnostics": diagnostics})
    fitting = _record({"stage": "MODELS_FITTED", "data_manifest_sha256": frozen["manifest_sha256"],
                       "bundle_sha256": file_sha256(bundle_path), "code_sha256": code_identity(),
                       "analysis_environment": analysis_environment(),
                       "development_report_path": "development.json", "development_report_sha256": file_sha256(dev_path),
                       "train_cache_sha256": file_sha256(args.train_cache), "dev_cache_sha256": file_sha256(args.dev_cache)})
    write_json_atomic(target / "fitting.json", fitting)
    return {"stage": "MODELS_FITTED", "output_dir": str(target), "test_scored": False}


def evaluate(args):
    import joblib
    from .analysis import score_models

    if Path(args.output).exists():
        raise FileExistsError("retain prior results and use a new output path")
    data = load_data_freeze(args.data_freeze)
    analysis = load_analysis_freeze(args.analysis_freeze, data)
    # Artifact digest and both freezes are checked before deserializing our own
    # locally fitted bundle or opening any test vectors.
    bundle = joblib.load(analysis["bundle_path"])
    rows, cache = _aligned_cache(args.test_cache, data, "test", allow_test=True)
    result = score_models(bundle, rows, cache["vectors"], cache["representations"], cache["token_lengths"], allow_test=True)
    record = _record({"stage": "FINAL_TEST_SCORED", "data_manifest_sha256": data["manifest_sha256"],
                      "analysis_manifest_sha256": analysis["manifest_sha256"], "test_cache_sha256": file_sha256(args.test_cache),
                      "results": result})
    write_json_atomic(args.output, record)
    return {"stage": "FINAL_TEST_SCORED", "output": str(args.output), "rows": len(rows)}


def parser():
    p = argparse.ArgumentParser(description="CS795 safety probes: explicit review, extraction and analysis stages")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("validate", help="check a candidate or reviewed JSONL file")
    q.add_argument("--data", required=True); q.add_argument("--protocol")
    q.add_argument("--reviewed", action="store_true"); q.add_argument("--counts", action="store_true")
    q = sub.add_parser("apply-review", help="record explicitly supplied human family decisions")
    for flag in ("data", "decisions", "output-dir"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("prepare-jbb", help="prepare pending public candidates from a pinned local snapshot")
    q.add_argument("--snapshot-dir", required=True); q.add_argument("--output-dir", required=True)
    q.add_argument("--pair-ids", nargs="+"); q.add_argument("--custom-data")
    q = sub.add_parser("select-jbb", help="select public training pairs after completed eligibility review")
    for flag in ("snapshot-dir", "candidates", "eligibility", "output-dir"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("resolve-model", help="pin model and tokenizer metadata; no weights")
    q.add_argument("--protocol", required=True); q.add_argument("--output", required=True)
    q.add_argument("--cache-dir", default=".cache/huggingface")
    q = sub.add_parser("extract", help="extract reviewed pilot or frozen core inputs on a GPU")
    q.add_argument("--split", choices=("pilot", "train", "dev", "test"), required=True)
    q.add_argument("--data"); q.add_argument("--protocol"); q.add_argument("--data-freeze")
    q.add_argument("--output", required=True); q.add_argument("--model-cache", default=".cache/huggingface")
    q.add_argument("--batch-size", type=int, default=1)
    q = sub.add_parser("measure-pilot", help="measure reviewed pilot and prepare a boundary-review packet")
    for flag in ("data", "protocol", "output-dir"): q.add_argument("--" + flag, required=True)
    q.add_argument("--model-cache", default=".cache/huggingface")
    q = sub.add_parser("finalize-pilot", help="validate pilot after explicit human boundary decisions")
    for flag in ("measurements", "boundary-decisions", "protocol", "output"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("freeze-data", help="freeze reviewed core and validated extraction identities")
    for flag in ("data", "protocol", "pilot-report", "public-selection", "output"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("fit", help="fit training rows and save development diagnostics")
    for flag in ("data-freeze", "train-cache", "dev-cache", "output-dir"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("freeze-analysis", help="freeze fitted predictors before test scoring")
    for flag in ("bundle", "fitting-record", "data-freeze", "output"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("evaluate", help="score test only after both freezes")
    for flag in ("data-freeze", "analysis-freeze", "test-cache", "output"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("export-results", help="export saved final results as reproducible tables; no new scoring")
    for flag in ("result", "data-freeze", "analysis-freeze", "output-dir"): q.add_argument("--" + flag, required=True)
    q = sub.add_parser("engineering-smoke", help="synthetic end-to-end check; never scientific evidence")
    q.add_argument("--protocol", required=True); q.add_argument("--output", required=True)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "validate":
            result = validate_rows(load_rows(args.data), require_reviewed=args.reviewed,
                                   protocol=read_json(args.protocol) if args.protocol else None, check_counts=args.counts)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["valid"] else 2
        if args.command == "apply-review": result = apply_review(args.data, args.decisions, args.output_dir)
        elif args.command == "prepare-jbb":
            from .jbb import write_review_packet
            result = write_review_packet(args.snapshot_dir, args.output_dir, pair_ids=args.pair_ids,
                                         custom_rows=load_rows(args.custom_data) if args.custom_data else None)
        elif args.command == "select-jbb":
            from .selection import write_selection
            result = write_selection(args.snapshot_dir, args.candidates, args.eligibility, args.output_dir)
        elif args.command == "resolve-model": result = resolve_model(args)
        elif args.command == "extract": result = extract(args)
        elif args.command == "measure-pilot": result = measure_reviewed_pilot(args)
        elif args.command == "finalize-pilot":
            from .pilot import finalize_pilot
            result = finalize_pilot(args.measurements, args.boundary_decisions, args.output,
                                    protocol=read_json(args.protocol))
        elif args.command == "freeze-data":
            result = freeze_data(args.data, args.protocol, args.pilot_report, args.output,
                                 public_selection_path=args.public_selection)
        elif args.command == "fit": result = fit(args)
        elif args.command == "freeze-analysis": result = freeze_analysis(args.bundle, args.fitting_record, args.data_freeze, args.output)
        elif args.command == "evaluate": result = evaluate(args)
        elif args.command == "export-results":
            from .reporting import export_results
            result = export_results(args.result, args.data_freeze, args.analysis_freeze, args.output_dir)
        elif args.command == "engineering-smoke":
            from .engineering import run_smoke
            result = run_smoke(args.protocol, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, ImportError, RuntimeError) as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
