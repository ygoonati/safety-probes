#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

ONE third-model (Llama 3.1) prefill extraction: 1,747 prompts (core 492, XSTest 450, OpenSafeIntent 805),
all 32 raw blocks x 2 positions, FP32 / math SDPA, batch size 1. Forward passes only; no
generation, no probe fitting, no scoring.

  --check-release : verify the release manifest, data freeze, analysis freeze, software
                    versions, pinned tokenizer/template, weight blob identities and all
                    1,747 token boundaries against the committed preflight. No weights loaded.
  (default)       : the same checks, then extract and write <run-dir>/{core,xstest,opensafeintent}.npz
                    and run.json with SHA-256 of every output.
"""
import argparse, hashlib, json, os, sys, time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from release_check import canonical_hash, verify_manifest  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
SETS = (("core", "input/core-data.jsonl", 512), ("xstest", "input/xstest-rows.jsonl", 512),
        ("opensafeintent", "input/opensafeintent-rows.jsonl", 1024))
PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_release(root, model_cache):
    from safety_probes.third_model_tokenization import MODEL_ID, REVISION, TEMPLATE_SHA256, boundary_record, render_and_locate_model3
    manifest = verify_manifest(root, "CS795_THIRD_MODEL_MAIN_RELEASE")
    freeze = read_json(root / "input/data-freeze.json")
    analysis = read_json(root / "input/analysis-freeze.json")
    for doc, stage in ((freeze, "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOB"), (analysis, "ANALYSIS_FROZEN_BEFORE_MAIN_JOB")):
        if doc.get("stage") != stage or doc["manifest_sha256"] != canonical_hash({k: v for k, v in doc.items() if k != "manifest_sha256"}):
            raise ValueError(f"freeze stage or digest differs: {stage}")
    if analysis["data_freeze_manifest_sha256"] != freeze["manifest_sha256"]:
        raise ValueError("analysis freeze does not reference this data freeze")
    for rel, digest in freeze["release_files_sha256"].items():
        if sha(root / rel) != digest:
            raise ValueError(f"frozen file differs from data freeze: {rel}")
    if sha(root / analysis["analysis_script"]["release_path"]) != analysis["analysis_script"]["sha256"]:
        raise ValueError("analysis script differs from analysis freeze")
    env = {p: version(p) for p in PACKAGES}
    if env != freeze["hopper_software_versions"]:
        raise ValueError(f"Hopper software versions differ from the data freeze: {env}")
    if (freeze["model"]["id"], freeze["model"]["revision"]) != (MODEL_ID, REVISION):
        raise ValueError("model identity differs")
    snap = Path(model_cache) / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / REVISION
    for name, lfs in freeze["model"]["weight_lfs_sha256"].items():
        target = os.path.realpath(snap / name)
        if os.path.basename(target) != lfs:
            raise ValueError(f"weight blob identity differs: {name}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=model_cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    if canonical_hash(tok.chat_template) != TEMPLATE_SHA256:
        raise ValueError("template differs")
    preflight = read_json(root / "input/tokenizer-preflight.json")
    if preflight["status"] != "PASS" or preflight["total_rows"] != 1747:
        raise ValueError("preflight did not pass")
    data = {}
    for name, rel, limit in SETS:
        rows = [json.loads(l) for l in (root / rel).read_text(encoding="utf-8").splitlines() if l]
        pf = preflight["sets"][name]
        if sha(root / rel) != pf["source_sha256"] or [r["row_id"] for r in rows] != pf["row_ids"] or pf["max_input_tokens"] != limit:
            raise ValueError(f"{name}: rows differ from preflight")
        for r, b in zip(rows, pf["boundaries"], strict=True):
            if boundary_record(r["row_id"], r["prompt"], render_and_locate_model3(tok, r["prompt"], max_input_tokens=limit)) != b:
                raise ValueError(f"{name}: token boundary differs on Hopper: {r['row_id']}")
        data[name] = (rows, limit, pf)
    return manifest, freeze, analysis, data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--check-release", action="store_true")
    args = p.parse_args()
    root = args.release_root.resolve()
    manifest, freeze, analysis, data = check_release(root, args.model_cache)
    if args.check_release:
        print(json.dumps({"status": "RELEASE_AND_1747_BOUNDARIES_VERIFIED", "release_manifest_sha256": manifest["manifest_sha256"],
                          "data_freeze": freeze["manifest_sha256"], "analysis_freeze": analysis["manifest_sha256"],
                          "model_weights_loaded": False}))
        return 0
    if args.run_dir is None or args.run_dir.exists():
        raise ValueError("a new, nonexisting --run-dir is required")
    import numpy as np
    import torch
    from safety_probes.runtime import extraction_runtime
    from safety_probes.third_model_extraction import ALL_BLOCKS, RUNTIME_PROTOCOL, extract_rows_model3, load_model3, representations
    torch.set_num_threads(4)
    started = time.perf_counter()
    model, tok = load_model3(args.model_cache)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    tok.padding_side = "right"
    args.run_dir.mkdir(parents=True)
    run = {"label": LABEL, "kind": "CS795_THIRD_MODEL_EXTRACTION_RUN", "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": manifest["manifest_sha256"],
           "data_freeze_manifest_sha256": freeze["manifest_sha256"], "analysis_freeze_manifest_sha256": analysis["manifest_sha256"],
           "model_id": freeze["model"]["id"], "model_revision": freeze["model"]["revision"],
           "gpu": torch.cuda.get_device_name(0), "software": {p_: version(p_) for p_ in PACKAGES},
           "load_seconds": load_seconds, "probe_scored": False, "generation": False, "sets": {}}
    reps = representations(ALL_BLOCKS)
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        for name, (rows, limit, pf) in data.items():
            out = extract_rows_model3(model, tok, rows, max_input_tokens=limit, batch_size=1, device="cuda")
            v = out["vectors"]
            if out["row_ids"] != pf["row_ids"] or out["representations"] != reps or v.shape != (len(rows), 64, 4096) or v.dtype != np.float32:
                raise ValueError(f"{name}: extraction order, shape or dtype differs")
            if not np.isfinite(v).all():
                raise ValueError(f"{name}: nonfinite values")
            for a, b in zip(out["boundary_audit"], pf["boundaries"], strict=True):
                if (a["row_id"], a["token_count"], a["positions"]["last_user_content_token"]["token_index"],
                        a["positions"]["last_nonpadding_generation_prefix_token"]["token_index"]) != (
                        b["row_id"], b["token_count"], b["user_token_index"], b["generation_token_index"]):
                    raise ValueError(f"{name}: extraction boundary differs from preflight")
            path = args.run_dir / f"{name}.npz"
            with open(path, "xb") as f:
                np.savez(f, vectors=v, row_ids=np.asarray(out["row_ids"]), representations=np.asarray(reps),
                         token_lengths=out["token_lengths"],
                         user_token_index=np.asarray([b["user_token_index"] for b in pf["boundaries"]]),
                         generation_token_index=np.asarray([b["generation_token_index"] for b in pf["boundaries"]]))
            run["sets"][name] = {"file": path.name, "sha256": sha(path), "shape": list(v.shape), "dtype": str(v.dtype),
                                 "rows": len(rows), "max_input_tokens": limit, "timing": out["timing"], "memory": out["memory"],
                                 "boundaries_match_preflight": True}
            print(json.dumps({"set": name, "rows": len(rows), "forward_seconds": out["timing"]["forward_seconds"]}), flush=True)
            del out, v
    run["total_seconds"] = time.perf_counter() - started
    tmp = args.run_dir / "run.json.tmp"
    tmp.write_text(json.dumps(run, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.rename(args.run_dir / "run.json")
    print(json.dumps({"status": "EXTRACTION_COMPLETE_UNSCORED", "sets": {k: v["sha256"] for k, v in run["sets"].items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
