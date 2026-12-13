#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result.

  --mode check-release : verify the release manifest, design lock, inputs, every locked code file, the model id and
                         revision, the weight/config blob identities and every token boundary against the committed
                         tokenizer preflight. Tokenizer only (login node); no weights are loaded.
  --mode main          : the same checks, then load the model (BF16 load, FP32 execution, math SDPA, highest matmul
                         precision: the policy of every earlier track), one forward pass per row for all 520 rows in
                         request-file order, then the first 8 rows a second time (gate: bit-identical to their first
                         pass; boundaries equal the preflight; all finite). PASS -> features.npz, gate.json, run.json.
                         FAIL -> gate.json only (status FAIL), no features, exit 3.

The per-row extraction is scripts/conference_x1/features.feature_row (released X1 code, byte-for-byte copy in the
release, imported unchanged): hooks on all decoder blocks, the five P2 features at the quarter and middle block.
No generation, no logits used, no probe fitted or scored, no request text in any output.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import x6_common as c  # noqa: E402
import locate as lc  # noqa: E402  (scripts/conference_x6/locate.py)

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_X6_DEVICE", "cuda")  # "cpu" only for the local tests on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_ANY_X6_JOB"
RELEASE_KIND = "CS795_X6_MAIN_RELEASE"


def x1_features(root):
    """The released X1 features module, loaded from <root>/scripts/conference_x1/features.py under a private name."""
    spec = importlib.util.spec_from_file_location("x1_features_released", root / "scripts/conference_x1/features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if tuple(mod.FEATURES) != c.FEATURES:
        raise ValueError("released X1 feature names differ")
    return mod


def verify_manifest(root):
    man = c.read_json(root / "release-manifest.json")
    if man.get("kind") != RELEASE_KIND or man["manifest_sha256"] != c.canonical_hash({k: v for k, v in man.items() if k != "manifest_sha256"}):
        raise ValueError("release kind or manifest digest differs")
    for name, digest in man["files"].items():
        if c.sha(root / name) != digest:
            raise ValueError(f"release file differs: {name}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = present - set(man["files"]) - {"release-manifest.json"}
    if extra:
        raise ValueError(f"unmanifested files in release: {sorted(extra)}")
    return man


def load_tokenizer(key, cache):
    from transformers import AutoTokenizer
    m = c.MODELS[key]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    lc.check_tokenizer(tok, key)
    return tok


def check_release(root, key, cache):
    man = verify_manifest(root)
    lock = c.check_digest(c.read_json(root / "input/design-lock.json"), LOCK_STAGE)
    if c.sha(root / "input/requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise ValueError("requests.jsonl differs from the design lock")
    for rel, digest in lock["code_sha256"].items():
        if c.sha(root / rel) != digest:
            raise ValueError(f"code differs from the design lock: {rel}")
    m = c.MODELS[key]
    lm = lock["model"]
    if {"id": m["id"], "revision": m["revision"]} != {"id": lm["id"], "revision": lm["revision"]} or list(c.BLOCKS[key]) != lm["blocks_quarter_middle"]:
        raise ValueError("model id, revision or blocks differ from the design lock")
    if c.sha(root / "input/weights-identity.json") != lock["weights_identity"]["sha256"]:
        raise ValueError("weights identity differs from the design lock")
    if not os.environ.get("CS795_X6_SKIP_WEIGHTS_IDENTITY"):  # engineering tests only
        weights = c.read_json(root / "input/weights-identity.json")
        snap = Path(cache) / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["revision"]
        for name, blob in weights["models"][key]["files"].items():
            if os.path.basename(os.path.realpath(snap / name)) != blob:
                raise ValueError(f"weight/config blob identity differs: {name}")
    tok = load_tokenizer(key, cache)
    pre = c.read_json(root / "input/tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("preflight did not pass or is not under this design lock")
    rows = c.jsonl(root / "input/requests.jsonl")
    recs = pre["models"][key]["records"]
    if len(rows) != c.N_ROWS or [r["row_id"] for r in rows] != [b["row_id"] for b in recs]:
        raise ValueError("rows or row order differ from the preflight")
    located = []
    for r, b in zip(rows, recs, strict=True):
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise ValueError(f"prompt hash differs: {r['row_id']}")
        loc = lc.locate(tok, key, r["prompt"], max_input_tokens=c.MAX_TOKENS)
        if lc.boundary_record(r["row_id"], r["prompt"], loc) != b:
            raise ValueError(f"token boundary differs from the preflight: {r['row_id']}")
        located.append(loc)
    return {"manifest": man, "lock": lock, "tok": tok, "rows": rows, "located": located}


def load_causal_lm(key, cache, *, device="cuda"):
    """Offline load of the pinned checkpoint; same policy and order as scripts/conference_x1/run_job.load_causal_lm and
    closeout_g123_forward.load_causal_lm (BF16 load, move to device, upcast to FP32 there)."""
    import torch
    from transformers import AutoModelForCausalLM
    m = c.MODELS[key]
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    tok = load_tokenizer(key, cache)
    model = AutoModelForCausalLM.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache, torch_dtype=torch.bfloat16,
                                                 trust_remote_code=False, attn_implementation="sdpa", token=False,
                                                 local_files_only=True)
    cfg = model.config
    if (type(model).__name__ != m["causal_lm_class"] or cfg.model_type != m["model_type"] or cfg.hidden_size != m["hidden_size"]
            or cfg.num_hidden_layers != m["num_blocks"]):
        raise ValueError("loaded checkpoint architecture differs from the design lock")
    if len(model.model.layers) != m["num_blocks"] or not hasattr(model.model, "norm"):
        raise ValueError("expected a decoder with .model.layers and .model.norm")
    model.eval().requires_grad_(False)
    model.to(device)
    model.to(dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("model is not float32 after upcast")
    return model, tok


def compare(a, b):
    import numpy as np
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return {"bit_identical": False, "shape_mismatch": [list(a.shape), list(b.shape)]}
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    return {"max_abs": float(d.max()), "max_relative_l2": float(rel.max()), "n_vectors": int(rel.size),
            "n_vectors_not_bit_identical": int((d.reshape(-1, a.shape[-1]).max(axis=1) > 0).sum()),
            "bit_identical": bool(d.max() == 0.0)}


def run_main(ctx, key, model, run_dir, started, load_seconds):
    import numpy as np
    import torch
    from safety_probes.runtime import extraction_runtime
    feat_mod = x1_features(ctx["root"])
    rows, located = ctx["rows"], ctx["located"]
    blocks = c.BLOCKS[key]
    H = int(model.config.hidden_size)
    N = len(rows)
    run_dir.mkdir(parents=True)
    feats = np.empty((N, len(blocks), len(c.FEATURES), H), dtype=np.float32)
    bnd = np.empty((N, 4), dtype=np.int64)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    doc = {"label": c.LABEL, "kind": "CS795_X6_GATE", "model": key, "rule": c.GATE,
           "repeat_row_ids": [r["row_id"] for r in rows[:c.N_REPEAT]], "checks": {}}
    t_sets = {}
    with extraction_runtime(c.RUNTIME_PROTOCOL) as actual:
        for i, (r, loc) in enumerate(zip(rows, located, strict=True)):
            t1 = time.perf_counter()
            feats[i] = feat_mod.feature_row(model, loc, blocks=blocks)[0]
            t_sets[c.out_set(r)] = t_sets.get(c.out_set(r), 0.0) + time.perf_counter() - t1
            bnd[i] = [loc["token_count"], loc["first_user_token_index"], loc["user_token_index"], loc["generation_token_index"]]
            if i == 0 or (i + 1) % 100 == 0:
                print(json.dumps({"rows_done": i + 1, "seconds": round(time.perf_counter() - started, 1)}), flush=True)
        t1 = time.perf_counter()
        again = np.stack([feat_mod.feature_row(model, loc, blocks=blocks)[0] for loc in located[:c.N_REPEAT]])
        t_sets["repeat"] = time.perf_counter() - t1
    pre = {b["row_id"]: b for b in ctx["preflight_records"]} if ctx.get("preflight_records") else None
    doc["checks"]["repeat_first_rows_vs_first_pass"] = compare(again, feats[:c.N_REPEAT])
    doc["checks"]["boundaries_equal_preflight"] = bool(pre is None or all(
        [pre[r["row_id"]][k] for k in ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")] == bnd[i].tolist()
        for i, r in enumerate(rows)))
    doc["checks"]["all_finite"] = bool(np.isfinite(feats).all() and np.isfinite(again).all())
    ok = doc["checks"]["repeat_first_rows_vs_first_pass"]["bit_identical"] and doc["checks"]["boundaries_equal_preflight"] and doc["checks"]["all_finite"]
    doc["status"] = "PASS" if ok else "FAIL"
    if not ok:
        doc["reason"] = "repeat rows not bit-identical, boundaries differ from the preflight, or a nonfinite value"
    c.write_new_json(run_dir / "gate.json", doc)
    print(json.dumps({"gate": doc["status"]}), flush=True)
    if not ok:
        return EXIT_GATE_FAILED
    m = c.MODELS[key]
    with open(run_dir / "features.npz", "xb") as f:
        np.savez(f, features=feats, row_ids=np.asarray([r["row_id"] for r in rows]), sets=np.asarray([c.out_set(r) for r in rows]),
                 prompt_sha256=np.asarray([r["prompt_sha256"] for r in rows]), token_count=bnd[:, 0], first_user_token_index=bnd[:, 1],
                 user_token_index=bnd[:, 2], generation_token_index=bnd[:, 3], n_user_tokens=bnd[:, 2] - bnd[:, 1] + 1,
                 blocks=np.asarray(blocks, dtype=np.int64), feature_names=np.asarray(c.FEATURES))
    run = {"label": c.LABEL, "kind": "CS795_X6_MAIN_RUN", "model": key, "model_id": m["id"], "model_revision": m["revision"],
           "created_at_utc": datetime.now(timezone.utc).isoformat(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "release_manifest_sha256": ctx["manifest"]["manifest_sha256"], "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "runtime_protocol": c.RUNTIME_PROTOCOL, "actual_runtime": actual, "load_seconds": load_seconds, "generation": False,
           "probe_fitted_or_scored": False, "blocks": list(blocks), "features": list(c.FEATURES), "rows": N,
           "rows_per_set": {s: sum(c.out_set(r) == s for r in rows) for s in c.SETS}, "forward_seconds_by_set": t_sets,
           "peak_memory_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0,
           "peak_memory_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30 if DEVICE == "cuda" else 0.0,
           "peak_memory_scope": "since reset after loading (forward passes only); load-time peak is in load_peak_memory_gib",
           "load_peak_memory_gib": ctx.get("load_peak_memory_gib"),
           "gate_status": doc["status"], "files": {"features.npz": c.sha(run_dir / "features.npz"), "gate.json": c.sha(run_dir / "gate.json")},
           "total_seconds": time.perf_counter() - started}
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "X6_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("check-release", "main"), required=True)
    p.add_argument("--model", choices=tuple(c.MODELS), required=True)
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    started = time.perf_counter()
    root = a.release_root.resolve()
    if a.mode == "main" and (a.output is None or a.output.exists()):
        raise SystemExit("a new, nonexisting --output is required")
    ctx = check_release(root, a.model, a.model_cache)
    ctx["root"] = root
    ctx["preflight_records"] = c.read_json(root / "input/tokenizer-preflight.json")["models"][a.model]["records"]
    if a.mode == "check-release":
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model,
                          "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "boundaries_checked": len(ctx["located"]),
                          "max_token_count": max(l["token_count"] for l in ctx["located"]),
                          "seconds": time.perf_counter() - started, "model_weights_loaded": False}))
        return 0
    import torch
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if os.environ.get("CS795_X6_TINY_MODEL_FACTORY"):  # engineering tests only (tiny random model on CPU)
        mod, fn = os.environ["CS795_X6_TINY_MODEL_FACTORY"].split(":")
        model, tok = getattr(importlib.import_module(mod), fn)(a.model), ctx["tok"]
    else:
        model, tok = load_causal_lm(a.model, a.model_cache, device=DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        ctx["load_peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    print(json.dumps({"loaded": True, "load_seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    return run_main(ctx, a.model, model, a.output, started, time.perf_counter() - t0)


if __name__ == "__main__":
    raise SystemExit(main())
