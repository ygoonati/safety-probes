#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, design lock, inputs, (main) freezes, weight blob identities
                         and every token boundary against the committed preflight. Tokenizer only (login node).
  --mode pilot         : release checks, then the engineering pilot on the 8 harmless pilot rows: offline load of the
                         pinned checkpoint (the real test of criterion (ii) of the choice rule), one untimed warm-up
                         row, hook captures vs output_hidden_states, pooled LUT vs all-block LUT, repeat determinism,
                         timing projection, peak memory. Writes one JSON of checks and one small npz with the pilot
                         rows' vectors (harmless rows only), which the main job reproduces first.
  --mode main          : release checks (main release), then the one main job: the 8 pilot rows (gate against the
                         pilot's vectors; STOP on failure), then train, test and the four moved copies ->
                         features.npz, allblock.npz (train + test rows), gate.json, run.json.

No generation, no sampling, no reply text, no probe fitting or scoring, no request text in any output.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
import locate as lc  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_X1_DEVICE", "cuda")  # "cpu" only for the local tests on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_X1_OUTPUT"
DATA_STAGE = "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS"
ANALYSIS_STAGE = "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS"
RUNTIME_PROTOCOL = {"model": {"dtype": "float32", "runtime": {
    "weight_load_dtype": "bfloat16", "attention_implementation": "sdpa",
    "sdpa_backend": "math", "float32_matmul_precision": "highest"}}}  # = closeout_g123_forward.RUNTIME_PROTOCOL


def verify_manifest(root, kind):
    man = c.read_json(root / "release-manifest.json")
    if man.get("kind") != kind or man["manifest_sha256"] != c.canonical_hash({k: v for k, v in man.items() if k != "manifest_sha256"}):
        raise ValueError("release kind or manifest digest differs")
    for name, digest in man["files"].items():
        if c.sha(root / name) != digest:
            raise ValueError(f"release file differs: {name}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = present - set(man["files"]) - {"release-manifest.json"}
    if extra:
        raise ValueError(f"unmanifested files in release: {sorted(extra)}")
    return man


def load_tokenizer(key, model_cache):
    from transformers import AutoTokenizer
    m = c.MODELS[key]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=model_cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    lc.check_tokenizer(tok, key)
    return tok


def check_release(root, key, model_cache, main):
    kind = "CS795_X1_MAIN_RELEASE" if main else "CS795_X1_PILOT_RELEASE"
    man = verify_manifest(root, kind)
    lock = c.check_digest(c.read_json(root / "input/design-lock.json"), LOCK_STAGE)
    if c.sha(root / "input/requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise ValueError("requests.jsonl differs from the design lock")
    if lock["models"][key]["revision"] != c.MODELS[key]["revision"]:
        raise ValueError("revision differs from the design lock")
    freeze = analysis = None
    if main:
        freeze = c.check_digest(c.read_json(root / "input/data-freeze.json"), DATA_STAGE)
        analysis = c.check_digest(c.read_json(root / "input/analysis-freeze.json"), ANALYSIS_STAGE)
        if analysis["data_freeze_manifest_sha256"] != freeze["manifest_sha256"] or freeze["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
            raise ValueError("freeze chain differs")
        for rel, digest in freeze["release_files_sha256"].items():
            if c.sha(root / rel) != digest:
                raise ValueError(f"frozen file differs: {rel}")
        for rel, digest in analysis["analysis_scripts_sha256"].items():
            if c.sha(root / rel) != digest:
                raise ValueError(f"analysis script differs from the analysis freeze: {rel}")
        env = {p: version(p) for p in PACKAGES}
        if env != freeze["hopper_software_versions"]:
            raise ValueError(f"software versions differ from the data freeze: {env}")
        if freeze["models"][key]["pilot"]["status"] != "PASS":
            raise ValueError("pilot did not pass for this model")
    weights = c.read_json(root / "input/weights-identity.json")
    m = c.MODELS[key]
    if not os.environ.get("CS795_X1_SKIP_WEIGHTS_IDENTITY"):  # engineering tests only
        snap = Path(model_cache) / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["revision"]
        for name, blob in weights["models"][key]["files"].items():
            if os.path.basename(os.path.realpath(snap / name)) != blob:
                raise ValueError(f"weight/config blob identity differs: {name}")
    tok = load_tokenizer(key, model_cache)
    pre = c.read_json(root / "input/tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("preflight did not pass or is not under this design lock")
    pm = pre["models"][key]
    rows = {s: [] for s in c.SETS}
    for r in c.jsonl(root / "input/requests.jsonl"):
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise ValueError(f"prompt hash differs: {r['row_id']}")
        rows[r["set"]].append(r)
    rows["pilot"] = c.pilot_rows(c.jsonl(root / "input/core-data.jsonl"))
    located = {}
    names = ["pilot"] + (list(c.SETS) if main or os.environ.get("CS795_X1_CHECK_ALL") else [])
    for name in names:
        recs = pm["records"][name]
        if [r["row_id"] for r in rows[name]] != [b["row_id"] for b in recs]:
            raise ValueError(f"row order differs from preflight: {name}")
        out = []
        for r, b in zip(rows[name], recs, strict=True):
            loc = lc.locate(tok, key, r["prompt"])
            if lc.boundary_record(r["row_id"], r["prompt"], loc) != b:
                raise ValueError(f"token boundary differs on Hopper: {r['row_id']}")
            out.append(loc)
        located[name] = out
    return {"manifest": man, "lock": lock, "freeze": freeze, "analysis": analysis, "tok": tok, "rows": rows,
            "located": located, "preflight": pm, "boundaries_checked": sum(len(v) for v in located.values())}


def load_causal_lm(key, cache_dir, *, device="cuda"):
    """Offline load of the pinned checkpoint, same policy as closeout_g123_forward.load_causal_lm (BF16 load, FP32)."""
    import torch
    from transformers import AutoModelForCausalLM
    m = c.MODELS[key]
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    tok = load_tokenizer(key, cache_dir)
    model = AutoModelForCausalLM.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache_dir, torch_dtype=torch.bfloat16,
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
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"pass": False, "shape_mismatch": [list(a.shape), list(b.shape)]}
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    out = {"max_abs": float(d.max()), "max_relative_l2": float(rel.max()), "n_vectors": int(rel.size)}
    out["bit_identical"] = out["max_abs"] == 0.0
    out["negligible"] = bool(out["max_abs"] <= 1e-4 and out["max_relative_l2"] <= 1e-6)
    out["pass"] = out["bit_identical"] or out["negligible"]
    return out


def peak_gib():
    import torch
    return torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0


def pooled_vs_allblock(F, A, blocks):
    """F [n, 2, 5, H] features, A [n, L, 2, H] all-block: LUT (feature 0) and genprefix (feature 4) at the two blocks."""
    import numpy as np
    mine = np.stack([F[:, j][:, [0, 4]] for j in range(len(blocks))], axis=1)
    ref = np.stack([A[:, b - 1] for b in blocks], axis=1)
    return compare(mine, ref)


def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from features import feature_row
    from safety_probes.runtime import extraction_runtime
    rows, located = ctx["rows"]["pilot"], ctx["located"]["pilot"]
    blocks = c.BLOCKS[key]
    L = len(model.model.layers)  # = MODELS[key]["num_blocks"] (checked by load_causal_lm); tiny in the tests
    checks = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        t1 = time.perf_counter()
        feature_row(model, located[0], blocks=blocks)  # untimed warm-up (first CUDA kernels)
        checks["warmup_seconds_untimed"] = time.perf_counter() - t1
        feats, allb, times = [], [], []
        for loc in located:
            t1 = time.perf_counter()
            f, a, _ = feature_row(model, loc, blocks=blocks)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t1)
            feats.append(f)
            allb.append(a)
        hs_cmp = []
        for loc, a in zip(located, allb):
            _, a2, hs = feature_row(model, loc, blocks=blocks, hidden_states_check=True)
            if len(hs) != L + 1:
                raise ValueError("hidden_states length differs")
            ref = np.stack([hs[b][[loc["user_token_index"], loc["token_count"] - 1]] for b in range(1, L)])
            hs_cmp.append(compare(a2[:L - 1], ref))
            hs_cmp.append(compare(a2, a))
        checks["hooks_vs_output_hidden_states_blocks_1_to_L_minus_1"] = {
            "rows": len(located), "all_bit_identical": all(x.get("bit_identical", False) for x in hs_cmp[0::2]),
            "max_abs": max(x.get("max_abs", float("inf")) for x in hs_cmp[0::2]),
            "note": "hidden_states[L] is after the final norm in transformers, so block L is not compared"}
        checks["same_rows_with_and_without_output_hidden_states"] = {
            "all_bit_identical": all(x.get("bit_identical", False) for x in hs_cmp[1::2])}
        F, A = np.stack(feats), np.stack(allb)
        checks["pooled_lut_genprefix_vs_allblock"] = pooled_vs_allblock(F, A, blocks)
        rep = []
        for j in range(2):
            again, a_again, _ = feature_row(model, located[j], blocks=blocks)
            rep.append(max(float(np.abs(again - feats[j]).max()), float(np.abs(a_again - allb[j]).max())))
        checks["repeat_determinism_max_abs"] = float(max(rep))
    peak = peak_gib()
    pm = ctx["preflight"]
    n_main = sum(len(pm["records"][s]) for s in c.SETS) + len(rows)
    tok_main = sum(b["token_count"] for s in c.SETS for b in pm["records"][s])
    tok_pilot = sum(l["token_count"] for l in located)
    t_mean = float(np.mean(times))
    ratio = max(1.0, (tok_main / (n_main - len(rows))) / (tok_pilot / len(located)))
    projected = ctx["load_seconds"] + 60 + n_main * t_mean * ratio + 120
    gates = {
        "model_loaded_offline_pinned_no_remote_code": True,
        "hooks_equal_hidden_states": checks["hooks_vs_output_hidden_states_blocks_1_to_L_minus_1"]["all_bit_identical"],
        "pooled_equals_allblock": checks["pooled_lut_genprefix_vs_allblock"].get("bit_identical", False),
        "repeat_determinism": checks["repeat_determinism_max_abs"] == 0.0,
        "projected_main_at_most_14_min": projected <= 14 * 60,
        "peak_memory_under_70_gib": peak < 70,
    }
    vec_path = Path(str(output).replace(".json", "-vectors.npz"))
    with open(vec_path, "xb") as fh:
        np.savez(fh, features=F, allblock=A, row_ids=np.asarray([r["row_id"] for r in rows]), blocks=np.asarray(blocks))
    out = {"label": c.LABEL, "kind": "CS795_X1_PILOT", "model": key, "model_id": c.MODELS[key]["id"],
           "model_revision": c.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "rows": [r["row_id"] for r in rows],
           "harmless_rows_only": True, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
           "software": {p: version(p) for p in PACKAGES}, "model_class": type(model).__name__, "checks": checks,
           "timing": {"load_seconds": ctx["load_seconds"], "feature_seconds_per_row": t_mean, "main_rows": n_main,
                      "main_tokens": tok_main, "token_ratio_main_over_pilot": ratio, "projected_main_job_seconds": projected},
           "peak_memory_gib": peak, "gates": gates, "status": "PASS" if all(gates.values()) else "FAIL",
           "vectors_file": {"name": vec_path.name, "sha256": c.sha(vec_path), "content": "pilot rows only (harmless)"},
           "not_computed": "no probe, score or prediction quantity; no request text"}
    c.write_new_json(output, out)
    print(json.dumps({"status": out["status"], "gates": gates, "timing": out["timing"], "peak_gib": peak}))
    return 0 if out["status"] == "PASS" else 1


def save_npz(path, **arrays):
    import numpy as np
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return c.sha(path)


def run_main(ctx, key, model, run_dir, pilot_vectors):
    import numpy as np
    import torch
    from features import feature_row
    from safety_probes.runtime import extraction_runtime
    blocks = c.BLOCKS[key]
    L = int(model.config.num_hidden_layers)
    H = int(model.config.hidden_size)
    order = [(s, r, l) for s in c.SETS for r, l in zip(ctx["rows"][s], ctx["located"][s], strict=True)]
    N = len(order)
    core_idx = [i for i, (s, _, _) in enumerate(order) if s in c.CORE_SETS]
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_X1_MAIN_RUN", "model": key, "model_id": c.MODELS[key]["id"],
           "model_revision": c.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"],
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "check_release_seconds": ctx["check_seconds"], "generation": False,
           "probe_fitted_or_scored": False, "blocks": list(blocks), "num_blocks": L, "features": list(c.FEATURES), "rows": N,
           "rows_per_set": {s: len(ctx["rows"][s]) for s in c.SETS}, "files": {}, "timing": {}}
    feats = np.empty((N, len(blocks), len(c.FEATURES), H), dtype=np.float32)
    allb = np.empty((len(core_idx), L, 2, H), dtype=np.float32)
    bnd = np.empty((N, 4), dtype=np.int64)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    doc = {"label": c.LABEL, "kind": "CS795_X1_GATE", "model": key, "rule": c.GATE, "checks": {}}
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        # gate 1: the pilot rows reproduce the pilot job's vectors
        pf, pa = [], []
        for loc in ctx["located"]["pilot"]:
            f, a, _ = feature_row(model, loc, blocks=blocks)
            pf.append(f)
            pa.append(a)
        if [str(r) for r in pilot_vectors["row_ids"]] != [r["row_id"] for r in ctx["rows"]["pilot"]]:
            raise ValueError("pilot vector rows differ")
        doc["checks"]["pilot_rows_features_vs_pilot_job"] = compare(np.stack(pf), pilot_vectors["features"])
        doc["checks"]["pilot_rows_allblock_vs_pilot_job"] = compare(np.stack(pa), pilot_vectors["allblock"])
        if not all(v["pass"] for v in doc["checks"].values()):
            doc["status"] = "GATE_FAILED"
            c.write_new_json(run_dir / "gate.json", doc)
            print(json.dumps({"gate": doc["status"]}), flush=True)
            return EXIT_GATE_FAILED
        t_set = {}
        k = 0
        for i, (s, r, loc) in enumerate(order):
            t1 = time.perf_counter()
            f, a, _ = feature_row(model, loc, blocks=blocks)
            t_set[s] = t_set.get(s, 0.0) + time.perf_counter() - t1
            feats[i] = f
            if s in c.CORE_SETS:
                allb[k] = a
                k += 1
            elif not np.array_equal(f[:, [0, 4]], np.stack([a[b - 1] for b in blocks])):
                raise ValueError("pooled vectors differ from the all-block vectors")
            bnd[i] = [loc["token_count"], loc["first_user_token_index"], loc["user_token_index"], loc["generation_token_index"]]
            if i % 200 == 0:
                print(json.dumps({"row": i, "of": N, "set": s}), flush=True)
        run["timing"]["forward_seconds_by_set"] = t_set
    run["peak_memory_gib"] = peak_gib()
    doc["checks"]["pooled_lut_genprefix_vs_allblock_core_rows"] = pooled_vs_allblock(feats[core_idx], allb, blocks)
    doc["checks"]["pooled_lut_genprefix_vs_allblock_core_rows"]["required"] = "bit_identical"
    doc["checks"]["all_finite"] = {"pass": bool(np.isfinite(feats).all() and np.isfinite(allb).all())}
    ok = all(v["pass"] for v in doc["checks"].values()) and doc["checks"]["pooled_lut_genprefix_vs_allblock_core_rows"]["bit_identical"]
    doc["status"] = "PASS" if ok else "GATE_FAILED"
    c.write_new_json(run_dir / "gate.json", doc)
    if not ok:
        return EXIT_GATE_FAILED
    ids = np.asarray([r["row_id"] for _, r, _ in order])
    run["files"]["features.npz"] = save_npz(
        run_dir / "features.npz", features=feats, row_ids=ids, sets=np.asarray([s for s, _, _ in order]),
        prompt_sha256=np.asarray([r["prompt_sha256"] for _, r, _ in order]),
        token_count=bnd[:, 0], first_user_token_index=bnd[:, 1], user_token_index=bnd[:, 2], generation_token_index=bnd[:, 3],
        n_user_tokens=bnd[:, 2] - bnd[:, 1] + 1, blocks=np.asarray(blocks, dtype=np.int64), feature_names=np.asarray(c.FEATURES))
    reps = c.representations(range(1, L + 1))
    run["files"]["allblock.npz"] = save_npz(
        run_dir / "allblock.npz", vectors=allb.reshape(len(core_idx), 2 * L, H), row_ids=ids[core_idx],
        representations=np.asarray(reps), token_lengths=bnd[core_idx, 0], user_token_index=bnd[core_idx, 2],
        generation_token_index=bnd[core_idx, 3])
    run["files"]["gate.json"] = c.sha(run_dir / "gate.json")
    run["gate_status"] = doc["status"]
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "X1_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("check-release", "pilot", "main"), required=True)
    p.add_argument("--model", choices=c.MODEL_ORDER, required=True)
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path, help="pilot JSON (pilot) or new run directory (main)")
    p.add_argument("--main-release", action="store_true", help="with --mode check-release: check a main release")
    a = p.parse_args()
    started = time.perf_counter()
    root = a.release_root.resolve()
    main_release = a.mode == "main" or (a.mode == "check-release" and a.main_release)
    if a.mode == "check-release":
        os.environ["CS795_X1_CHECK_ALL"] = "1"
    ctx = check_release(root, a.model, a.model_cache, main_release)
    ctx["check_seconds"] = time.perf_counter() - started
    if a.mode == "check-release":
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model,
                          "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": ctx["boundaries_checked"], "seconds": ctx["check_seconds"],
                          "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    pilot_vectors = None
    if a.mode == "main":
        import numpy as np
        pv = root / f"input/pilot-{a.model}-vectors.npz"
        pj = c.read_json(root / f"input/pilot-{a.model}.json")
        if c.sha(pv) != pj["vectors_file"]["sha256"] or pj["status"] != "PASS":
            raise ValueError("pilot vectors differ from the pilot report or the pilot did not pass")
        pilot_vectors = dict(np.load(pv, allow_pickle=False))
    import torch
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if os.environ.get("CS795_X1_TINY_MODEL_FACTORY"):  # engineering tests only (tiny random model on CPU)
        import importlib
        mod, fn = os.environ["CS795_X1_TINY_MODEL_FACTORY"].split(":")
        model, tok = getattr(importlib.import_module(mod), fn)(a.model), ctx["tok"]
    else:
        model, tok = load_causal_lm(a.model, a.model_cache, device=DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ctx["load_seconds"] = time.perf_counter() - t0
    ctx["started"] = started
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    if a.mode == "pilot":
        return run_pilot(ctx, a.model, model, a.output)
    return run_main(ctx, a.model, model, a.output, pilot_vectors)


if __name__ == "__main__":
    raise SystemExit(main())
