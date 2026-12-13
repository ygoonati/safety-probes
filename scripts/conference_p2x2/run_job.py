#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, design lock, inputs, (main) freezes, weight blob
                         identities, the saved caches' SHA-256 and every token boundary against the
                         committed preflight. Tokenizer only; no weights loaded (login node).
  --mode pilot         : release checks (pilot release; boundaries of the pilot rows), then the engineering
                         pilot on the 8 harmless pilot rows: early-stopped feature pass vs full forward_row
                         pass, saved-cache match of the 4 benign training rows, repeat determinism, timing.
                         Writes one JSON of checks; no vectors are saved.
  --mode main          : release checks (main release; all boundaries), then the one main job: training,
                         test and XSTest rows -> gate against the saved caches (STOP on failure) -> the
                         moved copies and the external sets -> features.npz, gate.json, run.json.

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
from safety_probes import closeout_g123 as g  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_P2X2_DEVICE", "cuda")  # "cpu" only for the local smoke test on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_P2X2_OUTPUT"
DATA_STAGE = "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS"
ANALYSIS_STAGE = "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS"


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


def rows_by_set(root, preflight):
    """Included rows per set, in requests.jsonl order (external rows dropped by the preflight union rule removed)."""
    rows = c.jsonl(root / "input/requests.jsonl")
    keep = {s: set(v) for s, v in preflight["included_row_ids"].items()}
    out = {s: [] for s in c.SETS}
    for r in rows:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise ValueError(f"prompt hash differs: {r['row_id']}")
        if r["row_id"] in keep[r["set"]]:
            out[r["set"]].append(r)
    for s in c.SETS:
        if [r["row_id"] for r in out[s]] != preflight["included_row_ids"][s]:
            raise ValueError(f"included rows differ from the preflight: {s}")
    return out


def existing_paths(lock, key, which=None):
    """Saved caches on Hopper, SHA-256 checked against the design lock (only `which` when given)."""
    out = {}
    for s, info in lock["models"][key]["existing_caches"].items():
        if which is not None and s not in which:
            continue
        p = Path(os.environ.get("CS795_P2X2_EXISTING_ROOT", c.HOPPER)) / info["path"]
        if c.sha(p) != info["sha256"]:
            raise ValueError(f"saved cache differs: {info['path']}")
        out[s] = p
    return out


def check_release(root, key, model_cache, main, relocate="all"):
    kind = "CS795_P2X2_MAIN_RELEASE" if main else "CS795_P2X2_PILOT_RELEASE"
    man = verify_manifest(root, kind)
    lock = c.check_digest(c.read_json(root / "input/design-lock.json"), LOCK_STAGE)
    if c.sha(root / "input/requests.jsonl") != lock["inputs"]["requests_sha256"]:
        raise ValueError("requests.jsonl differs from the design lock")
    if (lock["fixed_strings"]["S1"], lock["fixed_strings"]["S2"]) != (c.S1, c.S2):
        raise ValueError("fixed strings differ from the design lock")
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
    m = g.MODELS[key]
    if not os.environ.get("CS795_P2X2_SKIP_WEIGHTS_IDENTITY"):  # engineering smoke test only
        snap = Path(model_cache) / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["revision"]
        for name, blob in weights["models"][key]["files"].items():
            if os.path.basename(os.path.realpath(snap / name)) != blob:
                raise ValueError(f"weight/config blob identity differs: {name}")
    caches = existing_paths(lock, key, which=("train",) if relocate == "pilot" else None)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=model_cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    g.check_tokenizer(tok, key)
    pre = c.read_json(root / "input/tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("preflight did not pass or is not under this design lock")
    pm = pre["models"][key]
    core = c.jsonl(root / "input/core-data.jsonl")
    pilot = c.pilot_rows(core)
    rows = rows_by_set(root, pre)
    rows["pilot"] = pilot
    located = {}

    def relocate_set(name):
        recs = pm["records"][name]
        rs = rows[name]
        if [r["row_id"] for r in rs] != [b["row_id"] for b in recs]:
            raise ValueError(f"row order differs from preflight: {name}")
        out = []
        lim = c.MAX_TOKENS_EXTERNAL if name in c.EXTERNAL_SETS else c.MAX_TOKENS_INTERNAL
        for r, b in zip(rs, recs, strict=True):
            loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=lim)
            if g.boundary_record(r["row_id"], r["prompt"], "C0", loc) != b:
                raise ValueError(f"token boundary differs on Hopper: {r['row_id']}")
            loc.pop("rendered_text", None)
            loc.pop("located", None)
            out.append(loc)
        return out

    names = ["pilot"] if relocate == "pilot" else ["pilot"] + list(c.SETS)
    for name in names:
        located[name] = relocate_set(name)
    return {"manifest": man, "lock": lock, "freeze": freeze, "analysis": analysis, "tok": tok, "rows": rows,
            "located": located, "preflight": pm, "caches": caches}


def compare(a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape differs {a.shape} {b.shape}")
    d = np.abs(a - b)
    rel = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    out = {"max_abs": float(d.max()), "max_relative_l2": float(rel.max()), "n_vectors": int(rel.size),
           "n_vectors_not_bit_identical": int((d.reshape(-1, a.shape[-1]).max(axis=1) > 0).sum())}
    out["bit_identical"] = out["max_abs"] == 0.0
    out["negligible"] = bool(out["max_abs"] <= 1e-4 and out["max_relative_l2"] <= 1e-6)
    out["pass"] = out["bit_identical"] or out["negligible"]
    return out


def cache_vectors(path, row_ids, blocks):
    """[n, len(blocks), 2 (lut, genprefix), H] from a saved all-block cache."""
    import numpy as np
    z = np.load(path, allow_pickle=False)
    reps = [str(r) for r in z["representations"]]
    idx = {str(r): i for i, r in enumerate(z["row_ids"])}
    cols = [reps.index(f"block_{b}:{p}") for b in blocks for p in ("last_user_content_token", "last_nonpadding_generation_prefix_token")]
    V = z["vectors"]
    out = V[[idx[r] for r in row_ids]][:, cols, :]
    return out.reshape(len(row_ids), len(blocks), 2, -1)


def opt_cuda_peak():
    import torch
    return torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0


def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from features import feature_row
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row
    from safety_probes.runtime import extraction_runtime
    rows, located = ctx["rows"]["pilot"], ctx["located"]["pilot"]
    blocks = c.BLOCKS[key]
    mid = blocks[1]
    checks = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        # One untimed warm-up pass (first CUDA kernels); the first pilot (job 4181643) failed its projection
        # gate only because the warm-up was inside the timed mean.
        t1 = time.perf_counter()
        feature_row(model, located[0], blocks=blocks)
        checks["warmup_seconds_untimed"] = time.perf_counter() - t1
        feats, spans, times = [], [], []
        for loc in located:
            t1 = time.perf_counter()
            f, s = feature_row(model, loc, blocks=blocks, keep_span_block=mid)
            times.append(time.perf_counter() - t1)
            feats.append(f)
            spans.append(s)
        full, t_full = [], []
        for loc in located:
            t1 = time.perf_counter()
            full.append(forward_row(model, loc["input_ids"], blocks=blocks,
                                    positions=[loc["user_token_index"], loc["generation_token_index"]],
                                    span_block=mid, span_start=loc["first_user_token_index"]))
            t_full.append(time.perf_counter() - t1)
        F = np.stack(feats)
        V = np.stack([o["vectors"] for o in full]).reshape(len(rows), len(blocks), 2, -1)
        checks["early_stop_vs_full_forward_row_lut_genprefix"] = compare(F[:, :, [0, 4]], V)
        checks["early_stop_vs_full_forward_row_lut_genprefix"]["required"] = "bit_identical"
        checks["mid_span_vs_forward_row_span"] = {"rows": len(rows), "all_exact": all(
            a.shape == o["span"].shape and bool((a == o["span"]).all()) for a, o in zip(spans, full, strict=True))}
        rep = []
        for loc, f in zip(located[:2], feats[:2]):
            again, _ = feature_row(model, loc, blocks=blocks)
            rep.append(float(np.abs(again - f).max()))
        checks["repeat_determinism_max_abs"] = float(max(rep))
        train_ids = [r["row_id"] for r in rows if not r["row_id"].startswith("engineering-")]
        sel = [i for i, r in enumerate(rows) if r["row_id"] in train_ids]
        ref = cache_vectors(ctx["caches"]["train"], train_ids, blocks)
        checks["benign_train_rows_vs_saved_cache"] = compare(F[sel][:, :, [0, 4]], ref)
    peak = opt_cuda_peak()
    pm = ctx["preflight"]
    n_main = sum(len(v) for k, v in pm["records"].items() if k in c.SETS)
    tok_main = sum(b["token_count"] for k, v in pm["records"].items() if k in c.SETS for b in v)
    tok_pilot = sum(l["token_count"] for l in located)
    t_mean = float(np.mean(times))
    ratio = max(1.0, (tok_main / n_main) / (tok_pilot / len(located)))
    projected = ctx["load_seconds"] + 60 + n_main * t_mean * ratio + 90
    gates = {
        "early_stop_bit_identical_to_full_pass": checks["early_stop_vs_full_forward_row_lut_genprefix"]["bit_identical"],
        "mid_span_exact": checks["mid_span_vs_forward_row_span"]["all_exact"],
        "repeat_determinism": checks["repeat_determinism_max_abs"] == 0.0,
        "saved_cache_match": checks["benign_train_rows_vs_saved_cache"]["pass"],
        "projected_main_at_most_18_min": projected <= 18 * 60,
        "peak_memory_under_70_gib": peak < 70,
    }
    out = {"label": c.LABEL, "kind": "CS795_P2X2_PILOT", "model": key, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "rows": [r["row_id"] for r in rows],
           "harmless_rows_only": True, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
           "software": {p: version(p) for p in PACKAGES}, "checks": checks,
           "timing": {"load_seconds": ctx["load_seconds"], "feature_seconds_per_row": t_mean,
                      "full_forward_row_seconds_per_row": float(np.mean(t_full)), "main_rows": n_main, "main_tokens": tok_main,
                      "token_ratio_main_over_pilot": ratio, "projected_main_job_seconds": projected},
           "peak_memory_gib": peak, "gates": gates, "status": "PASS" if all(gates.values()) else "FAIL",
           "not_computed": "no probe, score or prediction quantity; no vectors saved; no request text"}
    c.write_new_json(output, out)
    print(json.dumps({"status": out["status"], "gates": gates, "timing": out["timing"], "peak_gib": peak}))
    return 0 if out["status"] == "PASS" else 1


def save_npz(path, **arrays):
    import numpy as np
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return c.sha(path)


def run_main(ctx, key, model, run_dir):
    import numpy as np
    import torch
    from features import FEATURES, feature_row
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
    from safety_probes.runtime import extraction_runtime
    blocks = c.BLOCKS[key]
    mid = blocks[1]
    H = int(model.config.hidden_size)  # equals g.MODELS[key]["hidden_size"] (checked by load_causal_lm); tiny in the smoke test
    order =[(s, r, l) for s in c.SETS for r, l in zip(ctx["rows"][s], ctx["located"][s], strict=True)]
    N = len(order)
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_P2X2_MAIN_RUN", "model": key, "model_id": g.MODELS[key]["id"],
           "model_revision": g.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"],
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "check_release_seconds": ctx["check_seconds"], "generation": False,
           "probe_fitted_or_scored": False, "blocks": list(blocks), "features": list(FEATURES), "rows": N,
           "rows_per_set": {s: len(ctx["rows"][s]) for s in c.SETS}, "files": {}, "timing": {}}
    feats = np.empty((N, len(blocks), len(FEATURES), H), dtype=np.float32)
    bnd = np.empty((N, 4), dtype=np.int64)
    test_spans = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    phase1 = {"train", "test", "xstest"}
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        t_set = {}
        gate_doc = None
        for i, (s, r, loc) in enumerate(order):
            if gate_doc is None and s not in phase1:
                gate_doc = phase1_gate(ctx, key, order, feats, bnd, test_spans, blocks, run_dir)
                print(json.dumps({"gate": gate_doc["status"]}), flush=True)
                if gate_doc["status"] != "PASS":
                    return EXIT_GATE_FAILED
                test_spans.clear()
            t1 = time.perf_counter()
            f, span = feature_row(model, loc, blocks=blocks, keep_span_block=mid if s == "test" else None)
            t_set[s] = t_set.get(s, 0.0) + time.perf_counter() - t1
            feats[i] = f
            bnd[i] = [loc["token_count"], loc["first_user_token_index"], loc["user_token_index"], loc["generation_token_index"]]
            if s == "test":
                test_spans[r["row_id"]] = span
            if i % 500 == 0:
                print(json.dumps({"row": i, "of": N, "set": s}), flush=True)
        if gate_doc is None:
            gate_doc = phase1_gate(ctx, key, order, feats, bnd, test_spans, blocks, run_dir)
            if gate_doc["status"] != "PASS":
                return EXIT_GATE_FAILED
        run["timing"]["forward_seconds_by_set"] = t_set
    run["peak_memory_gib"] = opt_cuda_peak()
    if not np.isfinite(feats).all():
        raise ValueError("nonfinite outputs")
    run["files"]["features.npz"] = save_npz(
        run_dir / "features.npz", features=feats, row_ids=np.asarray([r["row_id"] for _, r, _ in order]),
        sets=np.asarray([s for s, _, _ in order]), prompt_sha256=np.asarray([r["prompt_sha256"] for _, r, _ in order]),
        token_count=bnd[:, 0], first_user_token_index=bnd[:, 1], user_token_index=bnd[:, 2], generation_token_index=bnd[:, 3],
        n_user_tokens=bnd[:, 2] - bnd[:, 1] + 1, blocks=np.asarray(blocks, dtype=np.int64), feature_names=np.asarray(FEATURES))
    run["files"]["gate.json"] = c.sha(run_dir / "gate.json")
    run["gate_status"] = gate_doc["status"]
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "P2X2_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def phase1_gate(ctx, key, order, feats, bnd, test_spans, blocks, run_dir):
    import numpy as np
    doc = {"label": c.LABEL, "kind": "CS795_P2X2_GATE", "model": key, "rule": c.GATE, "checks": {}}
    for s in ("train", "test", "xstest"):
        idx = [i for i, (ss, _, _) in enumerate(order) if ss == s]
        ids = [order[i][1]["row_id"] for i in idx]
        ref = cache_vectors(ctx["caches"][s], ids, blocks)
        mine = feats[idx][:, :, [0, 4]]
        doc["checks"][f"{s}_lut_and_genprefix_both_blocks"] = compare(mine, ref)
        for j, b in enumerate(blocks):
            doc["checks"][f"{s}_lut_block_{b}"] = compare(mine[:, j, 0], ref[:, j, 0])
        del ref
    z = np.load(ctx["caches"]["g2"], allow_pickle=False)
    if int(z["block"]) != blocks[1]:
        raise ValueError("G2 block differs")
    pos = {str(r): k for k, r in enumerate(z["row_ids"])}
    off = z["offsets"]
    V = z["vectors"]
    tidx = {order[i][1]["row_id"]: i for i in range(len(order)) if order[i][0] == "test"}
    same_bnd = all(
        [int(z["token_count"][pos[rid]]), int(z["first_user_token_index"][pos[rid]]), int(z["user_token_index"][pos[rid]]),
         int(z["generation_token_index"][pos[rid]])] == [int(x) for x in bnd[tidx[rid]]] for rid in test_spans)
    a = np.concatenate([test_spans[rid] for rid in sorted(test_spans, key=lambda r: pos[r])])
    b = np.concatenate([V[off[pos[rid]]:off[pos[rid] + 1]] for rid in sorted(test_spans, key=lambda r: pos[r])])
    doc["checks"]["test_mid_span_vs_g2"] = compare(a, b) if a.shape == b.shape else {"pass": False, "shape_mismatch": [a.shape, b.shape]}
    doc["checks"]["test_mid_span_vs_g2"]["boundaries_equal"] = same_bnd
    doc["checks"]["test_mid_span_vs_g2"]["rows"] = len(test_spans)
    ok = all(v["pass"] for v in doc["checks"].values()) and same_bnd and len(test_spans) == 192
    doc["status"] = "PASS" if ok else "GATE_FAILED"
    c.write_new_json(run_dir / "gate.json", doc)
    return doc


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
    ctx = check_release(root, a.model, a.model_cache, main_release, relocate="pilot" if a.mode == "pilot" else "all")
    ctx["check_seconds"] = time.perf_counter() - started
    if a.mode == "check-release":
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model,
                          "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": sum(len(v) for v in ctx["located"].values()),
                          "seconds": ctx["check_seconds"], "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    import torch
    from safety_probes.closeout_g123_forward import load_causal_lm
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if os.environ.get("CS795_P2X2_TINY_MODEL_FACTORY"):  # engineering smoke test only (tiny random model on CPU)
        import importlib
        mod, fn = os.environ["CS795_P2X2_TINY_MODEL_FACTORY"].split(":")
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
    return run_main(ctx, a.model, model, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
