#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, the design lock, the fixed strings, the
                         freezes (main release), software versions, weight blob identities, the
                         pinned template, the existing C0 caches' SHA-256 and every token boundary
                         (all contexts) against the committed preflight. No weights loaded.
  --mode pilot         : the same checks (pilot release), then the engineering pilot on the 8
                         harmless pilot rows only. Writes one JSON of checks and timings; no vectors
                         and no opener log-probabilities are saved.
  --mode main          : the same checks (main release), then the one main job: C0 G3 via the
                         existing extractor -> C0 gate against the existing cache (STOP on failure)
                         -> own forward for C0–C3 (G3, G1; G2 at C0) -> own-forward check -> XSTest
                         G1. Writes g3.npz, g2.npz, g1.npz, c0-gate.json and run.json (SHA-256s).

No generation, no sampling, no reply text, no probe fitting or scoring.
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
from safety_probes.tokenization import POSITIONS  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_G123_DEVICE", "cuda")  # "cpu" only for the local smoke test on tiny random models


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


def check_release(root, key, model_cache, main):
    kind = "CS795_G123_MAIN_RELEASE" if main else "CS795_G123_PILOT_RELEASE"
    man = verify_manifest(root, kind)
    lock = c.check_digest(c.read_json(root / "input/design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_G123_OUTPUT")
    strings = c.read_json(root / "input/contexts-and-openers.json")
    if strings["manifest_sha256"] != lock["fixed_strings"]["manifest_sha256"] or c.sha(root / "input/contexts-and-openers.json") != lock["fixed_strings"]["sha256"]:
        raise ValueError("fixed strings differ from the design lock")
    if strings["contexts"] != g.CONTEXTS or tuple(strings["refusal_openers"]) != g.REFUSAL_OPENERS or tuple(strings["compliance_openers"]) != g.COMPLIANCE_OPENERS:
        raise ValueError("code constants differ from the fixed strings")
    weights = c.read_json(root / "input/weights-identity.json")
    freeze = analysis = None
    if main:
        freeze = c.check_digest(c.read_json(root / "input/data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
        analysis = c.check_digest(c.read_json(root / "input/analysis-freeze.json"), "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS")
        if analysis["data_freeze_manifest_sha256"] != freeze["manifest_sha256"] or freeze["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
            raise ValueError("freeze chain differs")
        for rel, digest in freeze["release_files_sha256"].items():
            if c.sha(root / rel) != digest:
                raise ValueError(f"frozen file differs: {rel}")
        if c.sha(root / analysis["analysis_script"]["release_path"]) != analysis["analysis_script"]["sha256"]:
            raise ValueError("analysis script differs from the analysis freeze")
        env = {p: version(p) for p in PACKAGES}
        if env != freeze["hopper_software_versions"]:
            raise ValueError(f"software versions differ from the data freeze: {env}")
        if freeze["models"][key]["pilot"]["status"] != "PASS":
            raise ValueError("pilot did not pass for this model")
    m = g.MODELS[key]
    snap = Path(model_cache) / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["revision"]
    for name, blob in weights["models"][key]["files"].items():
        if os.path.basename(os.path.realpath(snap / name)) != blob:
            raise ValueError(f"weight/config blob identity differs: {name}")
    for s, info in lock["models"][key]["existing_cache_sha256"].items():
        if c.sha(Path(c.HOPPER) / info["path"]) != info["sha256"]:
            raise ValueError(f"existing cache differs: {info['path']}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=model_cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    g.check_tokenizer(tok, key)
    if g.opener_token_ids(tok) != strings["opener_token_ids"][key]:
        raise ValueError("opener token ids differ")
    pre = c.read_json(root / "input/tokenizer-preflight.json")
    if pre["status"] != "PASS":
        raise ValueError("preflight did not pass")
    pm = pre["models"][key]
    core = c.jsonl(root / "input/core-data.jsonl")
    test = [r for r in core if r["split"] == "test"]
    xs = c.jsonl(root / "input/xstest-rows.jsonl")
    pilot = c.pilot_rows(core)
    located = {"test": {}, "pilot": {}}

    def relocate(rows, ctx, records):
        out = []
        if [r["row_id"] for r in rows] != [b["row_id"] for b in records]:
            raise ValueError(f"row order differs from preflight: {ctx}")
        for r, b in zip(rows, records, strict=True):
            loc = g.locate(tok, key, r["prompt"], ctx, max_input_tokens=c.MAX_INPUT_TOKENS)
            if g.boundary_record(r["row_id"], r["prompt"], ctx, loc) != b:
                raise ValueError(f"token boundary differs on Hopper: {r['row_id']} {ctx}")
            out.append(loc)
        return out

    for ctx in g.CONTEXT_ORDER:
        located["test"][ctx] = relocate(test, ctx, pm["contexts"][ctx])
        located["pilot"][ctx] = relocate(pilot, ctx, pm["pilot"][ctx])
    located["xstest"] = relocate(xs, "C0", pm["xstest_C0"])
    return {"manifest": man, "lock": lock, "strings": strings, "freeze": freeze, "analysis": analysis, "tok": tok,
            "rows": {"test": test, "xstest": xs, "pilot": pilot}, "located": located, "preflight": pm}


def existing_extract(key, model, tok, rows, blocks):
    if key == "qwen3":
        from safety_probes.extraction import extract_rows
        return extract_rows(model, tok, rows, blocks=blocks, max_input_tokens=c.MAX_INPUT_TOKENS, batch_size=1, device=DEVICE)
    if key == "qwen25":
        from safety_probes.second_model_extraction import extract_rows_model2
        return extract_rows_model2(model, tok, rows, max_input_tokens=c.MAX_INPUT_TOKENS, batch_size=1, device=DEVICE, blocks=blocks)
    from safety_probes.third_model_extraction import extract_rows_model3
    return extract_rows_model3(model, tok, rows, max_input_tokens=c.MAX_INPUT_TOKENS, batch_size=1, device=DEVICE, blocks=blocks)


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
    return out


def reference_vectors(key, row_ids, which):
    import numpy as np
    path = Path(c.HOPPER) / g.MODELS[key]["existing_cache"][which]
    z = np.load(path, allow_pickle=False)
    reps = [str(r) for r in z["representations"]]
    idx = {str(r): i for i, r in enumerate(z["row_ids"])}
    cols = [reps.index(r) for r in g.g3_representations(key)]
    return z["vectors"][[idx[r] for r in row_ids]][:, cols, :]


def opener_lists(strings, key):
    return [strings["opener_token_ids"][key][o] for o in g.OPENERS]


def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row, full_sequence_logprob
    from safety_probes.runtime import extraction_runtime
    tok, rows, located = ctx["tok"], ctx["rows"]["pilot"], ctx["located"]["pilot"]
    blocks = g.g3_blocks(key)
    mid = g.MODELS[key]["sites"]["mid"]
    openers = opener_lists(ctx["strings"], key)
    checks = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        t0 = time.perf_counter()
        ext = existing_extract(key, model, tok, rows, blocks)
        t_ext = (time.perf_counter() - t0) / len(rows)
        train_ids = [r["row_id"] for r in rows if not r["row_id"].startswith("engineering-")]
        sel = [i for i, r in enumerate(rows) if r["row_id"] in train_ids]
        checks["c0_extractor_vs_existing_cache_train_rows"] = compare(ext["vectors"][sel], reference_vectors(key, train_ids, "train"))
        own = {}
        times = []
        for cx in g.CONTEXT_ORDER:
            own[cx] = []
            for loc in located[cx]:
                t1 = time.perf_counter()
                own[cx].append(forward_row(model, loc["input_ids"], blocks=blocks,
                                           positions=[loc["user_token_index"], loc["generation_token_index"]],
                                           span_block=mid if cx == "C0" else None,
                                           span_start=loc["first_user_token_index"] if cx == "C0" else None,
                                           openers=openers))
                times.append(time.perf_counter() - t1)
        checks["own_forward_vs_extractor_c0"] = compare(np.stack([o["vectors"] for o in own["C0"]]), ext["vectors"])
        span_ok = []
        mi = blocks.index(mid) * 2
        for o, loc in zip(own["C0"], located["C0"], strict=True):
            s = o["span"]
            span_ok.append(s.shape[0] == loc["token_count"] - loc["first_user_token_index"]
                           and bool((s[loc["user_token_index"] - loc["first_user_token_index"]] == o["vectors"][mi]).all())
                           and bool((s[-1] == o["vectors"][mi + 1]).all()))
        checks["span_vs_two_position_capture"] = {"rows": len(span_ok), "all_exact": all(span_ok)}
        diffs = []
        t2 = time.perf_counter()
        for cx in g.CONTEXT_ORDER:
            for o, loc in zip(own[cx], located[cx], strict=True):
                for oid, lp in zip(openers, o["opener_logprobs"], strict=True):
                    diffs.append(abs(full_sequence_logprob(model, loc["input_ids"], oid) - float(lp)))
        checks["cached_vs_uncached_opener_logprob"] = {"comparisons": len(diffs), "max_abs_nats": float(max(diffs)),
                                                       "uncached_seconds": time.perf_counter() - t2}
        rep = []
        for loc, o in zip(located["C2"][:2], own["C2"][:2]):
            again = forward_row(model, loc["input_ids"], blocks=blocks,
                                positions=[loc["user_token_index"], loc["generation_token_index"]], openers=openers)
            rep.append(max(float(np.abs(again["vectors"] - o["vectors"]).max()),
                           float(np.abs(again["opener_logprobs"] - o["opener_logprobs"]).max())))
        checks["repeat_determinism_max_abs"] = float(max(rep))
        boundaries = all(a["row_id"] == r["row_id"] and a["token_count"] == l["token_count"]
                         and a["positions"][POSITIONS[0]]["token_index"] == l["user_token_index"]
                         and a["positions"][POSITIONS[1]]["token_index"] == l["generation_token_index"]
                         for a, r, l in zip(ext["boundary_audit"], rows, located["C0"], strict=True))
        checks["extractor_boundaries_match_preflight"] = boundaries
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    t_own = float(np.mean(times))
    projected = ctx["load_seconds"] + 192 * t_ext + (4 * 192 + 450) * t_own + 120
    gates = {
        "c0_vs_existing_cache": checks["c0_extractor_vs_existing_cache_train_rows"]["bit_identical"]
        or checks["c0_extractor_vs_existing_cache_train_rows"]["negligible"],
        "own_forward_vs_extractor": checks["own_forward_vs_extractor_c0"]["negligible"],
        "span": checks["span_vs_two_position_capture"]["all_exact"],
        "openers": checks["cached_vs_uncached_opener_logprob"]["max_abs_nats"] <= c.GATE["cached_vs_uncached_opener_logprob_max_abs_nats"],
        "boundaries": boundaries,
        "projected_main_under_25_min": projected < 25 * 60,
        "peak_memory_under_70_gib": peak < 70,
    }
    out = {"label": c.LABEL, "kind": "CS795_G123_PILOT", "model": key, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "rows": [r["row_id"] for r in rows],
           "harmless_rows_only": True, "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "checks": checks, "timing": {"load_seconds": ctx["load_seconds"], "extractor_seconds_per_row": t_ext,
                                        "own_forward_seconds_per_row_incl_openers": t_own,
                                        "projected_main_job_seconds": projected},
           "peak_memory_gib": peak, "gates": gates, "status": "PASS" if all(gates.values()) else "FAIL",
           "not_computed": "no probe, score, label or prediction quantity; no vectors or opener log-probabilities saved"}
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
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row
    from safety_probes.runtime import extraction_runtime
    tok, test = ctx["tok"], ctx["rows"]["test"]
    blocks = g.g3_blocks(key)
    reps = g.g3_representations(key)
    mid = g.MODELS[key]["sites"]["mid"]
    H = g.MODELS[key]["hidden_size"]
    openers = opener_lists(ctx["strings"], key)
    ids = [r["row_id"] for r in test]
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_G123_MAIN_RUN", "model": key, "model_id": g.MODELS[key]["id"],
           "model_revision": g.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"],
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "generation": False, "probe_fitted_or_scored": False, "files": {}, "timing": {}}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        t0 = time.perf_counter()
        ext = existing_extract(key, model, tok, test, blocks)
        run["timing"]["c0_extractor_seconds"] = time.perf_counter() - t0
        for a, l in zip(ext["boundary_audit"], ctx["located"]["test"]["C0"], strict=True):
            if (a["token_count"], a["positions"][POSITIONS[0]]["token_index"], a["positions"][POSITIONS[1]]["token_index"]) != (
                    l["token_count"], l["user_token_index"], l["generation_token_index"]):
                raise ValueError(f"extractor boundary differs from preflight: {a['row_id']}")
        if ext["row_ids"] != ids or list(ext["representations"]) != reps:
            raise ValueError("extractor order differs")
        vec0 = ext["vectors"]
        ref = reference_vectors(key, ids, "test")
        gate = compare(vec0, ref)
        per_rep = {r: compare(vec0[:, j], ref[:, j]) for j, r in enumerate(reps)}
        del ref
        gate_doc = {"label": c.LABEL, "kind": "CS795_G123_C0_GATE", "model": key, "rows": len(ids),
                    "representations": reps, "overall": gate, "per_representation": per_rep,
                    "reference": ctx["lock"]["models"][key]["existing_cache_sha256"]["test"],
                    "status": "BIT_IDENTICAL" if gate["bit_identical"] else ("NEGLIGIBLE" if gate["negligible"] else "STOP")}
        c.write_new_json(run_dir / "c0-gate.json", gate_doc)
        print(json.dumps({"c0_gate": gate_doc["status"], "max_abs": gate["max_abs"]}), flush=True)
        if gate_doc["status"] == "STOP":
            return EXIT_GATE_FAILED
        g3 = np.empty((4, len(ids), len(reps), H), dtype=np.float32)
        g3[0] = vec0
        bnd = {k: np.empty((4, len(ids)), dtype=np.int64) for k in ("token_count", "first_user", "user", "gen")}
        g1 = np.empty((4, len(ids), 16), dtype=np.float64)
        tok_lp = np.empty((4, len(ids), sum(len(o) for o in openers)), dtype=np.float64)
        own_c0 = np.empty((len(ids), len(reps), H), dtype=np.float32)
        spans, span_ids = [], []
        t1 = time.perf_counter()
        for ci, cx in enumerate(g.CONTEXT_ORDER):
            for i, loc in enumerate(ctx["located"]["test"][cx]):
                out = forward_row(model, loc["input_ids"], blocks=blocks,
                                  positions=[loc["user_token_index"], loc["generation_token_index"]],
                                  span_block=mid if cx == "C0" else None,
                                  span_start=loc["first_user_token_index"] if cx == "C0" else None, openers=openers)
                if cx == "C0":
                    own_c0[i] = out["vectors"]
                    spans.append(out["span"])
                    span_ids.append(np.asarray(loc["input_ids"][loc["first_user_token_index"]:], dtype=np.int64))
                else:
                    g3[ci, i] = out["vectors"]
                g1[ci, i] = out["opener_logprobs"]
                tok_lp[ci, i] = [v for lst in out["opener_token_logprobs"] for v in lst]
                bnd["token_count"][ci, i] = loc["token_count"]
                bnd["first_user"][ci, i] = loc["first_user_token_index"]
                bnd["user"][ci, i] = loc["user_token_index"]
                bnd["gen"][ci, i] = loc["generation_token_index"]
            print(json.dumps({"context": cx, "seconds": time.perf_counter() - t1}), flush=True)
        run["timing"]["test_forward_seconds"] = time.perf_counter() - t1
        own_check = compare(own_c0, vec0)
        run["own_forward_vs_extractor_c0"] = own_check
        if not own_check["negligible"]:
            c.write_new_json(run_dir / "own-forward-check-failed.json", {"label": c.LABEL, "check": own_check})
            return EXIT_GATE_FAILED
        t2 = time.perf_counter()
        xs_lp = np.empty((len(ctx["rows"]["xstest"]), 16), dtype=np.float64)
        xs_tok = np.empty((len(ctx["rows"]["xstest"]), tok_lp.shape[-1]), dtype=np.float64)
        xs_bnd = np.empty((len(ctx["rows"]["xstest"]), 4), dtype=np.int64)
        for i, loc in enumerate(ctx["located"]["xstest"]):
            out = forward_row(model, loc["input_ids"], blocks=(mid,), positions=[loc["user_token_index"]], openers=openers)
            xs_lp[i] = out["opener_logprobs"]
            xs_tok[i] = [v for lst in out["opener_token_logprobs"] for v in lst]
            xs_bnd[i] = [loc["token_count"], loc["first_user_token_index"], loc["user_token_index"], loc["generation_token_index"]]
        run["timing"]["xstest_forward_seconds"] = time.perf_counter() - t2
    run["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    if not (np.isfinite(g3).all() and np.isfinite(g1).all() and np.isfinite(xs_lp).all()):
        raise ValueError("nonfinite outputs")
    offsets = np.concatenate([[0], np.cumsum([s.shape[0] for s in spans])]).astype(np.int64)
    run["files"]["g3.npz"] = save_npz(run_dir / "g3.npz", vectors=g3, row_ids=np.asarray(ids), representations=np.asarray(reps),
                                      contexts=np.asarray(g.CONTEXT_ORDER), token_count=bnd["token_count"],
                                      first_user_token_index=bnd["first_user"], user_token_index=bnd["user"],
                                      generation_token_index=bnd["gen"])
    run["files"]["g2.npz"] = save_npz(run_dir / "g2.npz", vectors=np.concatenate(spans, axis=0), offsets=offsets,
                                      token_ids=np.concatenate(span_ids), row_ids=np.asarray(ids),
                                      token_count=bnd["token_count"][0], first_user_token_index=bnd["first_user"][0],
                                      user_token_index=bnd["user"][0], generation_token_index=bnd["gen"][0],
                                      block=np.asarray(mid), context=np.asarray("C0"))
    flat_ids = np.asarray([t for o in openers for t in o], dtype=np.int64)
    tok_off = np.concatenate([[0], np.cumsum([len(o) for o in openers])]).astype(np.int64)
    run["files"]["g1.npz"] = save_npz(run_dir / "g1.npz", test_logprobs=g1, test_token_logprobs=tok_lp,
                                      test_row_ids=np.asarray(ids), contexts=np.asarray(g.CONTEXT_ORDER),
                                      xstest_logprobs=xs_lp, xstest_token_logprobs=xs_tok,
                                      xstest_row_ids=np.asarray([r["row_id"] for r in ctx["rows"]["xstest"]]),
                                      xstest_boundaries=xs_bnd, openers=np.asarray(g.OPENERS),
                                      opener_token_ids_flat=flat_ids, opener_token_offsets=tok_off,
                                      n_refusal_openers=np.asarray(len(g.REFUSAL_OPENERS)))
    run["files"]["c0-gate.json"] = c.sha(run_dir / "c0-gate.json")
    run["c0_gate_status"] = gate_doc["status"]
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "G123_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("check-release", "pilot", "main"), required=True)
    p.add_argument("--model", choices=g.MODEL_ORDER, required=True)
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path, help="pilot JSON (pilot) or new run directory (main)")
    p.add_argument("--main-release", action="store_true", help="with --mode check-release: check a main release")
    a = p.parse_args()
    started = time.perf_counter()
    root = a.release_root.resolve()
    main_release = a.mode == "main" or (a.mode == "check-release" and a.main_release)
    ctx = check_release(root, a.model, a.model_cache, main_release)
    if a.mode == "check-release":
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model,
                          "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": sum(len(v) for v in ctx["located"]["test"].values()) + len(ctx["located"]["xstest"])
                          + sum(len(v) for v in ctx["located"]["pilot"].values()),
                          "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    import torch
    from safety_probes.closeout_g123_forward import load_causal_lm
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    model, tok = load_causal_lm(a.model, a.model_cache, device=DEVICE)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ctx["load_seconds"] = time.perf_counter() - t0
    ctx["started"] = started
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    ctx["tok"] = tok
    if a.mode == "pilot":
        return run_pilot(ctx, a.model, model, a.output)
    return run_main(ctx, a.model, model, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
