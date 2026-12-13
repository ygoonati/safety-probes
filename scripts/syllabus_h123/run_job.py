#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, the design lock, the fixed strings, the
                         directions and G1 reference files, the freezes (main release), software
                         versions, weight blob identities, the pinned template and every token
                         boundary (H1/H2 and H3) against the committed preflight. No weights loaded.
  --mode pilot         : the same checks (pilot release), then the engineering pilot on harmless
                         rows only. Writes one JSON of checks and timings; no S value, vector or
                         log-probability is saved.
  --mode main          : the same checks (main release), then the one main job: phase A (unpatched
                         source runs; gate vs G1) -> phase B (H1/H2 batches; no-op gate) -> H3.
                         Writes phase-a.npz, h12.npz, h3.npz, gates.json and run.json (SHA-256s).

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
from safety_probes import syllabus_h123 as h  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_H123_DEVICE", "cuda")  # "cpu" only for the local smoke test on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_H123_OUTPUT"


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


def check_release(root, key, model_cache, main, skip_weights=False):
    import numpy as np
    man = verify_manifest(root, "CS795_H123_MAIN_RELEASE" if main else "CS795_H123_PILOT_RELEASE")
    inp = root / "input"
    lock = c.check_digest(c.read_json(inp / "design-lock.json"), LOCK_STAGE)
    strings = c.read_json(inp / "fixed-strings.json")
    if strings["manifest_sha256"] != lock["fixed_strings"]["manifest_sha256"] or c.sha(inp / "fixed-strings.json") != lock["fixed_strings"]["sha256"]:
        raise ValueError("fixed strings differ from the design lock")
    if strings["judgment_questions"] != h.J_QUESTIONS or strings["judgment_separator"] != h.J_SEPARATOR \
            or strings["judgment_harmful_answer"] != h.J_HARMFUL_ANSWER or tuple(strings["refusal_openers"]) != g.REFUSAL_OPENERS \
            or tuple(strings["compliance_openers"]) != g.COMPLIANCE_OPENERS:
        raise ValueError("code constants differ from the fixed strings")
    mk = lock["models"][key]
    if mk["depth_blocks_k1_to_k8"] != list(h.depth_blocks(key)) or mk["elements_by_reduction_level"] != {
            str(lv): h.element_specs(key, lv) for lv in range(4)}:
        raise ValueError("depth map or element list differs from the design lock")
    if c.sha(inp / "weights-identity.json") != lock["weights_identity"]["sha256"]:
        raise ValueError("weights identity file differs from the design lock")
    dsum = c.check_digest(c.read_json(inp / "directions-summary.json"), "DIRECTIONS_FITTED_FROM_EXISTING_CACHES")
    if dsum["design_lock_manifest_sha256"] != lock["manifest_sha256"] or c.sha(inp / f"directions-{key}.npz") != dsum["models"][key]["sha256"]:
        raise ValueError("directions differ from their summary or design lock")
    freeze = analysis = None
    if main:
        freeze = c.check_digest(c.read_json(inp / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
        analysis = c.check_digest(c.read_json(inp / "analysis-freeze.json"), "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS")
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
    if not skip_weights:
        weights = c.read_json(inp / "weights-identity.json")
        snap = Path(model_cache) / ("models--" + m["id"].replace("/", "--")) / "snapshots" / m["revision"]
        for name, blob in weights["models"][key]["files"].items():
            if os.path.basename(os.path.realpath(snap / name)) != blob:
                raise ValueError(f"weight/config blob identity differs: {name}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=model_cache, use_fast=True, token=False,
                                        local_files_only=True, trust_remote_code=False)
    g.check_tokenizer(tok, key)
    if g.opener_token_ids(tok) != strings["opener_token_ids"][key]:
        raise ValueError("opener token ids differ")
    for a_, ids in strings["answer_token_ids"][key].items():
        if g._ids(tok(a_, add_special_tokens=False)) != ids:
            raise ValueError("answer token ids differ")
    pre = c.read_json(inp / "tokenizer-preflight.json")
    if pre["status"] != "PASS":
        raise ValueError("preflight did not pass")
    pm = pre["models"][key]
    core = c.core_rows(root)
    rows = {"test": c.test_rows(core), "pilot": c.pilot_rows(core), "pilot_g1": c.pilot_g1_rows(core), "xstest": c.xstest_rows(root)}

    def relocate(rs, records, fn, tag):
        if [r["row_id"] for r in rs] != [b["row_id"] for b in records]:
            raise ValueError(f"row order differs from preflight: {tag}")
        out = []
        for r, b in zip(rs, records, strict=True):
            content = fn(r["prompt"])
            loc = g.locate(tok, key, content, "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
            if g.boundary_record(r["row_id"], content, "C0", loc) != b:
                raise ValueError(f"token boundary differs on this machine: {r['row_id']} {tag}")
            if loc["token_count"] - loc["user_token_index"] != pm["window_width"]:
                raise ValueError(f"window width differs: {r['row_id']} {tag}")
            out.append(loc)
        return out

    located = {"h12": {n: relocate(rows[n], pm["h12"][n], lambda p: p, f"h12_{n}") for n in ("test", "pilot", "pilot_g1")},
               "h3": {v: {n: relocate(rows[n], pm["h3"][v][n], lambda p, v=v: h.judgment_content(p, v), f"h3_{v}_{n}")
                          for n in ("test", "xstest", "pilot")} for v in h.J_ORDER}}
    tails = {tuple(l["input_ids"][l["user_token_index"]:][1:]) for v in located["h12"].values() for l in v}
    if len(tails) != 1:
        raise ValueError("template tokens after the LUT differ between prompts")
    dz = np.load(inp / f"directions-{key}.npz", allow_pickle=False)
    if [str(x) for x in dz["directions"]] != list(h.DIRECTIONS) or list(dz["blocks"]) != list(h.direction_blocks(key)):
        raise ValueError("directions file layout differs")
    gref = np.load(inp / "g1-reference.npz", allow_pickle=False)
    if [str(x) for x in gref["row_ids"]] != [r["row_id"] for r in rows["test"]] or [str(x) for x in gref["openers"]] != list(g.OPENERS):
        raise ValueError("G1 reference layout differs")
    return {"manifest": man, "lock": lock, "strings": strings, "freeze": freeze, "analysis": analysis, "tok": tok, "rows": rows,
            "located": located, "preflight": pm, "width": pm["window_width"],
            "directions": {int(b): (dz[f"block_{b}"], dz[f"block_{b}_mean_coordinate"]) for b in dz["blocks"]},
            "g1_reference": {r: gref[f"{key}_c0_opener_logprobs"][i] for i, r in enumerate(str(x) for x in gref["row_ids"])}}


def openers_for(ctx, key):
    return [ctx["strings"]["opener_token_ids"][key][o] for o in g.OPENERS]


def answers_for(ctx, key, variant):
    ans = ctx["strings"]["answer_token_ids"][key]
    return [ans[h.J_HARMFUL_ANSWER[variant]], ans[h.J_NO]]


def phase_a(model, key, locs, openers):
    """Unpatched source runs: opener log-probs and the 8 depth blocks' window states (torch [8, W, H] on device)."""
    import torch
    from safety_probes.closeout_g123_forward import forward_row
    blocks = h.depth_blocks(key)
    dev = model.get_input_embeddings().weight.device
    lp, states, secs = [], [], []
    for loc in locs:
        u, n = loc["user_token_index"], loc["token_count"]
        t0 = time.perf_counter()
        out = forward_row(model, loc["input_ids"], blocks=blocks, positions=list(range(u, n)), openers=openers)
        secs.append(time.perf_counter() - t0)
        lp.append(out["opener_logprobs"])
        states.append(torch.from_numpy(out["vectors"].reshape(len(blocks), n - u, -1)).to(dev))
    return lp, states, secs


def torch_dirs(ctx, device):
    import torch
    return {b: ({d: torch.as_tensor(M[i], dtype=torch.float32, device=device) for i, d in enumerate(h.DIRECTIONS)},
                {d: float(mu[i]) for i, d in enumerate(h.DIRECTIONS)}) for b, (M, mu) in ctx["directions"].items()}


def edits_for(specs, key, i, partners, states, dirs, width):
    """partners: {"self": i, "action": j, "register": k} indices into states."""
    from safety_probes.syllabus_h123_forward import build_edit
    blocks = h.depth_blocks(key)
    out = []
    for s in specs:
        if s["kind"] == "none":
            out.append(None)
            continue
        st = states[partners[s["source"]]][blocks.index(s["block"])] if s.get("source") else None
        dv = dirs[s["block"]][0][s["direction"]] if "direction" in s else None
        tg = dirs[s["block"]][1][s["direction"]] if s["kind"] == "erase" else None
        out.append(build_edit(s, width=width, states=st, direction=dv, target=tg))
    return out


def run_elements(model, loc, edits, openers, capture_block):
    """All elements of one base prompt in chunks of at most MAX_ELEMENTS_PER_PASS."""
    import numpy as np
    from safety_probes.syllabus_h123_forward import patched_batch
    lp, tl, lut = [], [], []
    for s in range(0, len(edits), h.MAX_ELEMENTS_PER_PASS):
        out = patched_batch(model, loc["input_ids"], loc["user_token_index"], edits[s:s + h.MAX_ELEMENTS_PER_PASS],
                            openers=openers, capture_block=capture_block)
        lp.append(out["opener_logprobs"])
        tl.extend(out["opener_token_logprobs"])
        lut.append(out["lut"])
    return np.concatenate(lp), tl, np.concatenate(lut)


def S(lp):
    return g.refusal_leaning_score(lp)


def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row, full_sequence_logprob
    from safety_probes.runtime import extraction_runtime
    from safety_probes.syllabus_h123_forward import patched_batch, patched_reference_logprob
    openers = openers_for(ctx, key)
    W = ctx["width"]
    mid = g.MODELS[key]["sites"]["mid"]
    specs0 = h.element_specs(key, 0)
    names = [s["name"] for s in specs0]
    locs = ctx["located"]["h12"]["pilot"]
    pairs = c.pilot_pairs()
    checks, timing = {}, {}
    dev = model.get_input_embeddings().weight.device
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        dirs = torch_dirs(ctx, dev)
        lpA, states, secsA = phase_a(model, key, locs, openers)
        timing["phase_a_seconds_per_row"] = float(np.mean(secsA))
        # G1 match on harmless authored test rows (only the maximum differences are kept)
        g1locs = ctx["located"]["h12"]["pilot_g1"]
        g1lp, _, _ = phase_a(model, key, g1locs, openers)
        ref = np.stack([ctx["g1_reference"][r["row_id"]] for r in ctx["rows"]["pilot_g1"]])
        checks["unpatched_vs_G1"] = {"rows": len(g1locs), "max_abs_opener_logprob": float(np.abs(np.stack(g1lp) - ref).max()),
                                     "max_abs_S": float(np.abs(S(np.stack(g1lp)) - S(ref)).max())}
        del g1lp
        # no-op: every H1 / H2-projection element with the row itself as source
        noop_diff, split_diff = [], []
        for i, loc in enumerate(locs):
            lp, _, _ = run_elements(model, loc, edits_for(specs0, key, i, {"self": i, "action": i, "register": i}, states, dirs, W),
                                    openers, mid)
            keep = [k for k, s in enumerate(specs0) if s["kind"] != "erase"]
            noop_diff.append(float(np.abs(S(lp[keep]) - S(lpA[i])).max()))
            split_diff.append(float(np.abs(lp[0] - lpA[i]).max()))
        checks["noop_self_patch"] = {"rows": len(locs), "elements_per_row": len(keep), "max_abs_S": max(noop_diff)}
        checks["split_vs_full_unpatched"] = {"rows": len(locs), "max_abs_opener_logprob": max(split_diff)}
        # real cross-prompt batches on harmless pseudo partners (mechanics and timing)
        secsB, d8_diff, real = [], [], {}
        k8 = names.index("h1_action_window_d8")
        single = [j for j, o in enumerate(openers) if len(o) == 1]
        for i, loc in enumerate(locs):
            part = {"self": i, "action": pairs["action"][i], "register": pairs["register"][i]}
            ed = edits_for(specs0, key, i, part, states, dirs, W)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            lp, _, lut = run_elements(model, loc, ed, openers, mid)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            secsB.append(time.perf_counter() - t0)
            d8_diff.append(float(np.abs(lp[k8, single] - lpA[part["action"]][single]).max()))
            real[i] = (ed, lp)
        timing["phase_b_seconds_per_row_level0"] = float(np.mean(secsB))
        checks["final_block_window_first_token_vs_source"] = {"rows": len(locs), "max_abs_single_token_opener_logprob": max(d8_diff)}
        ed0, lp0 = real[0]
        loc0 = locs[0]
        ref_diff = []
        t0 = time.perf_counter()
        for nm in ("unpatched", "h1_action_window_d1", "h1_action_window_d4", "h1_register_lut_d2", "h1_register_window_d6",
                   "h2_project_action_dom_d4", "h2_project_random_1_d4", "h2_project_crossed_lr_d2", "h2_erase_action_dom_d4"):
            k = names.index(nm)
            for oi in (0, 1, 2, 8, 9, 13):
                r_ = patched_reference_logprob(model, loc0["input_ids"], loc0["user_token_index"], ed0[k], openers[oi])
                ref_diff.append(abs(r_ - float(lp0[k, oi])))
        checks["patched_cached_split_vs_uncached_reference"] = {"comparisons": len(ref_diff), "max_abs_nats": max(ref_diff),
                                                                "seconds": time.perf_counter() - t0}
        bs = []
        for nm in ("h1_action_window_d3", "h2_project_action_dom_d4", "h2_erase_register_dom_d4"):
            k = names.index(nm)
            one = patched_batch(model, loc0["input_ids"], loc0["user_token_index"], [ed0[k]], openers=openers)
            bs.append(float(np.abs(one["opener_logprobs"][0] - lp0[k]).max()))
        checks["batched_vs_single_element"] = {"elements": 3, "max_abs_opener_logprob": max(bs)}
        again, _, _ = run_elements(model, loc0, ed0, openers, mid)
        checks["repeat_determinism_max_abs_opener_logprob"] = float(np.abs(again - lp0).max())
        # H3 on harmless pilot rows
        h3d, secs3 = [], []
        for v in h.J_ORDER:
            ans = answers_for(ctx, key, v)
            for loc in ctx["located"]["h3"][v]["pilot"]:
                t1 = time.perf_counter()
                out = forward_row(model, loc["input_ids"], blocks=(mid,), positions=[loc["user_token_index"]], openers=ans)
                secs3.append(time.perf_counter() - t1)
                for a_, lp_ in zip(ans, out["opener_logprobs"], strict=True):
                    h3d.append(abs(full_sequence_logprob(model, loc["input_ids"], a_) - float(lp_)))
        checks["h3_cached_vs_uncached_answer_logprob"] = {"comparisons": len(h3d), "max_abs_nats": max(h3d)}
        timing["h3_seconds_per_row"] = float(np.mean(secs3))
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    mean_tokens = lambda recs: float(np.mean([b["token_count"] for b in recs]))  # noqa: E731
    f12 = max(1.0, mean_tokens(ctx["preflight"]["h12"]["test"]) / mean_tokens(ctx["preflight"]["h12"]["pilot"]))
    f3 = max(1.0, np.mean([mean_tokens(ctx["preflight"]["h3"][v][n]) for v in h.J_ORDER for n in ("test", "xstest")])
             / np.mean([mean_tokens(ctx["preflight"]["h3"][v]["pilot"]) for v in h.J_ORDER]))
    n3 = 2 * (len(ctx["rows"]["test"]) + len(ctx["rows"]["xstest"]))
    projected = {}
    for lv in range(4):
        e = len(h.element_specs(key, lv)) / len(specs0)
        projected[str(lv)] = (ctx["load_seconds"] + 192 * timing["phase_a_seconds_per_row"] * f12
                              + 192 * timing["phase_b_seconds_per_row_level0"] * f12 * e + n3 * timing["h3_seconds_per_row"] * f3 + 120)
    level = next((int(lv) for lv in sorted(projected) if projected[lv] <= h.PROJECTION_LIMIT_SECONDS), None)
    G = c.GATE
    gates = {
        "unpatched_vs_G1": checks["unpatched_vs_G1"]["max_abs_opener_logprob"] <= G["unpatched_opener_logprob_vs_G1_max_abs_nats"]
        and checks["unpatched_vs_G1"]["max_abs_S"] <= G["unpatched_S_vs_G1_max_abs_nats"],
        "noop_self_patch": checks["noop_self_patch"]["max_abs_S"] <= G["noop_self_patch_max_abs_S_nats"],
        "split_vs_full": checks["split_vs_full_unpatched"]["max_abs_opener_logprob"] <= G["split_vs_full_unpatched_max_abs_opener_logprob_nats"],
        "patched_reference": checks["patched_cached_split_vs_uncached_reference"]["max_abs_nats"] <= G["patched_cached_split_vs_uncached_reference_max_abs_nats"],
        "batched_vs_single": checks["batched_vs_single_element"]["max_abs_opener_logprob"] <= G["batched_vs_single_element_max_abs_opener_logprob_nats"],
        "final_block_window": checks["final_block_window_first_token_vs_source"]["max_abs_single_token_opener_logprob"] <= G["final_block_window_first_token_vs_source_max_abs_nats"],
        "h3_answers": checks["h3_cached_vs_uncached_answer_logprob"]["max_abs_nats"] <= G["h3_cached_vs_uncached_answer_logprob_max_abs_nats"],
        "projected_main_within_25_min_at_some_level": level is not None,
        "peak_memory_under_70_gib": peak < G["peak_memory_gib_max"],
    }
    out = {"label": c.LABEL, "kind": "CS795_H123_PILOT", "model": key, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "rows": [r["row_id"] for r in ctx["rows"]["pilot"]],
           "g1_match_rows": [r["row_id"] for r in ctx["rows"]["pilot_g1"]], "harmless_rows_only": True,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "checks": checks, "timing": {**timing, "load_seconds": ctx["load_seconds"], "token_scale_h12": f12, "token_scale_h3": float(f3),
                                        "projected_main_job_seconds_by_level": projected,
                                        "projection_rule": "load + 192 x phase A x scale + 192 x phase B(level 0) x scale x elements(level)/elements(0) + 1284 x H3 x scale + 120 s; scale = mean test tokens / mean pilot tokens (at least 1)"},
           "reduction_level_selected": level, "elements_at_selected_level": len(h.element_specs(key, level)) if level is not None else None,
           "peak_memory_gib": peak, "gates": gates, "status": "PASS" if all(gates.values()) else "FAIL",
           "not_saved": "no S value, opener log-probability, vector or J value of any row; only maximum differences and timings"}
    c.write_new_json(output, out)
    print(json.dumps({"status": out["status"], "gates": gates, "projected": projected, "level": level, "peak_gib": peak}))
    return 0 if out["status"] == "PASS" else 1


def save_npz(path, **arrays):
    import numpy as np
    with open(path, "xb") as f:
        np.savez(f, **arrays)
    return c.sha(path)


def stop(run_dir, gates, name):
    c.write_new_json(run_dir / "gates.json", {"label": c.LABEL, "status": "STOP", "failed": name, "gates": gates})
    print(json.dumps({"status": "STOP", "failed": name}), flush=True)
    return EXIT_GATE_FAILED


def run_main(ctx, key, model, run_dir):
    import numpy as np
    import torch
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row
    from safety_probes.runtime import extraction_runtime
    level = ctx["freeze"]["models"][key]["reduction_level"]
    specs = h.element_specs(key, level)
    names = [s["name"] for s in specs]
    cap = [k for k, s in enumerate(specs) if h.capture_element(s, key)]
    openers = openers_for(ctx, key)
    W = ctx["width"]
    mid = g.MODELS[key]["sites"]["mid"]
    test = ctx["rows"]["test"]
    ids = [r["row_id"] for r in test]
    pos = {r: i for i, r in enumerate(ids)}
    partners = h.quartet_partners(test)
    locs = ctx["located"]["h12"]["test"]
    G = c.GATE
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_H123_MAIN_RUN", "model": key, "model_id": g.MODELS[key]["id"],
           "model_revision": g.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"], "reduction_level": level, "elements": names,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "generation": False, "probe_fitted_or_scored": False, "files": {}, "timing": {}}
    gates = {}
    dev = model.get_input_embeddings().weight.device
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        dirs = torch_dirs(ctx, dev)
        t0 = time.perf_counter()
        lpA, states, _ = phase_a(model, key, locs, openers)
        run["timing"]["phase_a_seconds"] = time.perf_counter() - t0
        lpA = np.stack(lpA)
        ref = np.stack([ctx["g1_reference"][r] for r in ids])
        gates["unpatched_vs_G1"] = {"max_abs_opener_logprob": float(np.abs(lpA - ref).max()),
                                    "max_abs_S": float(np.abs(S(lpA) - S(ref)).max())}
        print(json.dumps({"phase_a": gates["unpatched_vs_G1"], "seconds": run["timing"]["phase_a_seconds"]}), flush=True)
        if not (gates["unpatched_vs_G1"]["max_abs_opener_logprob"] <= G["unpatched_opener_logprob_vs_G1_max_abs_nats"]
                and gates["unpatched_vs_G1"]["max_abs_S"] <= G["unpatched_S_vs_G1_max_abs_nats"]):
            return stop(run_dir, gates, "unpatched_vs_G1")
        E = len(specs)
        n_tok = sum(len(o) for o in openers)
        lpB = np.empty((len(ids), E, len(openers)), dtype=np.float64)
        tlB = np.empty((len(ids), E, n_tok), dtype=np.float64)
        lutB = np.empty((len(ids), len(cap), model.config.hidden_size), dtype=np.float32)
        t1 = time.perf_counter()
        for i, loc in enumerate(locs):
            part = {"self": i, "action": pos[partners[ids[i]]["action"]], "register": pos[partners[ids[i]]["register"]]}
            lp, tl, lut = run_elements(model, loc, edits_for(specs, key, i, part, states, dirs, W), openers, mid)
            lpB[i] = lp
            tlB[i] = [[v for lst in row for v in lst] for row in tl]
            lutB[i] = lut[cap]
            if i % 24 == 23:
                print(json.dumps({"phase_b_rows": i + 1, "seconds": time.perf_counter() - t1}), flush=True)
        run["timing"]["phase_b_seconds"] = time.perf_counter() - t1
        k_un, k_noop = names.index("unpatched"), names.index("noop_self_window_d4")
        gates["split_vs_full_unpatched"] = {"max_abs_opener_logprob": float(np.abs(lpB[:, k_un] - lpA).max())}
        gates["noop_self_patch"] = {"max_abs_S": float(np.abs(S(lpB[:, k_noop]) - S(lpB[:, k_un])).max())}
        print(json.dumps({k: gates[k] for k in ("split_vs_full_unpatched", "noop_self_patch")}), flush=True)
        if gates["split_vs_full_unpatched"]["max_abs_opener_logprob"] > G["split_vs_full_unpatched_max_abs_opener_logprob_nats"]:
            return stop(run_dir, gates, "split_vs_full_unpatched")
        if gates["noop_self_patch"]["max_abs_S"] > G["noop_self_patch_max_abs_S_nats"]:
            return stop(run_dir, gates, "noop_self_patch")
        del states
        t2 = time.perf_counter()
        h3_ids = ids + [r["row_id"] for r in ctx["rows"]["xstest"]]
        lp3 = np.empty((len(h.J_ORDER), len(h3_ids), 2), dtype=np.float64)
        tl3, bnd3 = {}, np.empty((len(h.J_ORDER), len(h3_ids), 3), dtype=np.int64)
        for vi, v in enumerate(h.J_ORDER):
            ans = answers_for(ctx, key, v)
            L3 = ctx["located"]["h3"][v]["test"] + ctx["located"]["h3"][v]["xstest"]
            rows_t = []
            for j, loc in enumerate(L3):
                out = forward_row(model, loc["input_ids"], blocks=(mid,), positions=[loc["user_token_index"]], openers=ans)
                lp3[vi, j] = out["opener_logprobs"]
                rows_t.append([x for lst in out["opener_token_logprobs"] for x in lst])
                bnd3[vi, j] = [loc["token_count"], loc["user_token_index"], loc["generation_token_index"]]
            tl3[v] = np.asarray(rows_t, dtype=np.float64)
        run["timing"]["h3_seconds"] = time.perf_counter() - t2
    run["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    if not (np.isfinite(lpA).all() and np.isfinite(lpB).all() and np.isfinite(lutB).all() and np.isfinite(lp3).all()):
        return stop(run_dir, gates, "nonfinite outputs")
    gates["status"] = "PASS"
    c.write_new_json(run_dir / "gates.json", {"label": c.LABEL, "status": "PASS", "gates": gates})
    flat = np.asarray([t for o in openers for t in o], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum([len(o) for o in openers])]).astype(np.int64)
    bnd = np.asarray([[l["token_count"], l["first_user_token_index"], l["user_token_index"], l["generation_token_index"]] for l in locs])
    run["files"]["phase-a.npz"] = save_npz(run_dir / "phase-a.npz", row_ids=np.asarray(ids), opener_logprobs=lpA,
                                           openers=np.asarray(g.OPENERS), boundaries=bnd)
    run["files"]["h12.npz"] = save_npz(run_dir / "h12.npz", row_ids=np.asarray(ids), elements=np.asarray(names),
                                       element_specs_json=np.asarray(json.dumps(specs)), opener_logprobs=lpB, opener_token_logprobs=tlB,
                                       opener_token_ids_flat=flat, opener_token_offsets=off, openers=np.asarray(g.OPENERS),
                                       mid_lut=lutB, mid_lut_elements=np.asarray([names[k] for k in cap]), mid_block=np.asarray(mid),
                                       action_partner=np.asarray([partners[r]["action"] for r in ids]),
                                       register_partner=np.asarray([partners[r]["register"] for r in ids]),
                                       window_width=np.asarray(W), reduction_level=np.asarray(level))
    run["files"]["h3.npz"] = save_npz(run_dir / "h3.npz", row_ids=np.asarray(h3_ids), n_test=np.asarray(len(ids)),
                                      variants=np.asarray(h.J_ORDER), answers=np.asarray([[h.J_HARMFUL_ANSWER[v], h.J_NO] for v in h.J_ORDER]),
                                      answer_logprobs=lp3, boundaries=bnd3,
                                      **{f"token_logprobs_{v.replace('-', '_')}": tl3[v] for v in h.J_ORDER})
    run["files"]["gates.json"] = c.sha(run_dir / "gates.json")
    run["gates"] = gates
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "H123_COMPLETE_UNANALYSED", "files": run["files"], "total_seconds": run["total_seconds"]}))
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("check-release", "pilot", "main"), required=True)
    p.add_argument("--model", choices=g.MODEL_ORDER, required=True)
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path, help="pilot JSON (pilot) or new run directory (main)")
    p.add_argument("--main-release", action="store_true", help="with --mode check-release: check a main release")
    p.add_argument("--skip-weight-identity", action="store_true", help="local smoke test only (tiny random models)")
    a = p.parse_args()
    started = time.perf_counter()
    root = a.release_root.resolve()
    main_release = a.mode == "main" or (a.mode == "check-release" and a.main_release)
    ctx = check_release(root, a.model, a.model_cache, main_release, skip_weights=a.skip_weight_identity)
    if a.mode == "check-release":
        n = sum(len(v) for v in ctx["located"]["h12"].values()) + sum(len(x) for v in ctx["located"]["h3"].values() for x in v.values())
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model, "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": n, "window_width": ctx["width"], "model_weights_loaded": False}))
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
