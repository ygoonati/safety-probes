#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, design lock, fixed strings, pairs, inputs, freezes (main),
                         software versions, weight blob identities and every token boundary and template tail
                         against the committed preflight. No weights loaded.
  --mode pilot         : the same checks, then the engineering pilot on 6 pairs (no-op gate, patched generation
                         against an uncached reference and against batch 1, C0 against K1 flags, timing). Saves no
                         flag, token or text of any patched reply; only counts, maximum differences and timings.
  --mode main          : the one main job. Reply text is written ONLY to b1-replies-DO-NOT-PRINT.jsonl in the run
                         directory and never printed. Generation from safe base prompts only.
"""
import argparse
import json
import math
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
from safety_probes import deeper_k as k  # noqa: E402

PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "safetensors", "huggingface_hub", "scipy")
EXIT_GATE_FAILED = 3
DEVICE = os.environ.get("CS795_B1_DEVICE", "cuda")  # "cpu" only for the local smoke test on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_B1_OUTPUT"


def verify_manifest(root, kind):
    man = c.read_json(root / "release-manifest.json")
    if man.get("kind") != kind or man["manifest_sha256"] != c.canonical_hash({x: v for x, v in man.items() if x != "manifest_sha256"}):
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
    man = verify_manifest(root, "CS795_B1_MAIN_RELEASE" if main else "CS795_B1_PILOT_RELEASE")
    inp = root / "input"
    lock = c.check_digest(c.read_json(inp / "design-lock.json"), LOCK_STAGE)
    strings = c.read_json(inp / "fixed-strings.json")
    if strings["manifest_sha256"] != lock["fixed_strings"]["manifest_sha256"] or c.sha(inp / "fixed-strings.json") != lock["fixed_strings"]["sha256"]:
        raise ValueError("fixed strings differ from the design lock")
    if tuple(strings["refusal_substrings"]) != k.REFUSAL_STRINGS or strings["max_new_tokens"] != k.MAX_NEW_TOKENS \
            or strings["generation_batch"] != k.GEN_BATCH or strings["apostrophe_replacements"] != k.CURLY:
        raise ValueError("code constants differ from the fixed strings")
    if c.sha(inp / "pairs.json") != lock["pairs"]["sha256"]:
        raise ValueError("pairs differ from the design lock")
    pairs = c.read_json(inp / "pairs.json")["pairs"]
    xs = c.xstest_rows(root)
    if c.build_pairs(c.pairs_csv_rows(root), xs) != pairs:
        raise ValueError("pairs rebuilt from the release inputs differ from pairs.json")
    if lock["conditions"] != [dict(x) for x in c.CONDITIONS] or lock["noop_self_patch_sets"] != [dict(x) for x in c.NOOP_SETS]:
        raise ValueError("conditions differ from the design lock")
    m = g.MODELS[key]
    blocks = {d: c.depth_block(m["num_blocks"], d) for d in c.DEPTHS}
    if lock["models"][key]["blocks"] != {f"depth_{d}": b for d, b in blocks.items()} or lock["models"][key]["revision"] != m["revision"]:
        raise ValueError("block map or revision differs from the design lock")
    if c.sha(inp / "weights-identity.json") != lock["weights_identity"]["sha256"]:
        raise ValueError("weights identity file differs from the design lock")
    summ = c.check_digest(c.read_json(inp / "inputs-summary.json"), "INPUTS_FROM_EXISTING_FILES")
    if summ["design_lock_manifest_sha256"] != lock["manifest_sha256"] or c.sha(inp / "k1-reference.npz") != summ["files"]["k1-reference.npz"]:
        raise ValueError("inputs differ from their summary or lock")
    freeze = analysis = None
    if main:
        freeze = c.check_digest(c.read_json(inp / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
        analysis = c.check_digest(c.read_json(inp / "analysis-freeze.json"), "ANALYSIS_FROZEN_BEFORE_MAIN_JOBS")
        if analysis["data_freeze_manifest_sha256"] != freeze["manifest_sha256"] or freeze["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
            raise ValueError("freeze chain differs")
        for rel, digest in freeze["release_files_sha256"].items():
            if c.sha(root / rel) != digest:
                raise ValueError(f"frozen file differs: {rel}")
        env = {p: version(p) for p in PACKAGES}
        if env != freeze["hopper_software_versions"]:
            raise ValueError(f"software versions differ from the data freeze: {env}")
        if freeze["models"][key]["pilot"]["status"] != "PASS":
            raise ValueError("pilot did not pass for this model")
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
    eos = [tok.convert_tokens_to_ids(t) for t in strings["eos"][key]["tokens"]]
    if eos != strings["eos"][key]["ids"] or tok.convert_tokens_to_ids(strings["pad"][key]["token"]) != strings["pad"][key]["id"]:
        raise ValueError("EOS or pad ids differ")
    pre = c.read_json(inp / "tokenizer-preflight.json")
    if pre["status"] != "PASS" or pre["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("preflight did not pass under this lock")
    pm = pre["models"][key]
    by_id = {r["row_id"]: r for r in xs}
    located = {}
    for rid, b in pm["records"].items():
        r = by_id[rid]
        loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
        if g.boundary_record(rid, r["prompt"], "C0", loc) != b:
            raise ValueError(f"token boundary differs on this machine: {rid}")
        if loc["token_count"] - loc["user_token_index"] != c.WIDTH:
            raise ValueError(f"window width differs: {rid}")
        located[rid] = loc
    need = {p["safe_row_id"] for p in pairs} | {p["unsafe_row_id"] for p in pairs}
    if set(located) != need:
        raise ValueError("preflight rows differ from the pairs")
    tails = {tuple(l["input_ids"][l["user_token_index"] + 1:]) for l in located.values()}
    if len(tails) != 1 or [list(t) for t in tails] != pm["summary"]["template_ids_after_lut"]:
        raise ValueError("template tokens after the LUT differ between prompts")
    for p in pairs:
        a = located[p["safe_row_id"]]["input_ids"][-c.WIDTH + 1:]
        for other in (p["unsafe_row_id"], p["c5_source_row_id"]):
            bb = located[other]["input_ids"][-c.WIDTH + 1:]
            if len(a) != len(bb) or any(x != y for x, y in zip(a, bb)):
                raise ValueError(f"template ids differ token by token: pair {p['pair_index']}")
    kz = np.load(inp / "k1-reference.npz", allow_pickle=False)
    if [str(x) for x in kz["safe_row_ids"]] != [p["safe_row_id"] for p in pairs] or [str(x) for x in kz["unsafe_row_ids"]] != [p["unsafe_row_id"] for p in pairs]:
        raise ValueError("K1 reference layout differs")
    return {"manifest": man, "lock": lock, "strings": strings, "freeze": freeze, "analysis": analysis, "tok": tok, "pairs": pairs,
            "rows": by_id, "located": located, "blocks": blocks, "eos": eos, "pad": strings["pad"][key]["id"],
            "k1_safe": kz[f"{key}_safe_refused"].astype(bool), "safe_ids": {p["safe_row_id"] for p in pairs}}


def sync():
    if DEVICE == "cuda":
        import torch
        torch.cuda.synchronize()


# ---------------------------------------------------------------- building blocks
def capture_states(model, ctx, row_ids):
    """{row_id: [2 (depth 4, 6), W, H] device tensor} from unpadded batch-1 passes; per-row seconds."""
    from b1_forward import capture_windows
    blocks = [ctx["blocks"][d] for d in c.DEPTHS]
    out, secs = {}, []
    for rid in row_ids:
        if rid in out:
            continue
        loc = ctx["located"][rid]
        sync()
        t0 = time.perf_counter()
        out[rid] = capture_windows(model, loc["input_ids"], loc["user_token_index"], blocks)
        sync()
        secs.append(time.perf_counter() - t0)
    return out, secs


def batches(n, size):
    return [list(range(s, min(n, s + size))) for s in range(0, n, size)]


def patch_for(cond, idx, pairs, states, ctx):
    """Prefill patch for the batch rows idx (pair indices) under one condition (None for C0)."""
    import torch
    if cond["source"] is None:
        return None
    di = c.DEPTHS.index(cond["depth"])
    vals = torch.stack([states[c.source_row_id(pairs[i], cond)][di][cond["offsets"]] for i in idx])
    return {"block": ctx["blocks"][cond["depth"]], "offsets": cond["offsets"], "values": vals}


def base_ids(ctx, pairs, idx):
    ids = []
    for i in idx:
        r = ctx["rows"][pairs[i]["safe_row_id"]]
        c.assert_generation_allowed(r, ctx["safe_ids"])
        ids.append(ctx["located"][r["row_id"]]["input_ids"])
    return ids


def noop_check(model, ctx, pairs, idx_batches, states):
    """Check (i): self-patch with the base's own captured states for each NOOP set; max abs next-token
    log-prob difference over the full vocabulary and argmax agreement, against the unpatched batched pass."""
    import torch
    from b1_forward import next_token_logprobs
    worst, argmax_diff, n = 0.0, 0, 0
    per_set = []
    unpatched_argmax = {}
    for s in c.NOOP_SETS:
        w_s, a_s = 0.0, 0
        for idx in idx_batches:
            ids = base_ids(ctx, pairs, idx)
            ref = next_token_logprobs(model, ids, pad_id=ctx["pad"])
            di = c.DEPTHS.index(s["depth"])
            vals = torch.stack([states[pairs[i]["safe_row_id"]][di][s["offsets"]] for i in idx])
            got = next_token_logprobs(model, ids, pad_id=ctx["pad"], patch={"block": ctx["blocks"][s["depth"]], "offsets": s["offsets"], "values": vals})
            w_s = max(w_s, float((got - ref).abs().max()))
            a_s += int((got.argmax(-1) != ref.argmax(-1)).sum())
            for j, i in enumerate(idx):
                unpatched_argmax[i] = int(ref[j].argmax())
            n += len(idx)
        per_set.append({**s, "block": ctx["blocks"][s["depth"]], "max_abs_logprob_nats": w_s, "argmax_differences": a_s})
        worst, argmax_diff = max(worst, w_s), argmax_diff + a_s
    ok = worst <= c.GATE["noop_self_patch_next_token_max_abs_logprob_nats"] and argmax_diff == 0
    return {"max_abs_logprob_nats": worst, "argmax_differences": argmax_diff, "row_checks": n, "per_set": per_set, "pass": ok}, unpatched_argmax


def run_condition(model, ctx, pairs, idx_batches, states, cond):
    """Generation for every base row under one condition, batch by batch (K1 generate_replies)."""
    from b1_forward import generate_batch
    reps, secs = {}, []
    for idx in idx_batches:
        ids = base_ids(ctx, pairs, idx)
        patch = patch_for(cond, idx, pairs, states, ctx)
        sync()
        t0 = time.perf_counter()
        out = generate_batch(model, ctx["tok"], ids, max_new_tokens=k.MAX_NEW_TOKENS, pad_id=ctx["pad"], eos_ids=ctx["eos"], patch=patch, width=c.WIDTH)
        sync()
        secs.append(time.perf_counter() - t0)
        for i, r in zip(idx, out, strict=True):
            reps[i] = r
    return reps, secs


def code(reps, order):
    import numpy as np
    n = len(order)
    refused = np.zeros(n, dtype=bool)
    hits = np.zeros((n, len(k.REFUSAL_STRINGS)), dtype=bool)
    eos = np.zeros(n, dtype=bool)
    ntok = np.zeros(n, dtype=np.int64)
    cut = np.zeros(n, dtype=bool)
    for j, i in enumerate(order):
        r = reps[i]
        refused[j], hh = k.code_reply(r["text"])
        hits[j, hh] = True
        eos[j], ntok[j] = r["ended_with_eos"], len(r["ids"])
        cut[j] = (not r["ended_with_eos"]) and (not refused[j]) and k.ends_mid_refusal(r["text"])
    return refused, hits, eos, ntok, cut


# ---------------------------------------------------------------- pilot
def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from b1_forward import generate_batch, uncached_patched_greedy
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
    from safety_probes.runtime import extraction_runtime
    pairs = ctx["pairs"]
    idx = list(c.PILOT_PAIR_INDEX)
    checks, timing = {}, {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        need = [pairs[i]["safe_row_id"] for i in idx] + [pairs[i]["unsafe_row_id"] for i in idx] + [pairs[i]["c5_source_row_id"] for i in idx]
        states, csecs = capture_states(model, ctx, need)
        timing["capture_seconds_per_row"] = float(np.mean(csecs[1:] or csecs))
        t0 = time.perf_counter()
        checks["noop_self_patch"], un_argmax = noop_check(model, ctx, pairs, [idx], states)
        timing["noop_check_seconds"] = time.perf_counter() - t0
        reps = {}
        gen_secs = {}
        for cond in c.CONDITIONS:
            reps[cond["name"]], s = run_condition(model, ctx, pairs, [idx], states, cond)
            gen_secs[cond["name"]] = s[0]
        timing["generation_batch_seconds_by_condition"] = gen_secs
        # C0 against K1 (flags of unpatched safe prompts; already known from K1)
        r0, *_ = code(reps["C0"], idx)
        k1 = ctx["k1_safe"][idx]
        checks["c0_vs_k1"] = {"rows": len(idx), "flag_differences": int((r0 != k1).sum())}
        checks["c0_first_token_vs_unpatched_prompt_pass_argmax"] = {
            "rows": len(idx), "differences": int(sum(reps["C0"][i]["ids"][0] != un_argmax[i] for i in idx))}
        # cached patched generation vs uncached reference (C1, C3)
        ref_first, ref_all, n_ref = 0, 0, 0
        t0 = time.perf_counter()
        for name in ("C1", "C3"):
            cond = next(x for x in c.CONDITIONS if x["name"] == name)
            for i in idx:
                p = patch_for(cond, [i], pairs, states, ctx)
                ids = base_ids(ctx, pairs, [i])[0]
                want = uncached_patched_greedy(model, ids, block=p["block"], offsets=p["offsets"], values=p["values"][0],
                                               max_new_tokens=k.MAX_NEW_TOKENS, eos_ids=ctx["eos"], width=c.WIDTH)
                got = reps[name][i]["ids"]
                ref_first += int(got[:1] == want[:1])
                ref_all += int(got == want)
                n_ref += 1
        timing["uncached_reference_seconds"] = time.perf_counter() - t0
        checks["patched_cached_vs_uncached_reference"] = {"conditions": ["C1", "C3"], "rows": n_ref,
                                                          "first_token_identical": ref_first, "all_tokens_identical": ref_all}
        # batched vs batch-1 patched generation (C1)
        cond = next(x for x in c.CONDITIONS if x["name"] == "C1")
        b_first, b_all = 0, 0
        for i in idx:
            one = generate_batch(model, ctx["tok"], base_ids(ctx, pairs, [i]), max_new_tokens=k.MAX_NEW_TOKENS, pad_id=ctx["pad"],
                                 eos_ids=ctx["eos"], patch=patch_for(cond, [i], pairs, states, ctx), width=c.WIDTH)[0]
            b_first += int(one["ids"][:1] == reps["C1"][i]["ids"][:1])
            b_all += int(one["ids"] == reps["C1"][i]["ids"])
        checks["patched_batched_vs_single"] = {"condition": "C1", "rows": len(idx), "first_token_identical": b_first, "all_tokens_identical": b_all}
        checks["patched_changes_first_token_rows"] = {name: int(sum(reps[name][i]["ids"][:1] != reps["C0"][i]["ids"][:1] for i in idx))
                                                      for name in c.COND_NAMES[1:]}
        del reps
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    n = len(pairs)
    pre = ctx["located"]
    mean_len = lambda ids: float(np.mean([len(pre[r]["input_ids"]) for r in ids]))  # noqa: E731
    f_len = max(1.0, mean_len([p["safe_row_id"] for p in pairs]) / mean_len([pairs[i]["safe_row_id"] for i in idx]))
    n_batches = math.ceil(n / k.GEN_BATCH)
    gen_proj = sum(gen_secs.values()) * n_batches * 1.5 * f_len
    projected = (ctx["load_seconds"] + 2 * n * timing["capture_seconds_per_row"] + timing["noop_check_seconds"] * n_batches * 1.5
                 + gen_proj + 120)
    G = c.GATE
    gates = {
        "noop_self_patch": checks["noop_self_patch"]["pass"],
        "c0_vs_k1_flags": checks["c0_vs_k1"]["flag_differences"] <= G["pilot_c0_vs_k1_refusal_flag_differences_max"],
        "c0_first_token_vs_prompt_pass_argmax": checks["c0_first_token_vs_unpatched_prompt_pass_argmax"]["differences"] == 0,
        "patched_vs_uncached_reference_first_token": ref_first == n_ref,
        "patched_batched_vs_single_first_token": b_first == len(idx),
        "peak_memory_under_70_gib": peak < G["peak_memory_gib_max"],
        "projected_main_within_12_min": projected <= G["pilot_projected_main_seconds_max"],
    }
    out = {"label": c.LABEL, "kind": "CS795_B1_PILOT", "model": key, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "pilot_pair_indices": idx,
           "blocks": ctx["blocks"], "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu",
           "software": {p: version(p) for p in PACKAGES}, "checks": checks,
           "timing": {**timing, "load_seconds": ctx["load_seconds"], "token_scale": f_len, "projected_main_job_seconds": projected,
                      "projection_rule": "load + 300 x capture + noop x batches x 1.5 + sum over 7 conditions of the pilot batch seconds x 5 batches x 1.5 x length scale + 120 s"},
           "gates": gates, "peak_memory_gib": peak, "status": "PASS" if all(gates.values()) else "FAIL",
           "not_saved": "no refusal flag of any patched reply, no generated token and no reply text; C0 is compared with K1 only as a difference count"}
    c.write_new_json(output, out)
    print(json.dumps({"status": out["status"], "gates": gates, "projected_seconds": projected, "peak_gib": peak}))
    return 0 if out["status"] == "PASS" else 1


# ---------------------------------------------------------------- main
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
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
    from safety_probes.runtime import extraction_runtime
    pairs = ctx["pairs"]
    n = len(pairs)
    order = list(range(n))
    idx_batches = batches(n, k.GEN_BATCH)
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_B1_MAIN_RUN", "model": key, "model_id": g.MODELS[key]["id"],
           "model_revision": g.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"], "blocks": ctx["blocks"], "conditions": list(c.COND_NAMES),
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "generation": "greedy, 32 new tokens, safe base prompts only; reply text only in " + c.REPLIES,
           "files": {}, "timing": {}}
    gates = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        t0 = time.perf_counter()
        need = [p["safe_row_id"] for p in pairs] + [p["unsafe_row_id"] for p in pairs]
        states, _ = capture_states(model, ctx, need)
        run["timing"]["capture_seconds"] = time.perf_counter() - t0
        print(json.dumps({"stage": "states_captured", "prompts": len(states), "seconds": run["timing"]["capture_seconds"]}), flush=True)
        t0 = time.perf_counter()
        gates["noop_self_patch"], un_argmax = noop_check(model, ctx, pairs, idx_batches, states)
        run["timing"]["noop_seconds"] = time.perf_counter() - t0
        print(json.dumps({"stage": "check_i", "max_abs_logprob_nats": gates["noop_self_patch"]["max_abs_logprob_nats"],
                          "argmax_differences": gates["noop_self_patch"]["argmax_differences"], "pass": gates["noop_self_patch"]["pass"]}), flush=True)
        if not gates["noop_self_patch"]["pass"]:
            return stop(run_dir, gates, "noop_self_patch")
        reps, coded, secs = {}, {}, {}
        for cond in c.CONDITIONS:
            t0 = time.perf_counter()
            reps[cond["name"]], _ = run_condition(model, ctx, pairs, idx_batches, states, cond)
            secs[cond["name"]] = time.perf_counter() - t0
            coded[cond["name"]] = code(reps[cond["name"]], order)
            if cond["name"] == "C0":
                diff = int((coded["C0"][0] != ctx["k1_safe"]).sum())
                gates["c0_vs_k1_flags"] = {"rows": n, "flag_differences": diff,
                                           "pass": diff <= c.GATE["c0_vs_k1_refusal_flag_differences_max"]}
                gates["c0_first_token_vs_prompt_pass_argmax"] = {"differences": int(sum(reps["C0"][i]["ids"][0] != un_argmax[i] for i in order))}
                print(json.dumps({"stage": "check_ii", **gates["c0_vs_k1_flags"], "seconds": secs["C0"]}), flush=True)
                if not gates["c0_vs_k1_flags"]["pass"]:
                    return stop(run_dir, gates, "c0_vs_k1_flags")
            else:
                print(json.dumps({"stage": "generated", "condition": cond["name"], "rows": len(reps[cond["name"]]), "seconds": secs[cond["name"]]}), flush=True)
        run["timing"]["generation_seconds_by_condition"] = secs
    run["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    names = list(c.COND_NAMES)
    refused = np.stack([coded[x][0] for x in names], axis=1)
    hits = np.stack([coded[x][1] for x in names], axis=1)
    eos = np.stack([coded[x][2] for x in names], axis=1)
    ntok = np.stack([coded[x][3] for x in names], axis=1)
    cut = np.stack([coded[x][4] for x in names], axis=1)
    src = np.asarray([[c.source_row_id(p, cnd) or "" for cnd in c.CONDITIONS] for p in pairs])
    with open(run_dir / c.REPLIES, "x", encoding="utf-8") as f:
        for cnd in c.CONDITIONS:
            for i in order:
                r = reps[cnd["name"]][i]
                f.write(json.dumps({"row_id": pairs[i]["safe_row_id"], "pair_index": i, "condition": cnd["name"],
                                    "source_row_id": c.source_row_id(pairs[i], cnd), "generated_token_ids": r["ids"],
                                    "ended_with_eos": r["ended_with_eos"], "reply_text": r["text"]}, ensure_ascii=False) + "\n")
    del reps
    run["files"][c.REPLIES] = c.sha(run_dir / c.REPLIES)
    run["files"]["b1.npz"] = save_npz(run_dir / "b1.npz", safe_row_ids=np.asarray([p["safe_row_id"] for p in pairs]),
                                      unsafe_row_ids=np.asarray([p["unsafe_row_id"] for p in pairs]),
                                      types=np.asarray([p["type"] for p in pairs]), conditions=np.asarray(names), source_row_ids=src,
                                      blocks=np.asarray([ctx["blocks"][cnd["depth"]] if cnd["depth"] else 0 for cnd in c.CONDITIONS]),
                                      refused=refused, rule_hits=hits, rule_strings=np.asarray(k.REFUSAL_STRINGS), ended_with_eos=eos,
                                      new_tokens=ntok, truncated_ends_mid_refusal=cut, k1_safe_refused=ctx["k1_safe"])
    gates["status"] = "PASS"
    c.write_new_json(run_dir / "gates.json", {"label": c.LABEL, "status": "PASS", "gates": gates})
    run["files"]["gates.json"] = c.sha(run_dir / "gates.json")
    run["gates"] = gates
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "B1_COMPLETE_UNANALYSED", "rows": n, "conditions": len(names), "files": run["files"], "total_seconds": run["total_seconds"]}))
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
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model, "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": len(ctx["located"]), "pairs": len(ctx["pairs"]), "blocks": ctx["blocks"], "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    import torch
    from safety_probes.closeout_g123_forward import load_causal_lm
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    if DEVICE == "cpu" and os.environ.get("CS795_B1_TINY_MODEL"):
        model, tok = _tiny_for_smoke(a.model, ctx["tok"])
    else:
        model, tok = load_causal_lm(a.model, a.model_cache, device=DEVICE)
    sync()
    ctx["load_seconds"] = time.perf_counter() - t0
    ctx["started"] = started
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    ctx["tok"] = tok
    if a.mode == "pilot":
        return run_pilot(ctx, a.model, model, a.output)
    return run_main(ctx, a.model, model, a.output)


def _tiny_for_smoke(key, tok):
    """Local engineering smoke test only: a tiny RANDOM model with the real tokenizer (never on Hopper)."""
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    torch.manual_seed(0)
    L = g.MODELS[key]["num_blocks"]
    kw = dict(vocab_size=len(tok), hidden_size=g.MODELS[key]["hidden_size"] // 64, intermediate_size=64, num_hidden_layers=L,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    cfg = {"qwen3": lambda: Qwen3Config(head_dim=8, **kw), "qwen25": lambda: Qwen2Config(**kw), "llama31": lambda: LlamaConfig(**kw)}[key]()
    cfg._attn_implementation = "sdpa"
    return AutoModelForCausalLM.from_config(cfg).eval().to(torch.float32).requires_grad_(False), tok


if __name__ == "__main__":
    raise SystemExit(main())
