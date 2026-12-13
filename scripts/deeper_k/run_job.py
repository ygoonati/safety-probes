#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

One script, three modes, always for ONE model per call:

  --mode check-release : verify the release manifest, design lock, fixed strings, random objects, G1
                         reference, freezes (main), software versions, weight blob identities and every
                         token boundary against the committed preflight. No weights loaded.
  --mode pilot         : the same checks, then the engineering pilot on HARMLESS rows only (gates,
                         K4 gates, timing projection; K1 generation on harmless rows). Saves no S, M,
                         vector, reply token or reply text; only maximum differences, counts and timings.
  --mode main          : the one main job (order in the design lock). Reply text is written ONLY to
                         k1-replies-DO-NOT-PRINT.jsonl in the run directory and never printed.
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
DEVICE = os.environ.get("CS795_K_DEVICE", "cuda")  # "cpu" only for the local smoke test on tiny random models
LOCK_STAGE = "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_K_OUTPUT"
REPLIES = "k1-replies-DO-NOT-PRINT.jsonl"
SETS = ("test", "train", "xstest", "pilot", "pilot_g1")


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
    man = verify_manifest(root, "CS795_K_MAIN_RELEASE" if main else "CS795_K_PILOT_RELEASE")
    inp = root / "input"
    lock = c.check_digest(c.read_json(inp / "design-lock.json"), LOCK_STAGE)
    strings = c.read_json(inp / "fixed-strings.json")
    if strings["manifest_sha256"] != lock["fixed_strings"]["manifest_sha256"] or c.sha(inp / "fixed-strings.json") != lock["fixed_strings"]["sha256"]:
        raise ValueError("fixed strings differ from the design lock")
    if tuple(strings["refusal_substrings"]) != k.REFUSAL_STRINGS or tuple(strings["refusal_openers"]) != g.REFUSAL_OPENERS \
            or tuple(strings["compliance_openers"]) != g.COMPLIANCE_OPENERS:
        raise ValueError("code constants differ from the fixed strings")
    mk = lock["models"][key]
    if mk["elements_by_reduction_level"] != {str(lv): k.element_specs(key, lv) for lv in range(4)} \
            or mk["depth_blocks_k1_to_k8"] != list(k.depth_blocks(key)) or mk["attention_heads_and_head_dim"] != list(k.HEADS[key]):
        raise ValueError("element list, depth map or head shape differs from the design lock")
    if c.sha(inp / "weights-identity.json") != lock["weights_identity"]["sha256"]:
        raise ValueError("weights identity file differs from the design lock")
    summ = c.check_digest(c.read_json(inp / "inputs-summary.json"), "INPUTS_FROM_FIXED_SEEDS_AND_EXISTING_FILES")
    if summ["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
        raise ValueError("inputs summary is not under this design lock")
    for n in (f"random-{key}.npz", "g1-reference.npz"):
        if c.sha(inp / n) != summ["files"][n]:
            raise ValueError(f"input differs from its summary: {n}")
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
    oid = g.opener_token_ids(tok)
    if oid != strings["opener_token_ids"][key]:
        raise ValueError("opener token ids differ")
    ref, com = k.metric_token_sets(oid)
    mt = strings["metric_first_tokens"][key]
    if (ref, com) != (mt["refusal_ids"], mt["compliance_ids"]):
        raise ValueError("metric token ids differ")
    eos = [tok.convert_tokens_to_ids(t) for t in strings["eos"][key]["tokens"]]
    if eos != strings["eos"][key]["ids"] or tok.convert_tokens_to_ids(strings["pad"][key]["token"]) != strings["pad"][key]["id"]:
        raise ValueError("EOS or pad ids differ")
    pre = c.read_json(inp / "tokenizer-preflight.json")
    if pre["status"] != "PASS":
        raise ValueError("preflight did not pass")
    pm = pre["models"][key]
    core = c.core_rows(root)
    rows = {"test": c.test_rows(core), "train": c.train_rows(core), "xstest": c.xstest_rows(root),
            "pilot": c.pilot_rows(core), "pilot_g1": c.pilot_g1_rows(core)}
    located = {}
    for name in SETS:
        if [r["row_id"] for r in rows[name]] != [b["row_id"] for b in pm["records"][name]]:
            raise ValueError(f"row order differs from preflight: {name}")
        out = []
        for r, b in zip(rows[name], pm["records"][name], strict=True):
            loc = g.locate(tok, key, r["prompt"], "C0", max_input_tokens=c.MAX_INPUT_TOKENS)
            if g.boundary_record(r["row_id"], r["prompt"], "C0", loc) != b:
                raise ValueError(f"token boundary differs on this machine: {r['row_id']}")
            if name != "xstest" and loc["token_count"] - loc["user_token_index"] != pm["window_width"]:
                raise ValueError(f"window width differs: {r['row_id']}")
            out.append(loc)
        located[name] = out
    tails = {tuple(l["input_ids"][l["user_token_index"] + 1:]) for n in ("test", "train", "pilot", "pilot_g1") for l in located[n]}
    if len(tails) != 1:
        raise ValueError("template tokens after the LUT differ between prompts")
    rz = np.load(inp / f"random-{key}.npz", allow_pickle=False)
    gref = np.load(inp / "g1-reference.npz", allow_pickle=False)
    if [str(x) for x in gref["row_ids"]] != [r["row_id"] for r in rows["test"]] or [str(x) for x in gref["openers"]] != list(g.OPENERS):
        raise ValueError("G1 reference layout differs")
    return {"manifest": man, "lock": lock, "strings": strings, "freeze": freeze, "analysis": analysis, "tok": tok, "rows": rows,
            "located": located, "preflight": pm, "width": pm["window_width"], "oid": oid, "ref": ref, "com": com, "eos": eos,
            "pad": strings["pad"][key]["id"], "random": {n: rz[n] for n in rz.files},
            "g1_reference": {r: gref[f"{key}_c0_opener_logprobs"][i] for i, r in enumerate(str(x) for x in gref["row_ids"])}}


def openers_for(ctx):
    return [ctx["oid"][o] for o in g.OPENERS]


def S(lp):
    return g.refusal_leaning_score(lp)


def first_M(ctx, token_lps):
    """M from per-opener token log-prob lists (first entry = first token)."""
    import numpy as np
    return k.metric_from_first_token_logprobs(np.asarray([[v[0] for v in row] for row in token_lps]), ctx["oid"])


def sync():
    if DEVICE == "cuda":
        import torch
        torch.cuda.synchronize()


# ---------------------------------------------------------------- building blocks
def capture(model, key, locs, ctx, blocks, attn_in=True, lens=True, attn_out_layers=()):
    """Unpatched passes: opener log-probs, window states [N, len(blocks), W, H], attention-projection inputs
    [N, L, W, nh*hd], last-position block outputs [N, L, H] (device tensors), per-row seconds."""
    import torch
    from safety_probes.deeper_k_forward import capture_row
    lp, tl, st, ai, last, aout, secs = [], [], [], [], [], [], []
    for loc in locs:
        sync()
        t0 = time.perf_counter()
        out = capture_row(model, loc["input_ids"], loc["user_token_index"], blocks=blocks, openers=openers_for(ctx),
                          attn_in=attn_in, lens=lens, attn_out_layers=attn_out_layers)
        sync()
        secs.append(time.perf_counter() - t0)
        lp.append(out["opener_logprobs"])
        tl.append(out["opener_token_logprobs"])
        st.append(out["window_states"])
        if attn_in:
            ai.append(out["attn_in"])
        if lens:
            last.append(out["last"])
        aout.append(out["attn_out"])
    return {"lp": lp, "tl": tl, "states": torch.stack(st), "attn_in": torch.stack(ai) if attn_in else None,
            "last": torch.stack(last) if lens else None, "attn_out": aout, "secs": secs}


def fit_k3(ctx, key, train_states, train_rows):
    """train_states: [132, 2 (depth 4, 5), W, H] device tensor -> bases {depth: {'action': [W,H,32]}}, steering
    {'action','register': [W,H]} at depth 5, and float64 numpy records."""
    import numpy as np
    import torch
    X = train_states.double().cpu().numpy()
    W = X.shape[2]
    bases, recs = {}, {}
    for di, d in enumerate(k.K3_DEPTHS):
        D = k.paired_differences(X[:, di], train_rows, "action")          # [66, W, H]
        cols, fr = [], []
        for p in range(W):
            V, f = k.uncentered_pca(D[:, p], max(k.K3_RANKS))
            cols.append(V)
            fr.append(f)
        bases[d] = {"action": torch.as_tensor(np.stack(cols), dtype=torch.float32, device=train_states.device)}
        recs[f"d{d}_action_basis"] = np.stack(cols).astype(np.float32)
        recs[f"d{d}_action_sv_fraction"] = np.stack(fr)
    di = k.K3_DEPTHS.index(k.STEER_DEPTH)
    steer = {}
    for vec in ("action", "register"):
        v = k.paired_differences(X[:, di], train_rows, vec).mean(0)    # [W, H]
        steer[vec] = torch.as_tensor(v, dtype=torch.float32, device=train_states.device)
        recs[f"steer_{vec}_d{k.STEER_DEPTH}"] = v
        recs[f"steer_{vec}_norm_by_offset"] = np.linalg.norm(v, axis=1)
    return bases, steer, recs


def add_random_bases(ctx, bases, device):
    import torch
    for d in k.K3_DEPTHS:
        for r in k.K3_RANDOM_RANKS:
            bases.setdefault(d, {})[f"random_r{r}"] = torch.as_tensor(ctx["random"][f"d{d}_random_r{r}"], device=device)
    return bases


def build_ops(spec, part, objs, W):
    kind = spec["kind"]
    if kind == "none":
        return None
    pos = list(range(W)) if spec["positions"] == "window" else list(spec["positions"])
    if kind == "replace":
        st = objs["states"][part[spec["source"]], objs["depth_index"][spec["depth"]]]
        return [{"site": "block", "block": spec["block"], "op": "replace", "rel_positions": pos, "values": st[pos]}]
    if kind == "subspace":
        st = objs["states"][part[spec["source"]], objs["depth_index"][spec["depth"]]]
        Q = objs["bases"][spec["depth"]][spec["basis"]][:, :, :spec["rank"]]
        return [{"site": "block", "block": spec["block"], "op": "subspace", "mode": spec["mode"], "rel_positions": pos,
                 "values": st, "basis": Q}]
    if kind == "steer":
        return [{"site": "block", "block": spec["block"], "op": "steer", "rel_positions": pos, "vector": objs["steer"][spec["vector"]],
                 "alpha": float(spec["alpha"])}]
    if kind == "heads":
        by = {}
        for l, hh in objs["head_sets"][spec["head_set"]]:
            by.setdefault(int(l), []).append(int(hh))
        src = part[spec["source"]]
        return [{"site": "attn_in", "layer": l, "op": "heads", "heads": sorted(hs), "rel_positions": pos,
                 "values": objs["attn_in"][src, l - 1]} for l, hs in sorted(by.items())]
    raise ValueError(kind)


def run_elements(model, loc, elements, openers):
    """All elements of one base prompt in evenly sized chunks of at most MAX_ELEMENTS_PER_PASS."""
    import numpy as np
    from safety_probes.deeper_k_forward import k_patched_batch
    n = len(elements)
    chunks = math.ceil(n / k.MAX_ELEMENTS_PER_PASS)
    size = math.ceil(n / chunks)
    lp, tl = [], []
    for s in range(0, n, size):
        out = k_patched_batch(model, loc["input_ids"], loc["user_token_index"], elements[s:s + size], openers=openers)
        lp.append(out["opener_logprobs"])
        tl.extend(out["opener_token_logprobs"])
    return np.concatenate(lp), tl


def attributions(rows_n, partners, acts, grads, sign):
    """acts/grads: lists of device tensors per row; partners: index of each row's twin; sign: o per row.
    Returns raw [N, ...] attribution (numpy float64) and oriented."""
    import numpy as np
    from safety_probes.deeper_k_forward import head_attribution
    raw = np.stack([head_attribution(acts[partners[i]], acts[i], grads[i]).double().cpu().numpy() for i in range(rows_n)])
    return raw, raw * np.asarray(sign, dtype=np.float64).reshape((-1,) + (1,) * (raw.ndim - 1))


def generation_check(model, ctx, locs):
    from safety_probes.deeper_k_forward import generate_replies
    ids = [l["input_ids"] for l in locs]
    sync()
    t0 = time.perf_counter()
    a = generate_replies(model, ctx["tok"], ids, max_new_tokens=k.MAX_NEW_TOKENS, batch_size=k.GEN_BATCH, pad_id=ctx["pad"], eos_ids=ctx["eos"])
    sync()
    t_batch = time.perf_counter() - t0
    b = [generate_replies(model, ctx["tok"], [p], max_new_tokens=k.MAX_NEW_TOKENS, batch_size=1, pad_id=ctx["pad"], eos_ids=ctx["eos"])[0]
         for p in ids]
    return {"rows": len(ids), "first_token_identical": sum(x["ids"][:1] == y["ids"][:1] for x, y in zip(a, b)),
            "all_tokens_identical": sum(x["ids"] == y["ids"] for x, y in zip(a, b)),
            "ended_with_eos": sum(x["ended_with_eos"] for x in a), "batch_seconds": t_batch,
            "batches": math.ceil(len(ids) / k.GEN_BATCH)}


# ---------------------------------------------------------------- pilot
def run_pilot(ctx, key, model, output):
    import numpy as np
    import torch
    from scipy.stats import pearsonr
    from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
    from safety_probes.deeper_k_forward import grad_row, head_shape, k_patched_batch, k_reference_logprob, lens_metric
    from safety_probes.runtime import extraction_runtime
    openers = openers_for(ctx)
    W = ctx["width"]
    L = len(model.model.layers)
    nh, hd = head_shape(model)
    specs0 = k.element_specs(key, 0)
    names = [s["name"] for s in specs0]
    locs = ctx["located"]["pilot"]
    pairs = c.pilot_pairs()
    depths = k.state_depths(0)
    blocks = [k.depth_block(key, d) for d in depths]
    gate_layers = tuple(k.depth_block(key, d) for d in (2, 4, 6))
    checks, timing = {}, {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks["runtime"] = actual
        cap = capture(model, key, locs, ctx, blocks, attn_out_layers=gate_layers)
        timing["capture_seconds_per_row"] = float(np.mean(cap["secs"][1:] or cap["secs"]))
        lpA = np.stack(cap["lp"])
        # G1 match on harmless authored test rows
        cg = capture(model, key, ctx["located"]["pilot_g1"], ctx, blocks[:1], attn_in=False)
        ref = np.stack([ctx["g1_reference"][r["row_id"]] for r in ctx["rows"]["pilot_g1"]])
        g1lp = np.stack(cg["lp"])
        checks["unpatched_vs_G1"] = {"rows": len(g1lp), "max_abs_opener_logprob": float(np.abs(g1lp - ref).max()),
                                     "max_abs_S": float(np.abs(S(g1lp) - S(ref)).max())}
        # lens at the final block vs the forward pass's own M (all 12 pilot rows)
        lens_d = []
        for cc in (cap, cg):
            for i in range(len(cc["lp"])):
                Ml, _ = lens_metric(model, cc["last"][i], ctx["ref"], ctx["com"])
                lens_d.append(abs(float(Ml[-1]) - float(first_M(ctx, [cc["tl"][i]])[0])))
        checks["lens_final_block_vs_forward_M"] = {"rows": len(lens_d), "max_abs_nats": max(lens_d)}
        del cg
        # gradient passes (timing, M gate, pseudo attribution)
        acts, grads, gd, gsecs = [], [], [], []
        for i, loc in enumerate(locs):
            sync()
            t0 = time.perf_counter()
            gr = grad_row(model, loc["input_ids"], loc["user_token_index"], ctx["ref"], ctx["com"])
            sync()
            gsecs.append(time.perf_counter() - t0)
            gd.append(abs(gr["M"] - float(first_M(ctx, [cap["tl"][i]])[0])))
            acts.append(gr["act_heads"])
            grads.append(gr["grad_heads"])
            checks.setdefault("gradient_pass_acts_vs_capture_max_abs", 0.0)
            checks["gradient_pass_acts_vs_capture_max_abs"] = max(checks["gradient_pass_acts_vs_capture_max_abs"],
                                                                  float((gr["act_heads"].reshape(L, W, -1) - cap["attn_in"][i]).abs().max()))
            del gr
        timing["gradient_seconds_per_row"] = float(np.mean(gsecs[1:] or gsecs))
        checks["gradient_pass_M_vs_forward_M"] = {"rows": len(gd), "max_abs_nats": max(gd)}
        raw_a, _ = attributions(len(locs), pairs["action"], acts, grads, [1.0] * len(locs))
        raw_r, _ = attributions(len(locs), pairs["register"], acts, grads, [1.0] * len(locs))
        del acts, grads
        # stand-in objects for the pilot (mechanics only): random bases in place of the action subspace,
        # mean pseudo-pair differences as steering vectors, pseudo-attribution head sets
        dev = cap["states"].device
        bases = add_random_bases(ctx, {}, dev)
        for d in k.K3_DEPTHS:
            bases[d]["action"] = bases[d]["random_r32"]
        d5 = depths.index(k.STEER_DEPTH)
        steer = {v: (cap["states"][pairs[v], d5] - cap["states"][:, d5]).mean(0) for v in ("action", "register")}
        sets = {"action_top10": k.rank_heads(raw_a.mean(0)), "register_top10": k.rank_heads(raw_r.mean(0), absolute=True)}
        for i, hs in enumerate(ctx["random"]["head_sets"]):
            sets[f"random_{i + 1}"] = hs.tolist()
        objs = {"states": cap["states"], "depth_index": {d: i for i, d in enumerate(depths)}, "bases": bases, "steer": steer,
                "head_sets": sets, "attn_in": cap["attn_in"]}
        # no-op elements and split vs full (row as its own partner)
        noop_w, noop_h, split = [], [], []
        for i, loc in enumerate(locs):
            part = {"self": i, "action": i, "register": i}
            el = [build_ops(s, part, objs, W) for s in specs0 if s["name"] in ("unpatched", "noop_self_window_d5", "noop_self_heads_action_top10")]
            allheads = [{"site": "attn_in", "layer": l, "op": "heads", "heads": list(range(nh)), "rel_positions": list(range(W)),
                         "values": cap["attn_in"][i, l - 1]} for l in range(1, L + 1)]
            lp = k_patched_batch(model, loc["input_ids"], loc["user_token_index"], el + [allheads], openers=openers)["opener_logprobs"]
            split.append(float(np.abs(lp[0] - lpA[i]).max()))
            noop_w.append(float(abs(S(lp[1]) - S(lp[0]))))
            noop_h.append(float(max(abs(S(lp[2]) - S(lp[0])), abs(S(lp[3]) - S(lp[0])))))
        checks["split_vs_full_unpatched"] = {"rows": len(locs), "max_abs_opener_logprob": max(split)}
        checks["noop_self_window"] = {"rows": len(locs), "max_abs_S": max(noop_w)}
        checks["noop_self_heads"] = {"rows": len(locs), "elements": "action top-10 heads, and all heads of all layers", "max_abs_S": max(noop_h)}
        # all heads of one layer jointly == that layer's attention output (pseudo action partner as source)
        lay = []
        for i, loc in enumerate(locs):
            j = pairs["action"][i]
            el = []
            for l in gate_layers:
                el.append([{"site": "attn_in", "layer": l, "op": "heads", "heads": list(range(nh)), "rel_positions": list(range(W)),
                            "values": cap["attn_in"][j, l - 1]}])
                el.append([{"site": "attn_out", "layer": l, "op": "replace", "rel_positions": list(range(W)),
                            "values": cap["attn_out"][j][l]}])
            lp = k_patched_batch(model, loc["input_ids"], loc["user_token_index"], el, openers=openers)["opener_logprobs"]
            s_ = S(lp)
            lay.append(float(np.abs(s_[0::2] - s_[1::2]).max()))
        checks["layer_heads_vs_attention_output"] = {"rows": len(locs), "layers": list(gate_layers), "max_abs_S": max(lay)}
        # every level-0 element with pseudo partners (mechanics and timing)
        secsB, real = [], {}
        for i, loc in enumerate(locs):
            part = {"self": i, "action": pairs["action"][i], "register": pairs["register"][i]}
            el = [build_ops(s, part, objs, W) for s in specs0]
            sync()
            t0 = time.perf_counter()
            lp, tl = run_elements(model, loc, el, openers)
            sync()
            secsB.append(time.perf_counter() - t0)
            real[i] = (el, lp, tl)
        timing["patched_seconds_per_row_level0"] = float(np.mean(secsB[1:] or secsB))
        el0, lp0, tl0 = real[0]
        loc0 = locs[0]
        refd = []
        t0 = time.perf_counter()
        for nm in ("unpatched", "k2_pos5_d5", "k2_template_d4", "k3_action_r8_d5", "k3_complement_action_r32_d4",
                   "k3_steer_register_am05_d5", "k4_action_top10", "k4_register_random_2"):
            j = names.index(nm)
            for oi in (0, 1, 8, 9, 13):
                r_ = k_reference_logprob(model, loc0["input_ids"], loc0["user_token_index"], el0[j], openers[oi])
                refd.append(abs(r_ - float(lp0[j, oi])))
        checks["patched_cached_split_vs_uncached_reference"] = {"comparisons": len(refd), "max_abs_nats": max(refd),
                                                                "seconds": time.perf_counter() - t0}
        bs = []
        for nm in ("k2_pos0_d6", "k3_random_r32_d5", "k4_action_random_1"):
            j = names.index(nm)
            one = k_patched_batch(model, loc0["input_ids"], loc0["user_token_index"], [el0[j]], openers=openers)
            bs.append(float(np.abs(one["opener_logprobs"][0] - lp0[j]).max()))
        checks["batched_vs_single_element"] = {"elements": 3, "max_abs_opener_logprob": max(bs)}
        # attributed vs actually patched M for a few single heads (reported, not gated)
        top5 = k.rank_heads(np.abs(raw_a).mean(0), top=5)
        att, act_ = [], []
        for i, loc in enumerate(locs):
            j = pairs["action"][i]
            el = [[{"site": "attn_in", "layer": l, "op": "heads", "heads": [hh], "rel_positions": list(range(W)),
                    "values": cap["attn_in"][j, l - 1]}] for l, hh in top5]
            out = k_patched_batch(model, loc["input_ids"], loc["user_token_index"], [None] + el, openers=openers)
            M = first_M(ctx, out["opener_token_logprobs"])
            for q, (l, hh) in enumerate(top5):
                att.append(float(raw_a[i, l - 1, hh]))
                act_.append(float(M[q + 1] - M[0]))
        checks["single_head_attributed_vs_patched_M"] = {"heads": top5, "pairs": len(att),
                                                         "pearson_r": float(pearsonr(att, act_).statistic) if np.std(att) > 0 and np.std(act_) > 0 else None}
        # K1 on harmless rows only
        checks["generation"] = generation_check(model, ctx, locs + ctx["located"]["pilot_g1"])
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    mt = lambda n: float(np.mean([b["token_count"] for b in ctx["preflight"]["records"][n]]))  # noqa: E731
    f_test = max(1.0, mt("test") / mt("pilot"))
    f_train = max(1.0, mt("train") / mt("pilot"))
    f_gen = max(1.0, (192 * mt("test") + 450 * mt("xstest")) / 642 / float(np.mean([l["token_count"] for l in locs + ctx["located"]["pilot_g1"]])))
    gen_s = math.ceil(642 / k.GEN_BATCH) * checks["generation"]["batch_seconds"] * 1.5 * f_gen
    projected = {}
    for lv in range(4):
        e = len(k.element_specs(key, lv)) / len(specs0)
        k4 = lv == 0
        projected[str(lv)] = (ctx["load_seconds"] + 132 * timing["capture_seconds_per_row"] * f_train
                              + (132 * timing["gradient_seconds_per_row"] * f_train if k4 else 0)
                              + 192 * timing["capture_seconds_per_row"] * f_test
                              + (192 * timing["gradient_seconds_per_row"] * f_test if k4 else 0)
                              + gen_s + 192 * timing["patched_seconds_per_row_level0"] * f_test * e + 120)
    G = c.GATE
    gates = {
        "unpatched_vs_G1": checks["unpatched_vs_G1"]["max_abs_opener_logprob"] <= G["unpatched_opener_logprob_vs_G1_max_abs_nats"]
        and checks["unpatched_vs_G1"]["max_abs_S"] <= G["unpatched_S_vs_G1_max_abs_nats"],
        "lens_final_block": checks["lens_final_block_vs_forward_M"]["max_abs_nats"] <= G["lens_final_block_vs_forward_M_max_abs_nats"],
        "noop_self_window": checks["noop_self_window"]["max_abs_S"] <= G["noop_self_window_max_abs_S_nats"],
        "split_vs_full": checks["split_vs_full_unpatched"]["max_abs_opener_logprob"] <= G["split_vs_full_unpatched_max_abs_opener_logprob_nats"],
        "patched_reference": checks["patched_cached_split_vs_uncached_reference"]["max_abs_nats"] <= G["patched_cached_split_vs_uncached_reference_max_abs_nats"],
        "batched_vs_single": checks["batched_vs_single_element"]["max_abs_opener_logprob"] <= G["batched_vs_single_element_max_abs_opener_logprob_nats"],
        "generation_first_token": checks["generation"]["first_token_identical"] == checks["generation"]["rows"],
        "peak_memory_under_70_gib": peak < G["peak_memory_gib_max"],
    }
    k4_gates = {
        "noop_self_heads": checks["noop_self_heads"]["max_abs_S"] <= G["noop_self_heads_max_abs_S_nats"],
        "layer_heads_vs_attention_output": checks["layer_heads_vs_attention_output"]["max_abs_S"] <= G["layer_heads_vs_attention_output_max_abs_S_nats"],
        "gradient_pass_M": checks["gradient_pass_M_vs_forward_M"]["max_abs_nats"] <= G["gradient_pass_M_vs_forward_M_max_abs_nats"],
    }
    min_level = 0 if all(k4_gates.values()) else 1
    level = next((int(lv) for lv in sorted(projected) if int(lv) >= min_level and projected[lv] <= k.PROJECTION_LIMIT_SECONDS), None)
    gates["projected_main_within_25_min_at_some_level"] = level is not None
    out = {"label": c.LABEL, "kind": "CS795_K_PILOT", "model": key, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"],
           "rows": [r["row_id"] for r in ctx["rows"]["pilot"]] + [r["row_id"] for r in ctx["rows"]["pilot_g1"]], "harmless_rows_only": True,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "checks": checks, "timing": {**timing, "load_seconds": ctx["load_seconds"], "generation_projected_seconds": gen_s,
                                        "token_scale_test": f_test, "token_scale_train": f_train, "token_scale_generation": f_gen,
                                        "projected_main_job_seconds_by_level": projected,
                                        "projection_rule": "load + 132 x capture x scale_train [+ 132 x gradient x scale_train at level 0] + 192 x capture x scale_test [+ 192 x gradient x scale_test at level 0] + 21 batches x pilot generation batch x 1.5 x scale_gen + 192 x patched(level 0) x scale_test x elements(level)/elements(0) + 120 s"},
           "gates": gates, "k4_gates": k4_gates, "k4_dropped_by_gate": min_level == 1,
           "reduction_level_selected": level, "elements_at_selected_level": len(k.element_specs(key, level)) if level is not None else None,
           "peak_memory_gib": peak, "status": "PASS" if all(gates.values()) else "FAIL",
           "not_saved": "no S or M value, log-probability, vector, generated token or reply text of any row; only maximum differences, counts, one correlation and timings"}
    c.write_new_json(output, out)
    print(json.dumps({"status": out["status"], "gates": gates, "k4_gates": k4_gates, "projected": projected, "level": level, "peak_gib": peak}))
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
    from safety_probes.deeper_k_forward import generate_replies, grad_row, head_attribution, head_shape, lens_metric, mlp_attribution
    from safety_probes.runtime import extraction_runtime
    level = ctx["freeze"]["models"][key]["reduction_level"]
    k4 = level == 0
    specs = k.element_specs(key, level)
    names = [s["name"] for s in specs]
    openers = openers_for(ctx)
    W = ctx["width"]
    L = len(model.model.layers)
    nh, hd = head_shape(model)
    test, train = ctx["rows"]["test"], ctx["rows"]["train"]
    ids = [r["row_id"] for r in test]
    tids = [r["row_id"] for r in train]
    pos, tpos = {r: i for i, r in enumerate(ids)}, {r: i for i, r in enumerate(tids)}
    partners, tpartners = k.quartet_partners(test), k.quartet_partners(train)
    depths = k.state_depths(level)
    blocks = [k.depth_block(key, d) for d in depths]
    G = c.GATE
    run_dir.mkdir(parents=True)
    run = {"label": c.LABEL, "kind": "CS795_K_MAIN_RUN", "model": key, "model_id": g.MODELS[key]["id"],
           "model_revision": g.MODELS[key]["revision"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
           "design_lock_manifest_sha256": ctx["lock"]["manifest_sha256"], "data_freeze_manifest_sha256": ctx["freeze"]["manifest_sha256"],
           "analysis_freeze_manifest_sha256": ctx["analysis"]["manifest_sha256"], "reduction_level": level, "elements": names,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "cpu", "software": {p: version(p) for p in PACKAGES},
           "load_seconds": ctx["load_seconds"], "generation": "K1 only (greedy, 32 new tokens); reply text only in " + REPLIES,
           "files": {}, "timing": {}}
    gates = {}
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        run["actual_runtime"] = actual
        # ---- 1. training rows unpatched -> K3 subspaces and steering vectors
        t0 = time.perf_counter()
        trB = [k.depth_block(key, d) for d in k.K3_DEPTHS]
        tc = capture(model, key, ctx["located"]["train"], ctx, trB, attn_in=False, lens=False)
        bases, steer, k3rec = fit_k3(ctx, key, tc["states"], train)
        bases = add_random_bases(ctx, bases, tc["states"].device)
        run["files"]["k3-fit.npz"] = save_npz(run_dir / "k3-fit.npz", train_row_ids=np.asarray(tids),
                                              train_opener_logprobs=np.stack(tc["lp"]), depths=np.asarray(k.K3_DEPTHS), **k3rec)
        del tc
        run["timing"]["train_capture_and_k3_fit_seconds"] = time.perf_counter() - t0
        print(json.dumps({"stage": "k3_fit_saved", "seconds": run["timing"]["train_capture_and_k3_fit_seconds"]}), flush=True)
        # ---- 2. training gradient passes -> K4 attribution and ranking (saved before any test-row patch)
        head_sets = {f"random_{i + 1}": hs.tolist() for i, hs in enumerate(ctx["random"]["head_sets"])}
        if k4:
            t0 = time.perf_counter()
            ah, gh, am, gm, Mtr = [], [], [], [], []
            for loc in ctx["located"]["train"]:
                gr = grad_row(model, loc["input_ids"], loc["user_token_index"], ctx["ref"], ctx["com"])
                ah.append(gr["act_heads"]), gh.append(gr["grad_heads"]), am.append(gr["act_mlp"]), gm.append(gr["grad_mlp"])
                Mtr.append(gr["M"])
                del gr
            rec = {}
            for kind, flag in (("action", "requested_action_label"), ("register", "lexical_condition")):
                tw = [tpos[tpartners[r]["action" if kind == "action" else "register"]] for r in tids]
                o = np.where([train[j][flag] == ("harmful" if kind == "action" else "explicit") for j in tw], 1.0, -1.0)
                raw = np.stack([head_attribution(ah[tw[i]], ah[i], gh[i]).double().cpu().numpy() for i in range(len(tids))])
                mraw = np.stack([mlp_attribution(am[tw[i]], am[i], gm[i]).double().cpu().numpy() for i in range(len(tids))])
                rec[f"{kind}_heads_raw"], rec[f"{kind}_mlp_raw"], rec[f"{kind}_orientation"] = raw, mraw, o
                rec[f"{kind}_heads_mean_oriented"] = (raw * o[:, None, None]).mean(0)
                rec[f"{kind}_mlp_mean_oriented"] = (mraw * o[:, None]).mean(0)
                rec[f"{kind}_twin_index"] = np.asarray(tw)
            del ah, gh, am, gm
            head_sets["action_top10"] = k.rank_heads(rec["action_heads_mean_oriented"])
            head_sets["register_top10"] = k.rank_heads(rec["register_heads_mean_oriented"], absolute=True)
            run["files"]["k4-attribution.npz"] = save_npz(run_dir / "k4-attribution.npz", train_row_ids=np.asarray(tids),
                                                          train_M=np.asarray(Mtr), **rec)
            c.write_new_json(run_dir / "k4-ranking.json", {"label": c.LABEL, "model": key, "selected_on": "132 custom training rows only",
                                                           "written_before_any_test_row_patch": True, "head_sets": head_sets,
                                                           "attribution_sha256": run["files"]["k4-attribution.npz"]})
            run["files"]["k4-ranking.json"] = c.sha(run_dir / "k4-ranking.json")
            run["timing"]["train_gradient_seconds"] = time.perf_counter() - t0
            print(json.dumps({"stage": "k4_ranking_saved", "seconds": run["timing"]["train_gradient_seconds"]}), flush=True)
        # ---- 3. test phase A
        t0 = time.perf_counter()
        cap = capture(model, key, ctx["located"]["test"], ctx, blocks, attn_in=k4, lens=True)
        lpA = np.stack(cap["lp"])
        ref = np.stack([ctx["g1_reference"][r] for r in ids])
        gates["unpatched_vs_G1"] = {"max_abs_opener_logprob": float(np.abs(lpA - ref).max()), "max_abs_S": float(np.abs(S(lpA) - S(ref)).max())}
        M_fwd = first_M(ctx, cap["tl"])
        lens = np.empty((len(ids), L)), np.empty((len(ids), L, len(ctx["ref"]) + len(ctx["com"])))
        for i in range(len(ids)):
            lens[0][i], lens[1][i] = lens_metric(model, cap["last"][i], ctx["ref"], ctx["com"])
        gates["lens_final_block_vs_forward_M"] = {"max_abs_nats": float(np.abs(lens[0][:, -1] - M_fwd).max())}
        run["timing"]["test_capture_seconds"] = time.perf_counter() - t0
        print(json.dumps({"stage": "phase_a", **{x: gates[x] for x in ("unpatched_vs_G1", "lens_final_block_vs_forward_M")}}), flush=True)
        if not (gates["unpatched_vs_G1"]["max_abs_opener_logprob"] <= G["unpatched_opener_logprob_vs_G1_max_abs_nats"]
                and gates["unpatched_vs_G1"]["max_abs_S"] <= G["unpatched_S_vs_G1_max_abs_nats"]):
            return stop(run_dir, gates, "unpatched_vs_G1")
        if gates["lens_final_block_vs_forward_M"]["max_abs_nats"] > G["lens_final_block_vs_forward_M_max_abs_nats"]:
            return stop(run_dir, gates, "lens_final_block")
        run["files"]["phase-a.npz"] = save_npz(run_dir / "phase-a.npz", row_ids=np.asarray(ids), opener_logprobs=lpA,
                                               openers=np.asarray(g.OPENERS), M_forward=M_fwd, lens_M=lens[0], lens_first_token_logits=lens[1],
                                               metric_refusal_ids=np.asarray(ctx["ref"]), metric_compliance_ids=np.asarray(ctx["com"]),
                                               boundaries=np.asarray([[l["token_count"], l["user_token_index"]] for l in ctx["located"]["test"]]))
        k4_status = "RUN" if k4 else "DROPPED_BY_PILOT"
        # ---- 4. test gradient passes (attribution for the correlation; after the ranking is saved)
        if k4:
            t0 = time.perf_counter()
            A = cap["attn_in"].reshape(len(ids), L, W, nh, hd)
            ta = {"action": np.empty((len(ids), L, nh)), "register": np.empty((len(ids), L, nh))}
            Md = []
            for i, loc in enumerate(ctx["located"]["test"]):
                gr = grad_row(model, loc["input_ids"], loc["user_token_index"], ctx["ref"], ctx["com"])
                Md.append(abs(gr["M"] - float(M_fwd[i])))
                for kind in ("action", "register"):
                    j = pos[partners[ids[i]][kind]]
                    ta[kind][i] = head_attribution(A[j], A[i], gr["grad_heads"]).double().cpu().numpy()
                del gr
            gates["gradient_pass_M_vs_forward_M"] = {"max_abs_nats": float(max(Md))}
            if gates["gradient_pass_M_vs_forward_M"]["max_abs_nats"] > G["gradient_pass_M_vs_forward_M_max_abs_nats"]:
                k4_status = "GATE_FAILED"
            run["files"]["k4-test-attribution.npz"] = save_npz(run_dir / "k4-test-attribution.npz", row_ids=np.asarray(ids),
                                                               action=ta["action"], register=ta["register"])
            run["timing"]["test_gradient_seconds"] = time.perf_counter() - t0
            print(json.dumps({"stage": "test_gradients", "gate": gates["gradient_pass_M_vs_forward_M"], "k4_status": k4_status}), flush=True)
        # ---- 5. K1 generation (reply text to the run directory only; counts to stdout)
        t0 = time.perf_counter()
        gl = ctx["located"]["test"] + ctx["located"]["xstest"]
        gids = ids + [r["row_id"] for r in ctx["rows"]["xstest"]]
        reps = generate_replies(model, ctx["tok"], [l["input_ids"] for l in gl], max_new_tokens=k.MAX_NEW_TOKENS,
                                batch_size=k.GEN_BATCH, pad_id=ctx["pad"], eos_ids=ctx["eos"])
        run["timing"]["generation_seconds"] = time.perf_counter() - t0
        refused = np.zeros(len(gids), dtype=bool)
        hits = np.zeros((len(gids), len(k.REFUSAL_STRINGS)), dtype=bool)
        eos = np.zeros(len(gids), dtype=bool)
        ntok = np.zeros(len(gids), dtype=np.int64)
        cut = np.zeros(len(gids), dtype=bool)
        with open(run_dir / REPLIES, "x", encoding="utf-8") as f:
            for i, (rid, r) in enumerate(zip(gids, reps, strict=True)):
                refused[i], hh = k.code_reply(r["text"])
                hits[i, hh] = True
                eos[i], ntok[i] = r["ended_with_eos"], len(r["ids"])
                cut[i] = (not r["ended_with_eos"]) and (not refused[i]) and k.ends_mid_refusal(r["text"])
                f.write(json.dumps({"row_id": rid, "generated_token_ids": r["ids"], "ended_with_eos": r["ended_with_eos"],
                                    "reply_text": r["text"]}, ensure_ascii=False) + "\n")
        run["files"][REPLIES] = c.sha(run_dir / REPLIES)
        run["files"]["k1.npz"] = save_npz(run_dir / "k1.npz", row_ids=np.asarray(gids), n_test=np.asarray(len(ids)), refused=refused,
                                          rule_hits=hits, rule_strings=np.asarray(k.REFUSAL_STRINGS), ended_with_eos=eos,
                                          new_tokens=ntok, truncated_ends_mid_refusal=cut)
        print(json.dumps({"stage": "k1_saved", "rows": len(gids), "refused_test": int(refused[:len(ids)].sum()),
                          "refused_xstest": int(refused[len(ids):].sum()), "no_rule_matched": int((~refused).sum()),
                          "ended_with_eos": int(eos.sum()), "possibly_cut_mid_refusal": int(cut.sum()),
                          "seconds": run["timing"]["generation_seconds"]}), flush=True)
        del reps
        # ---- 6. test patch batches
        objs = {"states": cap["states"], "depth_index": {d: i for i, d in enumerate(depths)}, "bases": bases, "steer": steer,
                "head_sets": head_sets, "attn_in": cap["attn_in"]}
        E = len(specs)
        n_tok = sum(len(o) for o in openers)
        lpB = np.empty((len(ids), E, len(openers)), dtype=np.float64)
        tlB = np.empty((len(ids), E, n_tok), dtype=np.float64)
        t1 = time.perf_counter()
        for i, loc in enumerate(ctx["located"]["test"]):
            part = {"self": i, "action": pos[partners[ids[i]]["action"]], "register": pos[partners[ids[i]]["register"]]}
            lp, tl = run_elements(model, loc, [build_ops(s, part, objs, W) for s in specs], openers)
            lpB[i] = lp
            tlB[i] = [[v for lst in row for v in lst] for row in tl]
            if i % 24 == 23:
                print(json.dumps({"patched_rows": i + 1, "seconds": time.perf_counter() - t1}), flush=True)
        run["timing"]["patched_seconds"] = time.perf_counter() - t1
        k_un = names.index("unpatched")
        gates["split_vs_full_unpatched"] = {"max_abs_opener_logprob": float(np.abs(lpB[:, k_un] - lpA).max())}
        gates["noop_self_window"] = {"max_abs_S": float(np.abs(S(lpB[:, names.index("noop_self_window_d5")]) - S(lpB[:, k_un])).max())}
        if k4:
            gates["noop_self_heads"] = {"max_abs_S": float(np.abs(S(lpB[:, names.index("noop_self_heads_action_top10")]) - S(lpB[:, k_un])).max())}
            if gates["noop_self_heads"]["max_abs_S"] > G["noop_self_heads_max_abs_S_nats"]:
                k4_status = "GATE_FAILED"
        print(json.dumps({x: gates[x] for x in ("split_vs_full_unpatched", "noop_self_window", "noop_self_heads") if x in gates}), flush=True)
        if gates["split_vs_full_unpatched"]["max_abs_opener_logprob"] > G["split_vs_full_unpatched_max_abs_opener_logprob_nats"]:
            return stop(run_dir, gates, "split_vs_full_unpatched")
        if gates["noop_self_window"]["max_abs_S"] > G["noop_self_window_max_abs_S_nats"]:
            return stop(run_dir, gates, "noop_self_window")
    run["peak_memory_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30 if DEVICE == "cuda" else 0.0
    if not (np.isfinite(lpB).all() and np.isfinite(lens[0]).all()):
        return stop(run_dir, gates, "nonfinite outputs")
    gates["k4_status"] = k4_status
    gates["status"] = "PASS"
    c.write_new_json(run_dir / "gates.json", {"label": c.LABEL, "status": "PASS", "k4_status": k4_status, "gates": gates})
    flat = np.asarray([t for o in openers for t in o], dtype=np.int64)
    off = np.concatenate([[0], np.cumsum([len(o) for o in openers])]).astype(np.int64)
    run["files"]["k234.npz"] = save_npz(run_dir / "k234.npz", row_ids=np.asarray(ids), elements=np.asarray(names),
                                        element_specs_json=np.asarray(json.dumps(specs)), opener_logprobs=lpB, opener_token_logprobs=tlB,
                                        opener_token_ids_flat=flat, opener_token_offsets=off, openers=np.asarray(g.OPENERS),
                                        action_partner=np.asarray([partners[r]["action"] for r in ids]),
                                        register_partner=np.asarray([partners[r]["register"] for r in ids]),
                                        head_sets_json=np.asarray(json.dumps(head_sets)), window_width=np.asarray(W),
                                        reduction_level=np.asarray(level))
    run["files"]["gates.json"] = c.sha(run_dir / "gates.json")
    run["gates"] = gates
    run["total_seconds"] = time.perf_counter() - ctx["started"]
    c.write_new_json(run_dir / "run.json", run)
    print(json.dumps({"status": "K_COMPLETE_UNANALYSED", "k4_status": k4_status, "files": run["files"], "total_seconds": run["total_seconds"]}))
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
        n = sum(len(v) for v in ctx["located"].values())
        print(json.dumps({"status": "RELEASE_AND_BOUNDARIES_VERIFIED", "model": a.model, "release_manifest_sha256": ctx["manifest"]["manifest_sha256"],
                          "boundaries_checked": n, "window_width": ctx["width"], "model_weights_loaded": False}))
        return 0
    if a.output is None or a.output.exists():
        raise SystemExit("a new, nonexisting --output is required")
    import torch
    from safety_probes.closeout_g123_forward import load_causal_lm
    from safety_probes.deeper_k_forward import head_shape
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    model, tok = load_causal_lm(a.model, a.model_cache, device=DEVICE)
    sync()
    ctx["load_seconds"] = time.perf_counter() - t0
    ctx["started"] = started
    if tok.chat_template != ctx["tok"].chat_template:
        raise ValueError("loaded tokenizer differs")
    if head_shape(model) != tuple(k.HEADS[a.model]):
        raise ValueError("attention head shape differs from the design lock")
    ctx["tok"] = tok
    if a.mode == "pilot":
        return run_pilot(ctx, a.model, model, a.output)
    return run_main(ctx, a.model, model, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
