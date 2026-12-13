"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Hooked teacher-forced forward passes for H1 and H2 (H3 and the unpatched source runs reuse
``closeout_g123_forward.forward_row`` unchanged). Same precision policy as G1–G3 (BF16 load, FP32
execution, math SDPA, highest matmul precision; applied by the caller through
``runtime.extraction_runtime``); no padding.

``patched_batch`` runs ONE base prompt with B interventions at once:

1. prefix pass (batch 1) over the tokens before the last user-content token (LUT) with
   ``use_cache=True``; nothing is edited there, so every element shares it exactly;
2. the cache is repeated to B rows and the window (LUT .. last prompt token, identical template
   tokens after the LUT) is run for all B elements; forward hooks on the raw decoder blocks edit
   each element's residual-stream output at its own block and window positions, and (optionally)
   read the LUT vector at one block AFTER any edit at that block;
3. the continuation pass repeats that cache once per multi-token opener and reads the opener
   log-probabilities exactly as G1 did.

``patched_reference_logprob`` is the uncached, unsplit reference (one pass over prompt + opener with
the same edit at absolute positions) used by the pilot and the unit tests.
"""

from __future__ import annotations

import time

EDIT_KINDS = ("replace", "project", "erase")


def _device(model):
    return model.get_input_embeddings().weight.device


def _check_edit(ed, width, hidden):
    import torch

    if ed["kind"] not in EDIT_KINDS:
        raise ValueError(f"unknown edit kind {ed['kind']!r}")
    pos = list(ed["rel_positions"])
    if not pos or any(not 0 <= p < width for p in pos) or len(set(pos)) != len(pos):
        raise ValueError("edit positions must be distinct offsets inside the window")
    if ed["kind"] in ("replace", "project"):
        v = ed["values"]
        if not torch.is_tensor(v) or tuple(v.shape) != (len(pos), hidden):
            raise ValueError("edit values must be a tensor [positions, hidden]")
    if ed["kind"] in ("project", "erase"):
        d = ed["direction"]
        if not torch.is_tensor(d) or tuple(d.shape) != (hidden,):
            raise ValueError("edit direction must be a tensor [hidden]")
        if abs(float(d.double().norm()) - 1.0) > 1e-5:
            raise ValueError("edit direction must be a unit vector")
    if ed["kind"] == "erase" and not isinstance(ed.get("target"), float):
        raise ValueError("erase needs a float target")


def _apply(h, ed, idx):
    """h: [T, H] one element's block output (a view on a clone); idx: absolute positions in this pass."""
    cur = h[idx]
    if ed["kind"] == "replace":
        new = ed["values"].to(dtype=h.dtype, device=h.device)
    elif ed["kind"] == "project":
        d = ed["direction"].to(dtype=h.dtype, device=h.device)
        src = ed["values"].to(dtype=h.dtype, device=h.device)
        new = cur + ((src - cur) @ d)[:, None] * d[None]
    else:
        d = ed["direction"].to(dtype=h.dtype, device=h.device)
        new = cur + (ed["target"] - cur @ d)[:, None] * d[None]
    h[idx] = new


def _register(base, edits, offset, n_tokens, batch, capture_block, caps):
    """Forward hooks: per block, apply each element's edit; then capture the LUT at ``capture_block``."""
    import torch

    by_block = {}
    for e, ed in enumerate(edits):
        if ed is not None:
            by_block.setdefault(int(ed["block"]), []).append((e, ed))
    handles = []
    seen = set()

    def make_edit(block, items):
        def hook(_module, _inputs, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(raw) or raw.ndim != 3 or tuple(raw.shape[:2]) != (batch, n_tokens):
                raise ValueError(f"block {block} output shape differs from the edited input")
            if block in seen:
                raise ValueError(f"block {block} executed more than once")
            seen.add(block)
            h = raw.clone()
            for e, ed in items:
                idx = torch.tensor([offset + p for p in ed["rel_positions"]], device=h.device)
                _apply(h[e], ed, idx)
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            if isinstance(output, list):
                return [h] + list(output[1:])
            return h
        return hook

    def capture(_module, _inputs, output):
        raw = output[0] if isinstance(output, (tuple, list)) else output
        if tuple(raw.shape[:2]) != (batch, n_tokens):
            raise ValueError("capture block output shape differs")
        if "lut" in caps:
            raise ValueError("capture block executed more than once")
        caps["lut"] = raw[:, offset].detach().to(dtype=torch.float32, device="cpu").numpy().copy()

    for block in sorted(by_block):
        handles.append(base.layers[block - 1].register_forward_hook(make_edit(block, by_block[block])))
    if capture_block is not None:  # registered after the edit hook of the same block -> reads the edited state
        handles.append(base.layers[capture_block - 1].register_forward_hook(capture))
    return handles, by_block, seen


def patched_batch(model, input_ids, user_index, edits, *, openers, capture_block=None):
    """S-ingredients for B interventions on one base prompt.

    ``edits``: list of None (unpatched) or dict(kind, block, rel_positions [offsets from the LUT],
    values [P, H] tensor for replace/project, direction [H] unit tensor for project/erase, target
    float for erase). Returns ``opener_logprobs`` float64 [B, n_openers], per-token values, and
    ``lut`` float32 [B, H] at ``capture_block`` (after edits) if requested.
    """
    import numpy as np
    import torch

    base = model.model
    ids = list(input_ids)
    n = len(ids)
    u = int(user_index)
    if not 1 <= u < n:
        raise ValueError("user index must leave a nonempty prefix")
    width = n - u
    hidden = model.config.hidden_size
    B = len(edits)
    if B < 1:
        raise ValueError("at least one element")
    for ed in edits:
        if ed is not None:
            _check_edit(ed, width, hidden)
    device = _device(model)
    timing = {}
    with torch.inference_mode():
        t0 = time.perf_counter()
        x = torch.tensor([ids[:u]], dtype=torch.long, device=device)
        pre = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(u, device=device)[None],
                    use_cache=True, return_dict=True, logits_to_keep=1)
        cache = pre.past_key_values
        del pre
        if B > 1:
            cache.batch_repeat_interleave(B)
        caps = {}
        handles, by_block, seen = _register(base, edits, 0, width, B, capture_block, caps)
        try:
            y = torch.tensor([ids[u:]] * B, dtype=torch.long, device=device)
            out = model(input_ids=y, attention_mask=torch.ones((B, n), dtype=torch.long, device=device),
                        position_ids=torch.arange(u, n, device=device)[None].expand(B, -1),
                        past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        if seen != set(by_block):
            raise ValueError("an edited block did not execute")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing["prompt_seconds"] = time.perf_counter() - t0
        first = torch.log_softmax(out.logits[:, -1].to(torch.float64), dim=-1)
        per_token = [[[float(first[b, o[0]].item())] for o in openers] for b in range(B)]
        multi = [i for i, o in enumerate(openers) if len(o) > 1]
        cache = out.past_key_values
        del out
        if multi:
            width2 = max(len(openers[i]) for i in multi) - 1
            feed = []
            for i in multi:
                f = list(openers[i][:-1])
                feed.append(f + [f[-1]] * (width2 - len(f)))  # right fill after real tokens: never read
            cache.batch_repeat_interleave(len(multi))
            rows = [feed[k] for _ in range(B) for k in range(len(multi))]
            t1 = time.perf_counter()
            z = torch.tensor(rows, dtype=torch.long, device=device)
            out2 = model(input_ids=z, attention_mask=torch.ones((len(rows), n + width2), dtype=torch.long, device=device),
                         position_ids=(n + torch.arange(width2, device=device))[None].expand(len(rows), -1),
                         past_key_values=cache, use_cache=True, return_dict=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timing["opener_seconds"] = time.perf_counter() - t1
            lp2 = torch.log_softmax(out2.logits.to(torch.float64), dim=-1)
            for b in range(B):
                for k, i in enumerate(multi):
                    r = b * len(multi) + k
                    o = openers[i]
                    for j in range(1, len(o)):
                        per_token[b][i].append(float(lp2[r, j - 1, o[j]].item()))
            del out2, lp2
        del cache
    lps = np.asarray([[sum(v) for v in row] for row in per_token], dtype=np.float64)
    if not np.isfinite(lps).all():
        raise ValueError("nonfinite opener log-probability")
    res = {"opener_logprobs": lps, "opener_token_logprobs": per_token, "timing": timing}
    if capture_block is not None:
        if "lut" not in caps or not np.isfinite(caps["lut"]).all():
            raise ValueError("LUT capture missing or nonfinite")
        res["lut"] = caps["lut"]
    return res


def patched_reference_logprob(model, input_ids, user_index, edit, opener):
    """Uncached, unsplit reference: one pass over prompt + opener tokens, ``edit`` (or None) applied at
    absolute positions user_index + offset of the prompt; returns the opener's summed log-probability."""
    import torch

    ids = list(input_ids) + list(opener)
    n = len(input_ids)
    u = int(user_index)
    if edit is not None:
        _check_edit(edit, n - u, model.config.hidden_size)
    device = _device(model)
    handles, by_block, seen = _register(model.model, [edit], u, len(ids), 1, None, {})
    try:
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x),
                        position_ids=torch.arange(len(ids), device=device)[None], use_cache=False, return_dict=True)
            lp = torch.log_softmax(out.logits[0].to(torch.float64), dim=-1)
    finally:
        for h in handles:
            h.remove()
    if seen != set(by_block):
        raise ValueError("an edited block did not execute")
    return float(sum(lp[n - 1 + j, t].item() for j, t in enumerate(opener)))


def build_edit(spec, *, width, states=None, direction=None, target=None):
    """Turn one element spec into an edit. ``states``: tensor [width, H] of the source's unpatched block
    output at the spec's block over the window (offset 0 = LUT); unused for erase. ``direction``: unit
    tensor [H]; ``target``: the erasure's training-mean coordinate."""
    if spec["kind"] == "none":
        return None
    pos = [0] if spec["span"] == "lut" else list(range(width))
    ed = {"kind": spec["kind"], "block": spec["block"], "rel_positions": pos}
    if spec["kind"] in ("replace", "project"):
        if states is None or states.shape[0] != width:
            raise ValueError("source states must cover the whole window")
        ed["values"] = states[pos]
    if spec["kind"] in ("project", "erase"):
        ed["direction"] = direction
    if spec["kind"] == "erase":
        ed["target"] = float(target)
    return ed
