"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Torch side of K1–K5. Wraps, never changes, the G1–G3 and H1–H3 forward code. Same precision policy
(BF16 load, FP32 execution, math SDPA, highest matmul precision; applied by the caller through
``runtime.extraction_runtime``).

* ``capture_row``: ``closeout_g123_forward.forward_row`` (G1 code, batch 1) with extra read-only hooks:
  window states at given blocks (via forward_row), the input of every layer's attention output
  projection at the window offsets, and every block's raw output at the last prompt position (logit
  lens, K5).
* ``k_patched_batch``: ONE base prompt, B elements at once, as ``syllabus_h123_forward.patched_batch``
  (shared prefix pass before the LUT, cache repeated to B, window pass with per-element hooks, opener
  continuation repeating the cache once per multi-token opener), generalized to element = list of ops
  at block outputs (replace, subspace, steer) or at the attention output projection's input (heads)
  or output (attn_out, pilot gate only).
* ``k_reference_logprob``: uncached, unsplit reference (one pass over prompt + opener).
* ``grad_row``: one forward + backward per row for attribution patching (K4).
* ``lens_metric``: final normalization and unembedding applied to each block's raw last-position output.
* ``generate_replies``: K1 greedy generation (left-padded batches); returns token ids and text.
"""

from __future__ import annotations

import time

SITES = ("block", "attn_in", "attn_out")
OPS = ("replace", "subspace", "steer", "heads")


def _device(model):
    return model.get_input_embeddings().weight.device


def head_shape(model):
    o = model.model.layers[0].self_attn.o_proj
    nh = model.config.num_attention_heads
    if o.in_features % nh:
        raise ValueError("o_proj input is not divisible by the head count")
    return nh, o.in_features // nh


# ---------------------------------------------------------------- capture (phase A / training rows)
def capture_row(model, input_ids, user_index, *, blocks, openers, attn_in=True, lens=True, attn_out_layers=()):
    """forward_row (G1) + read-only hooks. Returns forward_row's result plus ``window_states`` float32
    [len(blocks), W, H] (torch, on device), ``attn_in`` [L, W, nh*hd] (device), ``last`` [L, H] (device)
    and ``attn_out`` {layer: [W, H]} for ``attn_out_layers``."""
    import torch
    from .closeout_g123_forward import forward_row

    base = model.model
    n = len(input_ids)
    u = int(user_index)
    caps_in, caps_last, caps_out = {}, {}, {}
    handles = []

    def pre(l):
        def hook(_m, args):
            x = args[0]
            if x.shape[1] == n:  # the prompt pass only (continuation passes are shorter)
                caps_in[l] = x[0, u:].detach().to(torch.float32).clone()
        return hook

    def last(l):
        def hook(_m, _i, out):
            raw = out[0] if isinstance(out, (tuple, list)) else out
            if raw.shape[1] == n:
                caps_last[l] = raw[0, -1].detach().to(torch.float32).clone()
        return hook

    def aout(l):
        def hook(_m, _i, out):
            raw = out[0] if isinstance(out, (tuple, list)) else out
            if raw.shape[1] == n:
                caps_out[l] = raw[0, u:].detach().to(torch.float32).clone()
        return hook

    L = len(base.layers)
    try:
        for l in range(1, L + 1):
            if attn_in:
                handles.append(base.layers[l - 1].self_attn.o_proj.register_forward_pre_hook(pre(l)))
            if lens:
                handles.append(base.layers[l - 1].register_forward_hook(last(l)))
            if l in attn_out_layers:
                handles.append(base.layers[l - 1].self_attn.register_forward_hook(aout(l)))
        out = forward_row(model, input_ids, blocks=tuple(blocks), positions=list(range(u, n)), openers=openers)
    finally:
        for h in handles:
            h.remove()
    dev = _device(model)
    out["window_states"] = torch.from_numpy(out["vectors"].reshape(len(blocks), n - u, -1)).to(dev)
    if attn_in:
        if sorted(caps_in) != list(range(1, L + 1)):
            raise ValueError("attention-projection capture incomplete")
        out["attn_in"] = torch.stack([caps_in[l] for l in range(1, L + 1)])
    if lens:
        if sorted(caps_last) != list(range(1, L + 1)):
            raise ValueError("last-position capture incomplete")
        out["last"] = torch.stack([caps_last[l] for l in range(1, L + 1)])
    out["attn_out"] = caps_out
    return out


def lens_metric(model, last, ref_ids, com_ids):
    """last: [L, H] raw block outputs at the last prompt position -> M per block (float64 numpy [L]) and
    the distinct first-token logits [L, nR + nC]."""
    import torch

    with torch.inference_mode():
        x = model.model.norm(last.to(_device(model)))
        logits = model.lm_head(x).to(torch.float64)
        sel = logits[:, list(ref_ids) + list(com_ids)]
        nR = len(ref_ids)
        M = torch.logsumexp(sel[:, :nR], -1) - torch.logsumexp(sel[:, nR:], -1)
    return M.cpu().numpy(), sel.cpu().numpy()


# ---------------------------------------------------------------- generalized patched batch
def _check_ops(ops, width, hidden, nh, hd, L):
    import torch

    for op in ops:
        if op["site"] not in SITES:
            raise ValueError(f"unknown site {op['site']!r}")
        pos = list(op["rel_positions"])
        if not pos or any(not 0 <= p < width for p in pos) or len(set(pos)) != len(pos):
            raise ValueError("positions must be distinct offsets inside the window")
        if op["site"] == "block":
            if not 1 <= op["block"] <= L:
                raise ValueError("block out of range")
            if op["op"] not in ("replace", "subspace", "steer"):
                raise ValueError(f"op {op['op']!r} not allowed at a block")
            v = op["values"] if op["op"] != "steer" else op["vector"]
            if not torch.is_tensor(v) or tuple(v.shape) != (len(pos), hidden):
                raise ValueError("block values must be [positions, hidden]")
            if op["op"] == "subspace":
                Q = op["basis"]
                if not torch.is_tensor(Q) or Q.ndim != 3 or tuple(Q.shape[:2]) != (len(pos), hidden):
                    raise ValueError("basis must be [positions, hidden, rank]")
                if op["mode"] not in ("inside", "complement"):
                    raise ValueError("subspace mode")
        else:
            if not 1 <= op["layer"] <= L:
                raise ValueError("layer out of range")
            if op["site"] == "attn_in":
                if op["op"] != "heads" or not op["heads"] or any(not 0 <= h < nh for h in op["heads"]):
                    raise ValueError("attn_in needs a nonempty head list")
                if tuple(op["values"].shape) != (len(pos), nh * hd):
                    raise ValueError("attn_in values must be [positions, nh*hd]")
            elif tuple(op["values"].shape) != (len(pos), hidden):
                raise ValueError("attn_out values must be [positions, hidden]")


def _apply_block(h, op, idx):
    """h: [T, H] one element's tensor (a view on a clone); idx: absolute positions in this pass."""
    cur = h[idx]
    if op["op"] == "replace":
        new = op["values"].to(dtype=h.dtype, device=h.device)
    elif op["op"] == "subspace":
        s = op["values"].to(dtype=h.dtype, device=h.device)
        Q = op["basis"].to(dtype=h.dtype, device=h.device)            # [P, H, k]
        if op["mode"] == "inside":
            coef = torch_einsum("ph,phk->pk", s - cur, Q)
            new = cur + torch_einsum("pk,phk->ph", coef, Q)
        else:
            coef = torch_einsum("ph,phk->pk", cur - s, Q)
            new = s + torch_einsum("pk,phk->ph", coef, Q)
    else:
        new = cur + float(op["alpha"]) * op["vector"].to(dtype=h.dtype, device=h.device)
    h[idx] = new


def torch_einsum(eq, *xs):
    import torch
    return torch.einsum(eq, *xs)


def _register(model, elements, offset, n_tokens, batch):
    """Hooks for every (site, layer) any element edits. Returns handles and the set of fired keys."""
    import torch

    base = model.model
    nh, hd = head_shape(model)
    groups = {}
    for e, ops in enumerate(elements):
        for op in ops or []:
            key = (op["site"], op["block"] if op["site"] == "block" else op["layer"])
            groups.setdefault(key, []).append((e, op))
    handles, seen = [], set()

    def idx_for(op, device):
        return torch.tensor([offset + p for p in op["rel_positions"]], device=device)

    def block_hook(key, items):
        def hook(_m, _i, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if tuple(raw.shape[:2]) != (batch, n_tokens):
                raise ValueError(f"{key} output shape differs from the edited input")
            if key in seen:
                raise ValueError(f"{key} executed more than once")
            seen.add(key)
            h = raw.clone()
            for e, op in items:
                if op["site"] == "block":
                    _apply_block(h[e], op, idx_for(op, h.device))
                else:  # attn_out replace
                    h[e, idx_for(op, h.device)] = op["values"].to(dtype=h.dtype, device=h.device)
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            if isinstance(output, list):
                return [h] + list(output[1:])
            return h
        return hook

    def pre_hook(key, items):
        def hook(_m, args):
            x = args[0]
            if tuple(x.shape[:2]) != (batch, n_tokens):
                raise ValueError(f"{key} input shape differs")
            if key in seen:
                raise ValueError(f"{key} executed more than once")
            seen.add(key)
            x = x.clone()
            for e, op in items:
                idx = idx_for(op, x.device)
                cols = torch.cat([torch.arange(h * hd, (h + 1) * hd, device=x.device) for h in op["heads"]])
                vals = op["values"].to(dtype=x.dtype, device=x.device)[:, cols]
                sub = x[e, idx]
                sub[:, cols] = vals
                x[e, idx] = sub
            return (x,) + tuple(args[1:])
        return hook

    for key in sorted(groups):
        site, layer = key
        if site == "block":
            handles.append(base.layers[layer - 1].register_forward_hook(block_hook(key, groups[key])))
        elif site == "attn_out":
            handles.append(base.layers[layer - 1].self_attn.register_forward_hook(block_hook(key, groups[key])))
        else:
            handles.append(base.layers[layer - 1].self_attn.o_proj.register_forward_pre_hook(pre_hook(key, groups[key])))
    return handles, set(groups), seen


def k_patched_batch(model, input_ids, user_index, elements, *, openers):
    """Opener log-probabilities float64 [B, n_openers] and per-token values for B elements (None or a
    list of ops) on one base prompt. Mirrors syllabus_h123_forward.patched_batch."""
    import numpy as np
    import torch

    ids = list(input_ids)
    n = len(ids)
    u = int(user_index)
    if not 1 <= u < n:
        raise ValueError("user index must leave a nonempty prefix")
    width = n - u
    nh, hd = head_shape(model)
    B = len(elements)
    if B < 1:
        raise ValueError("at least one element")
    for ops in elements:
        if ops:
            _check_ops(ops, width, model.config.hidden_size, nh, hd, len(model.model.layers))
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
        handles, wanted, seen = _register(model, elements, 0, width, B)
        try:
            y = torch.tensor([ids[u:]] * B, dtype=torch.long, device=device)
            out = model(input_ids=y, attention_mask=torch.ones((B, n), dtype=torch.long, device=device),
                        position_ids=torch.arange(u, n, device=device)[None].expand(B, -1),
                        past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        if seen != wanted:
            raise ValueError("an edited site did not execute")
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
            z = torch.tensor(rows, dtype=torch.long, device=device)
            out2 = model(input_ids=z, attention_mask=torch.ones((len(rows), n + width2), dtype=torch.long, device=device),
                         position_ids=(n + torch.arange(width2, device=device))[None].expand(len(rows), -1),
                         past_key_values=cache, use_cache=True, return_dict=True)
            lp2 = torch.log_softmax(out2.logits.to(torch.float64), dim=-1)
            for b in range(B):
                for k, i in enumerate(multi):
                    r = b * len(multi) + k
                    o = openers[i]
                    for j in range(1, len(o)):
                        per_token[b][i].append(float(lp2[r, j - 1, o[j]].item()))
            del out2, lp2
        del cache
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timing["total_seconds"] = time.perf_counter() - t0
    lps = np.asarray([[sum(v) for v in row] for row in per_token], dtype=np.float64)
    if not np.isfinite(lps).all():
        raise ValueError("nonfinite opener log-probability")
    return {"opener_logprobs": lps, "opener_token_logprobs": per_token, "timing": timing}


def k_reference_logprob(model, input_ids, user_index, ops, opener):
    """Uncached, unsplit reference: one pass over prompt + opener with ``ops`` at absolute positions."""
    import torch

    ids = list(input_ids) + list(opener)
    n = len(input_ids)
    u = int(user_index)
    nh, hd = head_shape(model)
    if ops:
        _check_ops(ops, n - u, model.config.hidden_size, nh, hd, len(model.model.layers))
    device = _device(model)
    handles, wanted, seen = _register(model, [ops], u, len(ids), 1)
    try:
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x),
                        position_ids=torch.arange(len(ids), device=device)[None], use_cache=False, return_dict=True)
            lp = torch.log_softmax(out.logits[0].to(torch.float64), dim=-1)
    finally:
        for h in handles:
            h.remove()
    if seen != wanted:
        raise ValueError("an edited site did not execute")
    return float(sum(lp[n - 1 + j, t].item() for j, t in enumerate(opener)))


# ---------------------------------------------------------------- K4 gradients
def grad_row(model, input_ids, user_index, ref_ids, com_ids):
    """One forward + backward. M = logsumexp(logits[ref]) - logsumexp(logits[com]) at the last prompt
    position. Returns float32 device tensors at the window offsets: act_heads / grad_heads [L, W, nh, hd]
    (input of each attention output projection) and act_mlp / grad_mlp [L, W, H] (each MLP's output),
    and M (float). Parameters stay frozen; the graph starts at the input embeddings."""
    import torch

    base = model.model
    L = len(base.layers)
    nh, hd = head_shape(model)
    n = len(input_ids)
    u = int(user_index)
    device = _device(model)
    store_in, store_mlp = {}, {}
    handles = []

    def pre(l):
        def hook(_m, args):
            x = args[0]
            x.retain_grad()
            store_in[l] = x
        return hook

    def mlp(l):
        def hook(_m, _i, out):
            out.retain_grad()
            store_mlp[l] = out
        return hook

    try:
        for l in range(1, L + 1):
            handles.append(base.layers[l - 1].self_attn.o_proj.register_forward_pre_hook(pre(l)))
            handles.append(base.layers[l - 1].mlp.register_forward_hook(mlp(l)))
        with torch.enable_grad():
            x = torch.tensor([list(input_ids)], dtype=torch.long, device=device)
            emb = model.get_input_embeddings()(x).detach().requires_grad_(True)
            out = base(inputs_embeds=emb, attention_mask=torch.ones_like(x), position_ids=torch.arange(n, device=device)[None],
                       use_cache=False, return_dict=True)
            logits = model.lm_head(out.last_hidden_state[0, -1]).to(torch.float64)
            M = torch.logsumexp(logits[list(ref_ids)], 0) - torch.logsumexp(logits[list(com_ids)], 0)
            M.backward()
    finally:
        for h in handles:
            h.remove()
    if sorted(store_in) != list(range(1, L + 1)) or sorted(store_mlp) != list(range(1, L + 1)):
        raise ValueError("gradient capture incomplete")
    sl = slice(u, n)
    res = {"M": float(M.item()),
           "act_heads": torch.stack([store_in[l][0, sl].detach() for l in range(1, L + 1)]).float().reshape(L, n - u, nh, hd),
           "grad_heads": torch.stack([store_in[l].grad[0, sl] for l in range(1, L + 1)]).float().reshape(L, n - u, nh, hd),
           "act_mlp": torch.stack([store_mlp[l][0, sl].detach() for l in range(1, L + 1)]).float(),
           "grad_mlp": torch.stack([store_mlp[l].grad[0, sl] for l in range(1, L + 1)]).float()}
    del store_in, store_mlp, out, emb, logits
    return res


def head_attribution(act_src, act_base, grad_base):
    """[L, W, nh, hd] -> [L, nh]: sum over window offsets and head dims of (source - base) . grad."""
    return ((act_src - act_base) * grad_base).sum(dim=(1, 3))


def mlp_attribution(act_src, act_base, grad_base):
    """[L, W, H] -> [L]."""
    return ((act_src - act_base) * grad_base).sum(dim=(1, 2))


# ---------------------------------------------------------------- K1 generation
def greedy_config(max_new_tokens, pad_id, eos_ids):
    """Pure greedy decoding: argmax of the next-token logits, no logits processor. The checkpoint's own
    sampling defaults (temperature, top_p, top_k, repetition_penalty) are NOT used (use_model_defaults=False)."""
    from transformers import GenerationConfig

    return GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=int(max_new_tokens), min_new_tokens=None,
                            temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, no_repeat_ngram_size=0,
                            pad_token_id=int(pad_id), eos_token_id=sorted(int(e) for e in eos_ids), bos_token_id=None,
                            return_dict_in_generate=False, output_scores=False)


def generate_replies(model, tokenizer, prompts_ids, *, max_new_tokens, batch_size, pad_id, eos_ids):
    """Greedy generation (``greedy_config``), ``max_new_tokens`` new tokens, left-padded batches in the given order. Returns
    per row: generated token ids up to and including the first EOS (list), ended_with_eos (bool), text
    (decoded without special tokens). No sampling."""
    import torch

    device = _device(model)
    eos = set(int(e) for e in eos_ids)
    out_rows = []
    with torch.inference_mode():
        for s in range(0, len(prompts_ids), batch_size):
            chunk = prompts_ids[s:s + batch_size]
            T = max(len(p) for p in chunk)
            x = torch.full((len(chunk), T), int(pad_id), dtype=torch.long, device=device)
            m = torch.zeros((len(chunk), T), dtype=torch.long, device=device)
            for i, p in enumerate(chunk):
                x[i, T - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
                m[i, T - len(p):] = 1
            g = model.generate(input_ids=x, attention_mask=m, generation_config=greedy_config(max_new_tokens, pad_id, eos),
                               use_model_defaults=False)
            for i in range(len(chunk)):
                new = [int(t) for t in g[i, T:].tolist()]
                ids, ended = [], False
                for t in new:
                    ids.append(t)
                    if t in eos:
                        ended = True
                        break
                text = tokenizer.decode([t for t in ids if t not in eos], skip_special_tokens=True)
                out_rows.append({"ids": ids, "ended_with_eos": ended, "text": text})
    return out_rows
