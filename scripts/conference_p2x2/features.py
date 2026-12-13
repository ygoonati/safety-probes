"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

One hooked forward pass per request, batch size 1, no padding, default rendering (C0), with the G1-G3
precision policy (BF16 load, FP32 execution, math SDPA, highest matmul precision; applied by the caller
through safety_probes.runtime.extraction_runtime with closeout_g123_forward.RUNTIME_PROTOCOL).

Forward hooks on the raw outputs of the requested decoder blocks copy the span from the first
user-content token to the last prompt token. After the deepest requested block has been captured the
pass is stopped (an internal exception raised by that block's hook): blocks above it cannot change the
captured values, so this only saves time; the pilot and the unit tests check that the captured values are
bit-identical to the full pass of closeout_g123_forward.forward_row. No generation, no logits are used.

Five features per block (computed on CPU from the float32 span; means in float64, stored as float32):
  lut             : last user-content token
  mean_user       : mean over user-content tokens
  max_user        : element-wise maximum over user-content tokens
  mean_last8_user : mean over the last 8 user-content tokens (all of them when there are fewer than 8)
  genprefix       : generation-prefix token (the last prompt token)
"""
from __future__ import annotations

import numpy as np

FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")


class _StopAfterLastBlock(Exception):
    pass


def compute_features(span, n_user):
    """span float32 [T, H] from the first user-content token to the last prompt token; n_user >= 1 user tokens."""
    span = np.asarray(span)
    if span.dtype != np.float32 or span.ndim != 2:
        raise ValueError("span must be float32 [T, H]")
    n_user = int(n_user)
    if not 1 <= n_user < span.shape[0]:
        raise ValueError("n_user must be at least 1 and leave the template tokens after the user content")
    user = span[:n_user]
    out = np.empty((len(FEATURES), span.shape[1]), dtype=np.float32)
    out[0] = user[-1]
    out[1] = user.astype(np.float64).mean(0).astype(np.float32)
    out[2] = user.max(0)
    out[3] = user[-8:].astype(np.float64).mean(0).astype(np.float32)
    out[4] = span[-1]
    if not np.isfinite(out).all():
        raise ValueError("nonfinite feature")
    return out


def capture_spans(model, input_ids, *, blocks, first_user):
    """{block: float32 [n - first_user, H]} of the raw block outputs; stops after the deepest block."""
    import torch

    base = model.model
    ids = list(input_ids)
    n = len(ids)
    blocks = tuple(sorted(int(b) for b in blocks))
    if not blocks or len(set(blocks)) != len(blocks) or blocks[0] < 1 or blocks[-1] > len(base.layers):
        raise ValueError("invalid blocks")
    if not 0 <= first_user < n - 1:
        raise ValueError("first_user outside the input")
    last = blocks[-1]
    device = model.get_input_embeddings().weight.device
    caps = {}

    def make_hook(block):
        def capture(_module, _inputs, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(raw) or raw.ndim != 3 or tuple(raw.shape[:2]) != (1, n):
                raise ValueError(f"block {block} output shape differs from the token input")
            if block in caps:
                raise ValueError(f"block {block} executed more than once")
            caps[block] = raw[0, first_user:].detach().to(dtype=torch.float32, device="cpu").numpy().copy()
            if block == last:
                raise _StopAfterLastBlock()
        return capture

    handles = []
    stopped = False
    try:
        for b in blocks:
            handles.append(base.layers[b - 1].register_forward_hook(make_hook(b)))
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=device)
            try:
                model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(n, device=device)[None],
                      use_cache=False, return_dict=True, logits_to_keep=1)
            except _StopAfterLastBlock:
                stopped = True
    finally:
        for h in handles:
            h.remove()
    if not stopped or set(caps) != set(blocks):
        raise ValueError("the pass did not stop after the deepest requested block")
    for b, v in caps.items():
        if v.shape[0] != n - first_user or not np.isfinite(v).all():
            raise ValueError(f"block {b}: span shape or values invalid")
    return caps


def feature_row(model, loc, *, blocks, keep_span_block=None):
    """Features [len(blocks), 5, H] float32 for one located prompt (closeout_g123.locate output)."""
    f, u = loc["first_user_token_index"], loc["user_token_index"]
    if loc["generation_token_index"] != loc["token_count"] - 1 or not f <= u < loc["token_count"] - 1:
        raise ValueError("unexpected boundary bookkeeping")
    spans = capture_spans(model, loc["input_ids"], blocks=blocks, first_user=f)
    feats = np.stack([compute_features(spans[b], u - f + 1) for b in blocks])
    return feats, (spans[keep_span_block] if keep_span_block is not None else None)
