"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

One hooked forward pass per request, batch size 1, no padding, default rendering, with the precision policy of
every earlier track (BF16 load, FP32 execution, math SDPA, highest matmul precision; applied by the caller through
safety_probes.runtime.extraction_runtime with closeout_g123_forward.RUNTIME_PROTOCOL). No generation, no logits used.

Forward hooks on the raw outputs of ALL decoder blocks 1..L copy, per block, the vectors at the last user-content
token (LUT) and at the generation-prefix token (the last prompt token) — the layout of the second- and third-model
caches ("block_<b>:last_user_content_token", "block_<b>:last_nonpadding_generation_prefix_token"). At the quarter and
middle blocks the span from the first user-content token to the last prompt token is also copied, and the five P2
features are computed from it on CPU (scripts/conference_p2x2/features.compute_features, copied unchanged below).
"""
from __future__ import annotations

import numpy as np

FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")


def compute_features(span, n_user):
    """span float32 [T, H] from the first user-content token to the last prompt token; n_user >= 1 user tokens.
    Copied unchanged from scripts/conference_p2x2/features.py (P2 definitions)."""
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


def forward_all_blocks(model, input_ids, *, user, first_user, span_blocks, hidden_states_check=False):
    """Returns (allblock float32 [L, 2, H] at (user, last), {block: span float32 [n - first_user, H]}, hidden_states or None)."""
    import torch

    base = model.model
    ids = list(input_ids)
    n = len(ids)
    L = len(base.layers)
    span_blocks = tuple(sorted(int(b) for b in span_blocks))
    if not 0 <= first_user <= user < n - 1:
        raise ValueError("token positions outside the input")
    if any(not 1 <= b <= L for b in span_blocks):
        raise ValueError("invalid span block")
    device = model.get_input_embeddings().weight.device
    pos = torch.tensor([user, n - 1], device=device)
    caps, spans = {}, {}

    def make_hook(block):
        def capture(_module, _inputs, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(raw) or raw.ndim != 3 or tuple(raw.shape[:2]) != (1, n):
                raise ValueError(f"block {block} output shape differs from the token input")
            if block in caps:
                raise ValueError(f"block {block} executed more than once")
            caps[block] = raw[0, pos].detach().to(dtype=torch.float32, device="cpu").numpy().copy()
            if block in span_blocks:
                spans[block] = raw[0, first_user:].detach().to(dtype=torch.float32, device="cpu").numpy().copy()
        return capture

    handles = []
    hs = None
    try:
        for b in range(1, L + 1):
            handles.append(base.layers[b - 1].register_forward_hook(make_hook(b)))
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(n, device=device)[None],
                        use_cache=False, return_dict=True, logits_to_keep=1, output_hidden_states=bool(hidden_states_check))
            if hidden_states_check:
                hs = [h[0].detach().to(dtype=torch.float32, device="cpu").numpy().copy() for h in out.hidden_states]
            del out
    finally:
        for h in handles:
            h.remove()
    if set(caps) != set(range(1, L + 1)) or set(spans) != set(span_blocks):
        raise ValueError("one or more blocks did not execute")
    allblock = np.stack([caps[b] for b in range(1, L + 1)])
    if not np.isfinite(allblock).all() or not all(np.isfinite(v).all() for v in spans.values()):
        raise ValueError("nonfinite captured values")
    return allblock, spans, hs


def feature_row(model, loc, *, blocks, hidden_states_check=False):
    """(features float32 [len(blocks), 5, H], allblock float32 [L, 2, H], hidden_states or None) for one located prompt."""
    f, u, n = loc["first_user_token_index"], loc["user_token_index"], loc["token_count"]
    if loc["generation_token_index"] != n - 1 or not f <= u < n - 1:
        raise ValueError("unexpected boundary bookkeeping")
    allblock, spans, hs = forward_all_blocks(model, loc["input_ids"], user=u, first_user=f, span_blocks=blocks,
                                             hidden_states_check=hidden_states_check)
    feats = np.stack([compute_features(spans[b], u - f + 1) for b in blocks])
    return feats, allblock, hs
