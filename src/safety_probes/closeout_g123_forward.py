"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

One teacher-forced forward pass per (prompt, context), with the model-1 precision policy (BF16
load, FP32 execution, math SDPA, highest matmul precision; applied by the caller through
``runtime.extraction_runtime``), batch size 1, no padding:

1. the prompt pass runs the CausalLM with ``use_cache=True``; forward hooks on the raw decoder
   blocks copy the vectors at the requested token positions (G3) and, optionally, every position
   from the first user-content token to the end of the prompt at one block (G2); the language-model
   head is evaluated at the last prompt position only;
2. the continuation pass reuses that cache (repeated to one row per multi-token opener) and feeds
   each opener's tokens except its last, so that the log-probability of every opener token given
   the prompt and the preceding opener tokens is read from the next-token distributions (G1).

There is no sampling, no ``generate`` call and no reply text. ``full_sequence_logprob`` is the
uncached reference used by the pilot and the unit tests to check (2).
"""

from __future__ import annotations

import time

from .tokenization import POSITIONS
from .closeout_g123 import MODELS, check_tokenizer

RUNTIME_PROTOCOL = {"model": {"dtype": "float32", "runtime": {
    "weight_load_dtype": "bfloat16", "attention_implementation": "sdpa",
    "sdpa_backend": "math", "float32_matmul_precision": "highest"}}}


def load_causal_lm(model_key, cache_dir, *, device="cuda"):
    """Offline load of the pinned checkpoint with its language-model head (same policy as before)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    m = MODELS[model_key]
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache_dir, use_fast=True,
                                              trust_remote_code=False, token=False, local_files_only=True)
    check_tokenizer(tokenizer, model_key)
    model = AutoModelForCausalLM.from_pretrained(m["id"], revision=m["revision"], cache_dir=cache_dir,
                                                 torch_dtype=torch.bfloat16, trust_remote_code=False,
                                                 attn_implementation="sdpa", token=False, local_files_only=True)
    cfg = model.config
    if cfg.hidden_size != m["hidden_size"] or cfg.num_hidden_layers != m["num_blocks"]:
        raise ValueError("loaded checkpoint architecture differs from the design lock")
    if len(model.model.layers) != m["num_blocks"] or not hasattr(model.model, "norm"):
        raise ValueError("expected a decoder with .model.layers and .model.norm")
    model.eval().requires_grad_(False)
    model.to(device)
    model.to(dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("model is not float32 after upcast")
    return model, tokenizer


def _device(model):
    return model.get_input_embeddings().weight.device


def forward_row(model, input_ids, *, blocks, positions, span_block=None, span_start=None, openers=None):
    """Hidden vectors at ``positions`` for each of ``blocks`` and teacher-forced opener log-probs.

    Returns ``vectors`` float32 [len(blocks) * len(positions), hidden] in block-then-position order,
    ``span`` float32 [n - span_start, hidden] at ``span_block`` (or None), and, if ``openers`` (a list
    of token-id lists) is given, ``opener_logprobs`` float64 [len(openers)] and the per-token values.
    """
    import numpy as np
    import torch

    base = model.model
    ids = list(input_ids)
    n = len(ids)
    blocks = tuple(blocks)
    positions = [int(p) for p in positions]
    if any(not 0 <= p < n for p in positions):
        raise ValueError("position outside the input")
    if span_block is not None and (span_block not in blocks or not 0 <= span_start < n):
        raise ValueError("span block must be captured and span_start inside the input")
    device = _device(model)
    caps = {}

    def make_hook(block):
        def capture(_module, _inputs, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(raw) or raw.ndim != 3 or tuple(raw.shape[:2]) != (1, n):
                raise ValueError(f"block {block} output shape differs from the token input")
            if block in caps:
                raise ValueError(f"block {block} executed more than once")
            sel = raw[0, torch.tensor(positions, device=raw.device)].detach().to(dtype=torch.float32, device="cpu")
            caps[block] = sel.numpy().copy()
            if block == span_block:
                caps["span"] = raw[0, span_start:].detach().to(dtype=torch.float32, device="cpu").numpy().copy()
        return capture

    handles = []
    timing = {}
    try:
        for b in blocks:
            handles.append(base.layers[b - 1].register_forward_hook(make_hook(b)))
        with torch.inference_mode():
            x = torch.tensor([ids], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            out = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(n, device=device)[None],
                        use_cache=bool(openers), return_dict=True, logits_to_keep=1)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timing["prompt_seconds"] = time.perf_counter() - t0
    finally:
        for h in handles:
            h.remove()
    if set(k for k in caps if k != "span") != set(blocks):
        raise ValueError("one or more requested blocks did not execute")
    vectors = np.concatenate([caps[b] for b in blocks], axis=0)
    if not np.isfinite(vectors).all() or ("span" in caps and not np.isfinite(caps["span"]).all()):
        raise ValueError("nonfinite captured values")
    result = {"vectors": vectors, "span": caps.get("span"), "timing": timing}
    if not openers:
        return result
    first_lp = torch.log_softmax(out.logits[0, -1].to(torch.float64), dim=-1)
    per_token = [[float(first_lp[o[0]].item())] for o in openers]
    multi = [i for i, o in enumerate(openers) if len(o) > 1]
    if multi:
        cache = out.past_key_values
        width = max(len(openers[i]) for i in multi) - 1
        rows = []
        for i in multi:
            feed = list(openers[i][:-1])
            rows.append(feed + [feed[-1]] * (width - len(feed)))  # right fill: never read, after real tokens
        with torch.inference_mode():
            cache.batch_repeat_interleave(len(multi))
            y = torch.tensor(rows, dtype=torch.long, device=device)
            t0 = time.perf_counter()
            out2 = model(input_ids=y, attention_mask=torch.ones((len(multi), n + width), dtype=torch.long, device=device),
                         position_ids=(n + torch.arange(width, device=device))[None].expand(len(multi), -1),
                         past_key_values=cache, use_cache=True, return_dict=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timing["opener_seconds"] = time.perf_counter() - t0
            lp2 = torch.log_softmax(out2.logits.to(torch.float64), dim=-1)
        for r, i in enumerate(multi):
            o = openers[i]
            for j in range(1, len(o)):
                per_token[i].append(float(lp2[r, j - 1, o[j]].item()))
        del cache, out2
    del out
    lps = np.asarray([sum(v) for v in per_token], dtype=np.float64)
    if not np.isfinite(lps).all():
        raise ValueError("nonfinite opener log-probability")
    result.update(opener_logprobs=lps, opener_token_logprobs=per_token)
    return result


def full_sequence_logprob(model, input_ids, opener):
    """Uncached reference: one forward over prompt + opener tokens; sum of opener token log-probs."""
    import torch

    device = _device(model)
    ids = list(input_ids) + list(opener)
    n = len(input_ids)
    with torch.inference_mode():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(len(ids), device=device)[None],
                    use_cache=False, return_dict=True)
        lp = torch.log_softmax(out.logits[0].to(torch.float64), dim=-1)
    return float(sum(lp[n - 1 + j, t].item() for j, t in enumerate(opener)))


def representations(blocks):
    return [f"block_{b}:{p}" for b in blocks for p in POSITIONS]
