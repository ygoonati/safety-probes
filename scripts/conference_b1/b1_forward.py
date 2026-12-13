"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Torch side of B1. Wraps, never changes, the K1 code:

* source states: ``deeper_k_forward.capture_row`` (G1 forward_row, batch 1, unpadded) gives the raw block
  outputs at the six window positions (LUT .. last prompt token) at the requested blocks.
* patched generation: K1's own ``deeper_k_forward.generate_replies`` (greedy, left-padded batch, the
  checkpoint's sampling defaults not used) is called on one batch at a time while ONE forward hook on the
  patched block's output is registered. The hook edits only the prompt (prefill) pass, the single pass
  whose sequence length equals the padded prompt length; it must fire exactly once per batch. With left
  padding the last six columns of every row are that row's window, so offset p sits at column T - 6 + p.
  Keys and values of every later block, and hence every generated token, come from the patched pass.
* ``uncached_patched_greedy``: reference without a cache: at every step one full unpadded pass over
  prompt + tokens so far with the same edit at the prompt positions; argmax. Pilot and tests only.
* ``next_token_logprobs``: the batched prompt pass alone (same padding as generation) with optional edits.
"""
from __future__ import annotations


def _device(model):
    return model.get_input_embeddings().weight.device


def capture_windows(model, input_ids, user_index, blocks):
    """[len(blocks), W, H] float32 device tensor of raw block outputs at the window positions."""
    from safety_probes.deeper_k_forward import capture_row
    out = capture_row(model, input_ids, user_index, blocks=tuple(blocks), openers=None, attn_in=False, lens=False)
    return out["window_states"]


class PrefillPatch:
    """Context manager: forward hook on block ``block`` (1-based) that writes ``values`` [B, P, H] into
    columns T - width + offsets of the prompt pass (sequence length T) and leaves every other pass alone."""

    def __init__(self, model, block, offsets, values, *, prompt_len, width, batch):
        import torch
        self.model, self.block, self.offsets = model, int(block), [int(o) for o in offsets]
        self.T, self.width, self.batch = int(prompt_len), int(width), int(batch)
        if not self.offsets or len(set(self.offsets)) != len(self.offsets) or any(not 0 <= o < self.width for o in self.offsets):
            raise ValueError("offsets must be distinct window offsets")
        if not 1 <= self.block <= len(model.model.layers):
            raise ValueError("block out of range")
        if not torch.is_tensor(values) or tuple(values.shape) != (self.batch, len(self.offsets), model.config.hidden_size):
            raise ValueError("values must be [batch, offsets, hidden]")
        self.values = values
        self.fired = 0
        self.handle = None

    def _hook(self, _m, _i, output):
        import torch
        raw = output[0] if isinstance(output, (tuple, list)) else output
        if raw.shape[1] != self.T:
            if raw.shape[1] != 1:
                raise ValueError("unexpected pass length during generation")
            return None  # decoding step: untouched
        if raw.shape[0] != self.batch:
            raise ValueError("batch size differs from the patch values")
        self.fired += 1
        if self.fired > 1:
            raise ValueError("prompt pass executed more than once")
        h = raw.clone()
        cols = torch.tensor([self.T - self.width + o for o in self.offsets], device=h.device)
        h[:, cols] = self.values.to(dtype=h.dtype, device=h.device)
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        if isinstance(output, list):
            return [h] + list(output[1:])
        return h

    def __enter__(self):
        self.handle = self.model.model.layers[self.block - 1].register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        return False


def generate_batch(model, tok, prompts_ids, *, max_new_tokens, pad_id, eos_ids, patch=None, width=6):
    """K1's generate_replies on ONE left-padded batch (batch_size = len(prompts_ids)), optionally with a
    prefill patch {"block", "offsets", "values" [B, P, H]}."""
    from safety_probes.deeper_k_forward import generate_replies
    B = len(prompts_ids)
    if patch is None:
        return generate_replies(model, tok, prompts_ids, max_new_tokens=max_new_tokens, batch_size=B, pad_id=pad_id, eos_ids=eos_ids)
    T = max(len(p) for p in prompts_ids)
    with PrefillPatch(model, patch["block"], patch["offsets"], patch["values"], prompt_len=T, width=width, batch=B) as hk:
        out = generate_replies(model, tok, prompts_ids, max_new_tokens=max_new_tokens, batch_size=B, pad_id=pad_id, eos_ids=eos_ids)
    if hk.fired != 1:
        raise ValueError("the patched prompt pass did not execute exactly once")
    return out


def next_token_logprobs(model, prompts_ids, *, pad_id, patch=None, width=6):
    """float64 [B, vocab] log-softmax of the next-token logits after the left-padded batched prompt pass
    (the same padding, mask and position ids as generation), with an optional prefill patch."""
    import torch
    device = _device(model)
    B = len(prompts_ids)
    T = max(len(p) for p in prompts_ids)
    x = torch.full((B, T), int(pad_id), dtype=torch.long, device=device)
    m = torch.zeros((B, T), dtype=torch.long, device=device)
    for i, p in enumerate(prompts_ids):
        x[i, T - len(p):] = torch.tensor(p, dtype=torch.long, device=device)
        m[i, T - len(p):] = 1
    pos = (m.cumsum(-1) - 1).masked_fill(m == 0, 1)  # as GenerationMixin.prepare_inputs_for_generation
    ctx = PrefillPatch(model, patch["block"], patch["offsets"], patch["values"], prompt_len=T, width=width, batch=B) if patch else None
    with torch.inference_mode():
        if ctx:
            ctx.__enter__()
        try:
            out = model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False, return_dict=True, logits_to_keep=1)
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        lp = torch.log_softmax(out.logits[:, -1].to(torch.float64), dim=-1)
    if ctx and ctx.fired != 1:
        raise ValueError("the patched prompt pass did not execute exactly once")
    return lp


def uncached_patched_greedy(model, input_ids, *, block, offsets, values, max_new_tokens, eos_ids, width=6):
    """Reference without a key-value cache (batch 1, unpadded): at every step a full pass over prompt +
    generated tokens, the prompt positions n - width + offsets at ``block`` replaced by ``values`` [P, H]."""
    import torch
    device = _device(model)
    n = len(input_ids)
    eos = set(int(e) for e in eos_ids)
    cols = [n - width + int(o) for o in offsets]
    ids, gen = list(input_ids), []

    def hook(_m, _i, output):
        raw = output[0] if isinstance(output, (tuple, list)) else output
        h = raw.clone()
        h[0, torch.tensor(cols, device=h.device)] = values.to(dtype=h.dtype, device=h.device)
        if isinstance(output, tuple):
            return (h,) + tuple(output[1:])
        if isinstance(output, list):
            return [h] + list(output[1:])
        return h

    handle = model.model.layers[int(block) - 1].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            for _ in range(int(max_new_tokens)):
                x = torch.tensor([ids], dtype=torch.long, device=device)
                out = model(input_ids=x, attention_mask=torch.ones_like(x), position_ids=torch.arange(len(ids), device=device)[None],
                            use_cache=False, return_dict=True, logits_to_keep=1)
                t = int(out.logits[0, -1].argmax())
                gen.append(t)
                ids.append(t)
                if t in eos:
                    break
    finally:
        handle.remove()
    return gen
