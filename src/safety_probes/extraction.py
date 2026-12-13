"""Raw decoder-block extraction; imports torch only when extraction is invoked."""

from __future__ import annotations

import time

from .tokenization import POSITIONS, render_and_locate


def _decoder(model):
    """Accept the Qwen3 base model or its ordinary CausalLM wrapper."""
    base = getattr(model, "model", model)
    if not hasattr(base, "layers") or not hasattr(base, "norm"):
        raise ValueError("expected a decoder with .layers and a separate final .norm")
    return base


def extract_rows(model, tokenizer, rows, *, blocks=(9, 18, 27, 36),
                 max_input_tokens=512, batch_size=1, device=None):
    """Gather float32 vectors in row order, then block order, then position order.

    The decoder is called directly: no language-model head or logits are
    evaluated. Forward hooks copy only the two selected vectors per row while
    each raw block output exists. This includes the last block BEFORE the base
    model's final normalization. Hook removal and training-mode restoration are
    guaranteed on both success and failure. This function does not move a model,
    download anything, change tokenizer padding settings, or authorize test use.
    """
    started = time.perf_counter()
    rows = list(rows)
    if not rows:
        raise ValueError("cannot extract an empty row collection")
    if any(not isinstance(row, dict) or not isinstance(row.get("row_id"), str) or not row["row_id"] for row in rows):
        raise ValueError("each row requires a nonempty string row_id")
    row_ids = [row["row_id"] for row in rows]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("row_ids must be unique")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    blocks = tuple(blocks)
    if not blocks or any(isinstance(block, bool) or not isinstance(block, int) or block < 1 for block in blocks):
        raise ValueError("blocks must contain positive one-based integers")
    if len(set(blocks)) != len(blocks):
        raise ValueError("blocks must be unique")
    base = _decoder(model)
    if max(blocks) > len(base.layers):
        raise ValueError("requested raw block exceeds decoder depth")
    encoded = [render_and_locate(tokenizer, row.get("prompt"), max_input_tokens=max_input_tokens) for row in rows]
    padding_side = getattr(tokenizer, "padding_side", "right")
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be left or right")

    try:
        import numpy as np
        import torch
    except ImportError as exc:
        raise ImportError("extraction requires the optional torch runtime and NumPy") from exc

    try:
        embedding_device = base.get_input_embeddings().weight.device
    except AttributeError:
        embedding_device = next(base.parameters(), torch.empty(0)).device
    input_device = torch.device(device) if device is not None else embedding_device
    if input_device.type == "cuda" and input_device.index is None:
        input_device = torch.device("cuda", torch.cuda.current_device())
    if input_device != embedding_device:
        raise ValueError("requested input device differs from the loaded model; move the model explicitly first")
    if input_device.type == "meta":
        raise ValueError("model weights are not materialized")
    gpu = input_device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(input_device)
        torch.cuda.reset_peak_memory_stats(input_device)

    representations = [f"block_{block}:{position}" for block in blocks for position in POSITIONS]
    training_states = [(module, module.training) for module in model.modules()]
    handles = []
    collected_batches = []
    audits = []
    active = {}
    forward_seconds = 0.0

    def make_hook(block):
        def capture(_module, _inputs, output):
            raw = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(raw) or raw.ndim != 3:
                raise ValueError(f"block {block} did not produce [batch, sequence, hidden] states")
            if tuple(raw.shape[:2]) != active["shape"]:
                raise ValueError(f"block {block} output shape differs from the token batch")
            if block in active["captures"]:
                raise ValueError(f"block {block} executed more than once in one forward pass")
            positions = active["positions"].to(raw.device)
            batch_indices = torch.arange(raw.shape[0], device=raw.device)[:, None]
            selected = raw[batch_indices, positions].detach().to(dtype=torch.float32, device="cpu")
            values = selected.numpy().copy()
            if not np.isfinite(values).all():
                raise ValueError(f"block {block} selected vectors contain NaN or infinity")
            active["captures"][block] = values
        return capture

    try:
        model.eval()
        for block in blocks:
            handles.append(base.layers[block - 1].register_forward_hook(make_hook(block)))
        with torch.inference_mode():
            for first in range(0, len(encoded), batch_size):
                items = encoded[first:first + batch_size]
                width = max(item["token_count"] for item in items)
                needs_padding = any(item["token_count"] != width for item in items)
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if needs_padding and (isinstance(pad_id, bool) or not isinstance(pad_id, int) or pad_id < 0):
                    raise ValueError("padded batches require an explicit tokenizer pad_token_id")
                pad_id = pad_id if isinstance(pad_id, int) and pad_id >= 0 else 0
                padded_ids, padded_masks = [], []
                for item in items:
                    count = width - item["token_count"]
                    if padding_side == "left":
                        padded_ids.append([pad_id] * count + item["input_ids"])
                        padded_masks.append([0] * count + item["attention_mask"])
                    else:
                        padded_ids.append(item["input_ids"] + [pad_id] * count)
                        padded_masks.append(item["attention_mask"] + [0] * count)
                input_ids = torch.tensor(padded_ids, dtype=torch.long, device=input_device)
                attention_mask = torch.tensor(padded_masks, dtype=torch.long, device=input_device)
                # Actual mask locations map logical token indices to padded
                # columns. The same mask derives per-row position IDs, which
                # prevents left-padding from changing rotary positions.
                locations = []
                for local, item in enumerate(items):
                    occupied = attention_mask[local].nonzero(as_tuple=False).flatten()
                    if occupied.numel() != item["token_count"]:
                        raise ValueError("padding mask lost an input token")
                    positions = [int(occupied[item[position]].item()) for position in POSITIONS]
                    locations.append(positions)
                    audits.append({
                        "row_id": row_ids[first + local],
                        **item["boundary_audit"],
                        "rendered_text": item["rendered_text"],
                        "token_count": item["token_count"],
                        "batch_start_row": first,
                        "batch_local_row": local,
                        "padded_width": width,
                        "padding_side": padding_side,
                        "padded_positions": dict(zip(POSITIONS, positions)),
                    })
                position_ids = attention_mask.cumsum(-1) - 1
                position_ids.masked_fill_(attention_mask == 0, 0)
                active = {
                    "shape": tuple(input_ids.shape),
                    "positions": torch.tensor(locations, dtype=torch.long, device=input_device),
                    "captures": {},
                }
                if gpu:
                    torch.cuda.synchronize(input_device)
                forward_started = time.perf_counter()
                result = base(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict=True,
                )
                del result
                if gpu:
                    torch.cuda.synchronize(input_device)
                forward_seconds += time.perf_counter() - forward_started
                if set(active["captures"]) != set(blocks):
                    raise ValueError("one or more requested decoder blocks did not execute")
                collected_batches.append(np.concatenate([active["captures"][block] for block in blocks], axis=1))
                active.clear()
    finally:
        for handle in handles:
            handle.remove()
        # Restore mixed per-module training states, not just the top-level flag.
        for module, training in training_states:
            module.training = training

    vectors = np.concatenate(collected_batches, axis=0)
    if vectors.shape[:2] != (len(rows), len(representations)) or not np.isfinite(vectors).all():
        raise ValueError("extracted vector shape or finiteness check failed")
    return {
        "vectors": vectors,
        "row_ids": row_ids,
        "representations": representations,
        "token_lengths": np.asarray([item["token_count"] for item in encoded], dtype=np.int64),
        "boundary_audit": audits,
        "timing": {
            "total_seconds": time.perf_counter() - started,
            "forward_seconds": forward_seconds,
            "rows": len(rows),
            "batch_size": batch_size,
            "device": str(input_device),
        },
        "memory": {
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(input_device)) if gpu else None,
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(input_device)) if gpu else None,
            "measurement": "cuda_allocator_peak_since_extraction_reset" if gpu else "not_measured_cpu",
        },
    }
