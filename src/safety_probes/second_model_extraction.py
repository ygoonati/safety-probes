"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Thin model-2 variant of ``extraction.extract_rows`` (imported and reused, never edited):
validates every prompt with the Qwen2.5 locator first, then gathers all 28 raw block
outputs at both positions, then checks that the generic extractor used exactly the
positions the model-2 locator found. Also a loader mirroring ``cli.load_model`` with the
model-1 precision policy (BF16 load, FP32 execution, math SDPA, highest matmul precision).
"""

from __future__ import annotations

from .extraction import extract_rows
from .second_model_tokenization import (
    HIDDEN_SIZE, MODEL_ID, NUM_BLOCKS, REVISION, check_tokenizer, render_and_locate_model2,
)
from .tokenization import POSITIONS

ALL_BLOCKS = tuple(range(1, NUM_BLOCKS + 1))
RUNTIME_PROTOCOL = {"model": {"dtype": "float32", "runtime": {
    "weight_load_dtype": "bfloat16", "attention_implementation": "sdpa",
    "sdpa_backend": "math", "float32_matmul_precision": "highest"}}}


def representations(blocks=ALL_BLOCKS):
    return [f"block_{b}:{p}" for b in blocks for p in POSITIONS]


def load_model2(cache_dir, *, device="cuda"):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=cache_dir, use_fast=True,
                                              trust_remote_code=False, token=False, local_files_only=True)
    check_tokenizer(tokenizer)
    model = AutoModel.from_pretrained(MODEL_ID, revision=REVISION, cache_dir=cache_dir, torch_dtype=torch.bfloat16,
                                      trust_remote_code=False, attn_implementation="sdpa", token=False,
                                      local_files_only=True)
    if model.config.hidden_size != HIDDEN_SIZE or model.config.num_hidden_layers != NUM_BLOCKS:
        raise ValueError("loaded checkpoint architecture differs from the design lock")
    if len(model.layers) != NUM_BLOCKS or not hasattr(model, "norm"):
        raise ValueError("expected Qwen2Model with .layers and .norm")
    model.eval().requires_grad_(False)
    model.to(device)
    model.to(dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("model is not float32 after upcast")
    return model, tokenizer


def extract_rows_model2(model, tokenizer, rows, *, max_input_tokens, batch_size=1, device="cuda",
                        blocks=ALL_BLOCKS):
    rows = list(rows)
    located = [render_and_locate_model2(tokenizer, row["prompt"], max_input_tokens=max_input_tokens) for row in rows]
    output = extract_rows(model, tokenizer, rows, blocks=tuple(blocks), max_input_tokens=max_input_tokens,
                          batch_size=batch_size, device=device)
    if output["representations"] != representations(blocks):
        raise ValueError("representation order differs")
    for loc, audit in zip(located, output["boundary_audit"], strict=True):
        if (audit["token_count"] != loc["token_count"]
                or audit["positions"][POSITIONS[0]]["token_index"] != loc[POSITIONS[0]]
                or audit["positions"][POSITIONS[1]]["token_index"] != loc[POSITIONS[1]]):
            raise ValueError(f"generic extractor positions differ from model-2 locator: {audit['row_id']}")
    output["model2_located"] = located
    return output
