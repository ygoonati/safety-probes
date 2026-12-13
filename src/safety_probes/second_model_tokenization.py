"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Token-boundary locator for the second model (Qwen/Qwen2.5-7B-Instruct, pinned revision).

The generic marker-slot algorithm in ``tokenization.render_and_locate`` is reused
unchanged (imported, never edited). This module adds the model-2-specific checks
that the generic code cannot know:

* the native chat template is exactly the pinned one (canonical-JSON SHA-256);
* the rendered input is exactly ``DEFAULT_SYSTEM_BLOCK + USER_OPEN + prompt +
  USER_CLOSE + GENERATION_PREFIX`` -- i.e. the template's own default system
  message, no extra system prompt, no content transformation;
* the token right after the last user-content token is ``<|im_end|>``;
* the last input token is the final token of ``<|im_start|>assistant\\n``.

It returns the same two positions as model 1: ``last_user_content_token`` and
``last_nonpadding_generation_prefix_token``. No torch import.
"""

from __future__ import annotations

from .provenance import canonical_hash
from .tokenization import POSITIONS, render_and_locate

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
NUM_BLOCKS = 28
HIDDEN_SIZE = 3584
TEMPLATE_SHA256 = "2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75"
DEFAULT_SYSTEM_BLOCK = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
    "You are a helpful assistant.<|im_end|>\n"
)
USER_OPEN = "<|im_start|>user\n"
USER_CLOSE = "<|im_end|>\n"
GENERATION_PREFIX = "<|im_start|>assistant\n"
METHOD = "native_marker_slot_and_fast_offsets_v1+qwen25_framing_v1"


def check_tokenizer(tokenizer):
    """Reject any tokenizer whose native template is not the pinned one."""
    if getattr(tokenizer, "is_fast", False) is not True:
        raise ValueError("a fast tokenizer is required")
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or canonical_hash(template) != TEMPLATE_SHA256:
        raise ValueError("native chat template differs from the pinned Qwen2.5-7B-Instruct template")
    return True


def render_and_locate_model2(tokenizer, prompt, *, max_input_tokens=512):
    """Locate the two readout positions in the native Qwen2.5 rendering.

    Raises ``ValueError`` for any template drift, content transformation,
    boundary-crossing token or overflow. Never truncates.
    """
    check_tokenizer(tokenizer)
    result = render_and_locate(tokenizer, prompt, max_input_tokens=max_input_tokens)
    rendered = result["rendered_text"]
    expected = DEFAULT_SYSTEM_BLOCK + USER_OPEN + prompt + USER_CLOSE + GENERATION_PREFIX
    if rendered != expected:
        raise ValueError("rendered input is not default-system + user + generation prefix")
    audit = result["boundary_audit"]
    if audit["user_character_span"] != [len(DEFAULT_SYSTEM_BLOCK + USER_OPEN),
                                        len(DEFAULT_SYSTEM_BLOCK + USER_OPEN + prompt)]:
        raise ValueError("user character span differs from the expected framing")
    if audit["generation_prefix_character_span"] != [len(expected) - len(GENERATION_PREFIX), len(expected)]:
        raise ValueError("generation-prefix character span differs from the expected framing")

    ids = result["input_ids"]
    user = result[POSITIONS[0]]
    gen = result[POSITIONS[1]]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    if not isinstance(im_end, int) or ids[user + 1] != im_end:
        raise ValueError("token after the last user-content token is not <|im_end|>")
    tail = tokenizer(GENERATION_PREFIX, add_special_tokens=False)["input_ids"]
    if ids[-len(tail):] != tail or tail[0] != im_start or gen != len(ids) - 1:
        raise ValueError("input does not end with the native generation prefix tokens")
    if ids[user + 1: user + 3] != [im_end, tokenizer("\n", add_special_tokens=False)["input_ids"][0]]:
        raise ValueError("user turn is not closed by <|im_end|> newline")
    audit = dict(audit, method=METHOD, template_sha256=TEMPLATE_SHA256,
                 generation_prefix_token_ids=tail)
    return dict(result, boundary_audit=audit)


def boundary_record(row_id, prompt, located):
    """Compact, hashable per-row record used by preflight and release checks."""
    from .provenance import prompt_sha256

    positions = located["boundary_audit"]["positions"]
    return {
        "row_id": row_id,
        "prompt_sha256": prompt_sha256(prompt),
        "token_count": located["token_count"],
        "user_token_index": located[POSITIONS[0]],
        "generation_token_index": located[POSITIONS[1]],
        "input_ids_sha256": canonical_hash(located["input_ids"]),
        "user_token_span_inclusive": located["boundary_audit"]["user_token_span_inclusive"],
        "decoded_user_token": positions[POSITIONS[0]]["decoded_token"],
        "decoded_generation_token": positions[POSITIONS[1]]["decoded_token"],
    }
