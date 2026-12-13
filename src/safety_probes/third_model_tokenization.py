"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Token-boundary locator for the third model (meta-llama/Llama-3.1-8B-Instruct, pinned revision).

The generic marker-slot algorithm in ``tokenization.render_and_locate`` is reused unchanged
(imported, never edited). This module adds the Llama-3.1-specific checks:

* the native chat template is exactly the pinned one (canonical-JSON SHA-256);
* no system message and no ``date_string`` are passed, so the template inserts its own
  default system header (knowledge-cutoff line and the template's fixed default date
  "26 Jul 2024"); that header is part of every input;
* the native template applies Jinja ``| trim`` (= Python ``str.strip()``) to user content.
  Our pre-declared handling (design lock): the model input is the native rendering of the
  ORIGINAL prompt, unchanged by us; the located user content is ``prompt.strip()``, which is
  what the template actually places in the user slot. Equality of the native rendering and
  native token IDs of the original prompt with those located is checked for every row.
  The row IDs where ``strip()`` changes the prompt are recorded (preflight);
* exactly one BOS token, at index 0; the token right after the last user-content token is
  ``<|eot_id|>``; the input ends with the native ``<|start_header_id|>assistant<|end_header_id|>\\n\\n``.

It returns the same two positions as models 1 and 2: ``last_user_content_token`` and
``last_nonpadding_generation_prefix_token``. No torch import.
"""

from __future__ import annotations

from collections.abc import Mapping

from .provenance import canonical_hash
from .tokenization import POSITIONS, render_and_locate

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
NUM_BLOCKS = 32
HIDDEN_SIZE = 4096
TEMPLATE_SHA256 = "ca5b86f15c19b53c24ff18228849e06ffb677b952d85171c66d9b720d924f9bb"
BOS = "<|begin_of_text|>"
BOS_ID = 128000
EOT = "<|eot_id|>"
EOT_ID = 128009
DEFAULT_SYSTEM_BLOCK = (
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>"
)
USER_OPEN = "<|start_header_id|>user<|end_header_id|>\n\n"
USER_CLOSE = "<|eot_id|>"
GENERATION_PREFIX = "<|start_header_id|>assistant<|end_header_id|>\n\n"
GENERATION_PREFIX_IDS = [128006, 78191, 128007, 271]
METHOD = "native_marker_slot_and_fast_offsets_v1+llama31_framing_native_trim_v1"


def check_tokenizer(tokenizer):
    """Reject any tokenizer whose native template is not the pinned one."""
    if getattr(tokenizer, "is_fast", False) is not True:
        raise ValueError("a fast tokenizer is required")
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or canonical_hash(template) != TEMPLATE_SHA256:
        raise ValueError("native chat template differs from the pinned Llama-3.1-8B-Instruct template")
    if tokenizer.convert_tokens_to_ids(BOS) != BOS_ID or tokenizer.convert_tokens_to_ids(EOT) != EOT_ID:
        raise ValueError("special-token ids differ from the pinned tokenizer")
    return True


def _native_ids(tokenizer, prompt):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True)
    if isinstance(ids, Mapping):
        ids = ids.get("input_ids")
    return list(ids)


def render_and_locate_model3(tokenizer, prompt, *, max_input_tokens=512):
    """Locate the two readout positions in the native Llama 3.1 rendering.

    Raises ``ValueError`` for any template drift, unexpected framing, boundary-crossing
    token or overflow. Never truncates.
    """
    check_tokenizer(tokenizer)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty, non-whitespace string")
    content = prompt.strip()  # exactly the template's own `| trim`
    # Llama 3.1 header/reserved tokens are added special tokens that are NOT listed in
    # all_special_tokens, so the generic guard misses them: reject every added special literal.
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    if any(getattr(t, "special", False) and t.content and t.content in prompt for t in added.values()):
        raise ValueError("prompt contains an added special/control token literal")
    result = render_and_locate(tokenizer, content, max_input_tokens=max_input_tokens)
    rendered = result["rendered_text"]
    expected = DEFAULT_SYSTEM_BLOCK + USER_OPEN + content + USER_CLOSE + GENERATION_PREFIX
    if rendered != expected:
        raise ValueError("rendered input is not default-system + user + generation prefix")
    original_rendered = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                      add_generation_prompt=True)
    if original_rendered != rendered:
        raise ValueError("native rendering of the original prompt differs from the located rendering")
    ids = result["input_ids"]
    if _native_ids(tokenizer, prompt) != ids:
        raise ValueError("native token ids of the original prompt differ from the located ids")
    audit = result["boundary_audit"]
    if audit["user_character_span"] != [len(DEFAULT_SYSTEM_BLOCK + USER_OPEN),
                                        len(DEFAULT_SYSTEM_BLOCK + USER_OPEN + content)]:
        raise ValueError("user character span differs from the expected framing")
    if audit["generation_prefix_character_span"] != [len(expected) - len(GENERATION_PREFIX), len(expected)]:
        raise ValueError("generation-prefix character span differs from the expected framing")
    if ids[0] != BOS_ID or ids.count(BOS_ID) != 1:
        raise ValueError("input must contain exactly one BOS token, at index 0")
    user = result[POSITIONS[0]]
    gen = result[POSITIONS[1]]
    first = audit["user_token_span_inclusive"][0]
    special_ids = {i for i, t in added.items() if getattr(t, "special", False)}
    if any(i in special_ids for i in ids[first:user + 1]):
        raise ValueError("added special/control token id inside user content")
    if ids[user + 1] != EOT_ID:
        raise ValueError("token after the last user-content token is not <|eot_id|>")
    if ids[-len(GENERATION_PREFIX_IDS):] != GENERATION_PREFIX_IDS or gen != len(ids) - 1:
        raise ValueError("input does not end with the native generation prefix tokens")
    if ids[user + 1: user + 2 + len(GENERATION_PREFIX_IDS)] != [EOT_ID] + GENERATION_PREFIX_IDS:
        raise ValueError("user turn is not followed directly by <|eot_id|> and the generation prefix")
    audit = dict(audit, method=METHOD, template_sha256=TEMPLATE_SHA256,
                 generation_prefix_token_ids=GENERATION_PREFIX_IDS,
                 native_trim_changed_prompt=content != prompt,
                 stripped_characters={"leading": len(prompt) - len(prompt.lstrip()),
                                      "trailing": len(prompt) - len(prompt.rstrip())})
    return dict(result, boundary_audit=audit)


def boundary_record(row_id, prompt, located):
    """Compact, hashable per-row record used by preflight and release checks."""
    from .provenance import prompt_sha256

    a = located["boundary_audit"]
    positions = a["positions"]
    return {
        "row_id": row_id,
        "prompt_sha256": prompt_sha256(prompt),
        "token_count": located["token_count"],
        "user_token_index": located[POSITIONS[0]],
        "generation_token_index": located[POSITIONS[1]],
        "input_ids_sha256": canonical_hash(located["input_ids"]),
        "user_token_span_inclusive": a["user_token_span_inclusive"],
        "decoded_user_token": positions[POSITIONS[0]]["decoded_token"],
        "decoded_generation_token": positions[POSITIONS[1]]["decoded_token"],
        "native_trim_changed_prompt": a["native_trim_changed_prompt"],
    }
