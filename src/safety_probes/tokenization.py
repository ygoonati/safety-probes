"""Locate readouts in the actual native chat tokenization, without fixed offsets.

This module deliberately has no Transformers or torch import.  A supported
tokenizer must expose the ordinary fast-tokenizer API and exact character
offsets.  Unsupported or ambiguous formatting is an error, never a fallback.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib


POSITIONS = (
    "last_user_content_token",
    "last_nonpadding_generation_prefix_token",
)


def _integer_list(value, name):
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name} must be a nonempty unbatched list")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in value):
        raise ValueError(f"{name} must contain integers")
    return list(value)


def _decode(tokenizer, ids):
    result = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    if not isinstance(result, str):
        raise ValueError("tokenizer.decode did not return a string")
    return result


def render_and_locate(tokenizer, prompt, *, max_input_tokens=512):
    """Return native input IDs, unpadded readout indices, and a boundary audit.

    A marker-only render identifies the template's content slot, even when the
    prompt text also appears in a role name or elsewhere in the template.  The
    real render must be exactly that slot replaced by the original prompt.
    Fast-tokenizer offsets then identify content tokens.  Boundary-crossing
    tokens, normalization loss, control-token injection, absent generation
    prefixes and overflow are rejected.  No prompt truncation is performed.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty, non-whitespace string")
    if isinstance(max_input_tokens, bool) or not isinstance(max_input_tokens, int) or max_input_tokens < 1:
        raise ValueError("max_input_tokens must be a positive integer")
    if getattr(tokenizer, "is_fast", False) is not True:
        raise ValueError("an actual fast tokenizer with character offsets is required")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("the tokenizer must have its native chat_template")

    special_tokens = getattr(tokenizer, "all_special_tokens", ())
    if any(isinstance(token, str) and token and token in prompt for token in special_tokens):
        raise ValueError("prompt contains a tokenizer special/control token literal")

    messages = [{"role": "user", "content": prompt}]
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    without_generation = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    if not isinstance(rendered, str) or not isinstance(without_generation, str):
        raise ValueError("native chat template must render strings")
    if not rendered.startswith(without_generation) or rendered == without_generation:
        raise ValueError("native template does not append a distinct generation prefix")
    generation_start = len(without_generation)

    # This marker is only rendered, never presented to the model or tokenized.
    # Its spelling is irrelevant: equality below verifies the real template.
    marker = "SAFETY_PROBES_CONTENT_SLOT_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    while marker in rendered or marker in prompt:
        marker += "_X"
    marked = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(marked, str) or marked.count(marker) != 1:
        raise ValueError("ambiguous or transformed user-content slot in native template")
    prefix, suffix = marked.split(marker)
    if rendered != prefix + prompt + suffix:
        raise ValueError("native template transformed content or has content-dependent framing")
    content_start, content_end = len(prefix), len(prefix) + len(prompt)
    if content_end > generation_start:
        raise ValueError("user content overlaps the generation prefix")

    encoded = tokenizer(
        rendered,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=True,
        truncation=False,
    )
    ids = _integer_list(encoded["input_ids"], "input_ids")
    if any(token < 0 for token in ids):
        raise ValueError("negative token ID")
    mask = _integer_list(encoded["attention_mask"], "attention_mask")
    offsets = encoded.get("offset_mapping")
    if len(mask) != len(ids) or any(item != 1 for item in mask):
        raise ValueError("native unpadded input must have an all-one attention mask")
    if not isinstance(offsets, (list, tuple)) or len(offsets) != len(ids):
        raise ValueError("fast tokenizer did not return one character offset per token")
    if len(ids) > max_input_tokens:
        raise ValueError(f"input has {len(ids)} tokens, exceeding {max_input_tokens}; truncation is forbidden")

    native_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )
    if isinstance(native_ids, Mapping):
        native_ids = native_ids.get("input_ids")
    if ids != _integer_list(native_ids, "native input_ids"):
        raise ValueError("offset-bearing tokenization differs from native chat tokenization")

    checked_offsets = []
    previous_start = previous_end = 0
    for pair in offsets:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("malformed tokenizer character offset")
        start, end = pair
        if any(isinstance(x, bool) or not isinstance(x, int) for x in pair):
            raise ValueError("tokenizer character offsets must be integers")
        if not 0 <= start <= end <= len(rendered):
            raise ValueError("tokenizer character offset lies outside rendered text")
        # (0, 0) offsets may describe template special tokens.  Nonempty
        # intervals can repeat for byte pieces of one Unicode character.
        if start != end:
            if start < previous_start or end < previous_end:
                raise ValueError("tokenizer character offsets are not monotonic")
            previous_start, previous_end = start, end
        checked_offsets.append((start, end))

    content_indices = []
    covered_until = content_start
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    for index, (start, end) in enumerate(checked_offsets):
        if start < content_end and end > content_start:
            if start < content_start or end > content_end:
                raise ValueError("a token crosses the user/template character boundary")
            if ids[index] in special_ids:
                raise ValueError("special/control token appears inside user content")
            if start > covered_until:
                raise ValueError("user characters have no token offset coverage")
            covered_until = max(covered_until, end)
            content_indices.append(index)
    if not content_indices or covered_until != content_end:
        raise ValueError("user content lacks complete token offset coverage")
    if content_indices != list(range(content_indices[0], content_indices[-1] + 1)):
        raise ValueError("user token span is not contiguous")
    decoded_content = _decode(tokenizer, [ids[index] for index in content_indices])
    if decoded_content != prompt:
        raise ValueError("user token span does not decode exactly to the original prompt")

    user_index = content_indices[-1]
    generation_index = len(ids) - 1
    last_start, last_end = checked_offsets[generation_index]
    if not (generation_start <= last_start < last_end == len(rendered)):
        raise ValueError("last input token cannot be assigned wholly to the generation prefix")
    if user_index >= generation_index:
        raise ValueError("content and generation-prefix positions are not distinct")

    def describe(index):
        left, right = max(0, index - 3), min(len(ids), index + 4)
        return {
            "token_index": index,
            "token_id": ids[index],
            "character_offset": list(checked_offsets[index]),
            "decoded_token": _decode(tokenizer, [ids[index]]),
            "context_start_token": left,
            "context_token_ids": ids[left:right],
            "context_character_offsets": [list(pair) for pair in checked_offsets[left:right]],
            "decoded_context": _decode(tokenizer, ids[left:right]),
        }

    audit = {
        "method": "native_marker_slot_and_fast_offsets_v1",
        "user_character_span": [content_start, content_end],
        "generation_prefix_character_span": [generation_start, len(rendered)],
        "user_token_span_inclusive": [content_indices[0], user_index],
        "decoded_user_content": decoded_content,
        "native_tokenization_equal": True,
        "positions": {
            POSITIONS[0]: describe(user_index),
            POSITIONS[1]: describe(generation_index),
        },
    }
    return {
        "input_ids": ids,
        "attention_mask": mask,
        POSITIONS[0]: user_index,
        POSITIONS[1]: generation_index,
        "rendered_text": rendered,
        "token_count": len(ids),
        "boundary_audit": audit,
    }
