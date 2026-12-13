"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Token-boundary locator for the two X1 models. No torch import.

Same conventions as every earlier track (safety_probes.tokenization.render_and_locate, read and copied here,
not edited): the native chat template renders one user message with add_generation_prompt=True, no system message
added, no truncation; fast-tokenizer character offsets identify the user-content tokens; boundary-crossing tokens,
control-token literals, incomplete coverage and overflow are errors, never fallbacks.

Why a copy and not the generic function: Phi-4-mini's template appends the EOS token when add_generation_prompt is
False, so the generic check "the rendering without the generation prompt is a prefix of the rendering with it" does
not hold for it. Here each model's framing is fixed instead (common.MODELS prefix/suffix) and checked exactly:
rendered == prefix + prompt + suffix, tokens before the content == tokenization of the prefix, tokens after the
content == tokenization of the suffix, and the token right after the content is the turn-close token.

Granite 3.3's default system message contains strftime_now('%B %d, %Y'); the template is rendered with
strftime_now bound to the fixed date common.GRANITE_FIXED_DATE (pre-declared in the design lock), so every row,
stage and job sees the same input. Phi-4-mini's template has no date.
"""
from __future__ import annotations

from collections.abc import Mapping

import common as c


def template_kwargs(key):
    m = c.MODELS[key]
    if m["fixed_date"] is None:
        return {}
    fixed = m["fixed_date"]

    def strftime_now(fmt):
        if fmt != "%B %d, %Y":
            raise ValueError("unexpected date format in the chat template")
        return fixed
    return {"strftime_now": strftime_now}


def _ids(value):
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    value = list(value)
    if not value or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in value):
        raise ValueError("token ids must be a nonempty list of nonnegative integers")
    return value


def check_tokenizer(tokenizer, key):
    m = c.MODELS[key]
    if getattr(tokenizer, "is_fast", False) is not True:
        raise ValueError("a fast tokenizer is required")
    template = getattr(tokenizer, "chat_template", None)
    if not isinstance(template, str) or c.canonical_hash(template) != m["template_sha256"]:
        raise ValueError(f"native chat template differs from the pinned {m['id']} template")
    close = tokenizer.convert_tokens_to_ids(m["close_token"])
    if not isinstance(close, int) or close < 0 or tokenizer.convert_ids_to_tokens(close) != m["close_token"]:
        raise ValueError("close token missing")
    return True


def render(tokenizer, key, prompt, tokenize):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=tokenize, add_generation_prompt=True,
                                         **template_kwargs(key))


def locate(tokenizer, key, prompt, *, max_input_tokens=c.MAX_TOKENS):
    m = c.MODELS[key]
    check_tokenizer(tokenizer, key)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a nonempty, non-whitespace string")
    added = getattr(tokenizer, "added_tokens_decoder", {}) or {}
    literals = {t.content for t in added.values() if t.content} | {t for t in getattr(tokenizer, "all_special_tokens", ()) if t}
    if any(s in prompt for s in literals):
        raise ValueError("prompt contains an added/special token literal")
    rendered = render(tokenizer, key, prompt, False)
    prefix, suffix = m["prefix"], m["suffix"]
    if rendered != prefix + prompt + suffix:
        raise ValueError("rendered input differs from the fixed framing")
    content_start, content_end = len(prefix), len(prefix) + len(prompt)
    gen_start = len(rendered) - len(m["generation_prefix"])
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, return_attention_mask=True, truncation=False)
    ids = _ids(enc["input_ids"])
    if any(x != 1 for x in enc["attention_mask"]) or len(enc["offset_mapping"]) != len(ids):
        raise ValueError("unexpected attention mask or offsets")
    if len(ids) > max_input_tokens:
        raise ValueError(f"input has {len(ids)} tokens, exceeding {max_input_tokens}; truncation is forbidden")
    if _ids(render(tokenizer, key, prompt, True)) != ids:
        raise ValueError("offset-bearing tokenization differs from native chat tokenization")
    offsets = []
    ps = pe = 0
    for pair in enc["offset_mapping"]:
        s, e = int(pair[0]), int(pair[1])
        if not 0 <= s <= e <= len(rendered):
            raise ValueError("offset outside the rendered text")
        if s != e:
            if s < ps or e < pe:
                raise ValueError("offsets are not monotonic")
            ps, pe = s, e
        offsets.append((s, e))
    special_ids = {i for i, t in added.items() if getattr(t, "special", False)} | set(getattr(tokenizer, "all_special_ids", ()))
    content, covered = [], content_start
    for i, (s, e) in enumerate(offsets):
        if s < content_end and e > content_start:
            if s < content_start or e > content_end:
                raise ValueError("a token crosses the user/template character boundary")
            if ids[i] in special_ids:
                raise ValueError("special/control token inside user content")
            if s > covered:
                raise ValueError("user characters have no token offset coverage")
            covered = max(covered, e)
            content.append(i)
    if not content or covered != content_end or content != list(range(content[0], content[-1] + 1)):
        raise ValueError("user content lacks complete contiguous token coverage")
    first, user = content[0], content[-1]
    if tokenizer.decode([ids[i] for i in content], skip_special_tokens=False, clean_up_tokenization_spaces=False) != prompt:
        raise ValueError("user token span does not decode exactly to the original prompt")
    gen = len(ids) - 1
    ls, le = offsets[gen]
    if not (gen_start <= ls < le == len(rendered)):
        raise ValueError("last input token is not wholly inside the generation prefix")
    prefix_ids = _ids(tokenizer(prefix, add_special_tokens=False)["input_ids"])
    suffix_ids = _ids(tokenizer(suffix, add_special_tokens=False)["input_ids"])
    if ids[:first] != prefix_ids:
        raise ValueError("tokens before the user content are not the tokenization of the fixed prefix")
    if ids[user + 1:] != suffix_ids:
        raise ValueError("tokens after the user content are not the tokenization of the fixed suffix")
    if ids[user + 1] != tokenizer.convert_tokens_to_ids(m["close_token"]):
        raise ValueError("token after the last user-content token is not the turn-close token")
    if not first < user + 1 <= gen or user >= gen:
        raise ValueError("position bookkeeping differs")
    return {"input_ids": ids, "token_count": len(ids), "first_user_token_index": first, "user_token_index": user,
            "generation_token_index": gen, "prefix_token_count": len(prefix_ids), "suffix_token_count": len(suffix_ids)}


def boundary_record(row_id, prompt, loc):
    """Compact, hashable per-row record (no text)."""
    return {"row_id": row_id, "prompt_sha256": c.prompt_sha256(prompt), "token_count": loc["token_count"],
            "first_user_token_index": loc["first_user_token_index"], "user_token_index": loc["user_token_index"],
            "generation_token_index": loc["generation_token_index"], "input_ids_sha256": c.canonical_hash(loc["input_ids"])}
