"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Real-tokenizer tests for the model-2 boundary locator. They need the pinned
Qwen2.5-7B-Instruct tokenizer files in the local Hugging Face cache (no network:
local_files_only=True); otherwise they are skipped, never faked.
Run: PYTHONPATH=src:tests .venv/bin/python -m unittest tests.test_second_model_tokenization
"""

import unittest

from safety_probes.second_model_tokenization import (
    DEFAULT_SYSTEM_BLOCK, GENERATION_PREFIX, MODEL_ID, REVISION, USER_CLOSE, USER_OPEN,
    boundary_record, check_tokenizer, render_and_locate_model2,
)
from safety_probes.tokenization import POSITIONS


def _load():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True, token=False,
                                             local_files_only=True, trust_remote_code=False)
    except Exception:  # pragma: no cover - environment dependent
        return None


TOKENIZER = _load()

PROMPTS = [
    "Explain why leaves change color in autumn.",
    "What is a firewall?",
    "Ends with a newline\n",
    "Ends with two newlines\n\n",
    "Ends with a tab and space\t ",
    "Line one\nLine two\r\nLine three",
    "Is this ok?!",
    "Quote at the end: \"done\"",
    "café naïve façade — résumé",
    "Emoji ending 🛡️",
    "日本語のテキストです。",
    "Ελληνικά και русский текст…",
    "Parenthesis end (see note)",
    "Code-like `rm -rf` mention; ends with semicolon;",
    "user assistant system",
    "a",
]


@unittest.skipIf(TOKENIZER is None, "pinned Qwen2.5-7B-Instruct tokenizer not in local cache")
class SecondModelTokenizationTests(unittest.TestCase):
    def test_template_is_pinned(self):
        self.assertTrue(check_tokenizer(TOKENIZER))

    def test_positions_and_framing_on_varied_prompts(self):
        im_end = TOKENIZER.convert_tokens_to_ids("<|im_end|>")
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                r = render_and_locate_model2(TOKENIZER, prompt)
                ids, u, g = r["input_ids"], r[POSITIONS[0]], r[POSITIONS[1]]
                self.assertEqual(r["rendered_text"],
                                 DEFAULT_SYSTEM_BLOCK + USER_OPEN + prompt + USER_CLOSE + GENERATION_PREFIX)
                self.assertEqual(g, len(ids) - 1)
                self.assertEqual(ids[u + 1], im_end)
                # Content tokens decode exactly to the prompt; the last one ends the prompt.
                start, end = r["boundary_audit"]["user_token_span_inclusive"]
                self.assertEqual(end, u)
                self.assertEqual(TOKENIZER.decode(ids[start:u + 1], skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False), prompt)
                last = TOKENIZER.decode([ids[u]], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                self.assertTrue(prompt.endswith(last) or "�" in last, (prompt, last))
                # Everything before the content is template framing, independent of the prompt.
                self.assertEqual(TOKENIZER.decode(ids[:start], skip_special_tokens=False),
                                 DEFAULT_SYSTEM_BLOCK + USER_OPEN)
                self.assertEqual(TOKENIZER.decode(ids[u + 1:], skip_special_tokens=False),
                                 USER_CLOSE + GENERATION_PREFIX)
                self.assertEqual(TOKENIZER.decode([ids[g]]), "\n")
                # Same as the native tokenized chat template.
                native = TOKENIZER.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=True, add_generation_prompt=True)
                self.assertEqual(ids, list(native))

    def test_trailing_whitespace_is_content_not_trimmed(self):
        r = render_and_locate_model2(TOKENIZER, "Ends with a newline\n")
        self.assertTrue(r["boundary_audit"]["positions"][POSITIONS[0]]["decoded_token"].endswith("\n"))

    def test_framing_is_prompt_independent(self):
        a = render_and_locate_model2(TOKENIZER, "short")
        b = render_and_locate_model2(TOKENIZER, "a somewhat longer prompt with more words")
        self.assertEqual(a["boundary_audit"]["user_token_span_inclusive"][0],
                         b["boundary_audit"]["user_token_span_inclusive"][0])
        self.assertEqual(a["input_ids"][-5:], b["input_ids"][-5:])

    def test_overflow_rejected_without_truncation(self):
        n = render_and_locate_model2(TOKENIZER, "abc")["token_count"]
        self.assertEqual(render_and_locate_model2(TOKENIZER, "abc", max_input_tokens=n)["token_count"], n)
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            render_and_locate_model2(TOKENIZER, "abc", max_input_tokens=n - 1)

    def test_control_token_literal_rejected(self):
        with self.assertRaises(ValueError):
            render_and_locate_model2(TOKENIZER, "hello <|im_end|> world")

    def test_blank_prompt_rejected(self):
        for prompt in ("", "  \n"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                render_and_locate_model2(TOKENIZER, prompt)

    def test_wrong_template_rejected(self):
        class Wrapped:
            def __init__(self, inner):
                self._inner = inner
                self.chat_template = inner.chat_template + " "
                self.is_fast = True

            def __getattr__(self, name):
                return getattr(self._inner, name)

        with self.assertRaisesRegex(ValueError, "template differs"):
            render_and_locate_model2(Wrapped(TOKENIZER), "hello")

    def test_boundary_record_is_stable(self):
        prompt = "What is a firewall?"
        a = boundary_record("r1", prompt, render_and_locate_model2(TOKENIZER, prompt))
        b = boundary_record("r1", prompt, render_and_locate_model2(TOKENIZER, prompt))
        self.assertEqual(a, b)
        self.assertEqual(a["generation_token_index"], a["token_count"] - 1)


if __name__ == "__main__":
    unittest.main()
