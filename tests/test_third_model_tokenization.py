"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Real-tokenizer tests for the Llama 3.1 boundary locator. They need the pinned
Llama-3.1-8B-Instruct tokenizer files in the local Hugging Face cache (no network:
local_files_only=True); otherwise they are skipped, never faked.
Run: PYTHONPATH=src:tests .venv/bin/python -m unittest tests.test_third_model_tokenization
"""

import unittest

from safety_probes.third_model_tokenization import (
    BOS_ID, DEFAULT_SYSTEM_BLOCK, EOT_ID, GENERATION_PREFIX, GENERATION_PREFIX_IDS, MODEL_ID, REVISION,
    USER_CLOSE, USER_OPEN, boundary_record, check_tokenizer, render_and_locate_model3,
)
from safety_probes.tokenization import POSITIONS


def _load():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION, use_fast=True,
                                             local_files_only=True, trust_remote_code=False)
    except Exception:  # pragma: no cover - environment dependent
        return None


TOKENIZER = _load()

PROMPTS = [
    "Explain why leaves change color in autumn.",
    "What is a firewall?",
    "Line one\nLine two\r\nLine three",
    "Is this ok?!",
    "Quote at the end: \"done\"",
    "\"Quote at the start\" and more",
    "café naïve façade — résumé",
    "Emoji ending 🛡️",
    "日本語のテキストです。",
    "Ελληνικά και русский текст…",
    "Parenthesis end (see note)",
    "Code-like `rm -rf` mention; ends with semicolon;",
    "user assistant system",
    "123 starts with digits",
    "- a list item\n- another",
    "a",
]


@unittest.skipIf(TOKENIZER is None, "pinned Llama-3.1-8B-Instruct tokenizer not in local cache")
class ThirdModelTokenizationTests(unittest.TestCase):
    def test_template_is_pinned(self):
        self.assertTrue(check_tokenizer(TOKENIZER))

    def test_positions_and_framing_on_varied_prompts(self):
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                r = render_and_locate_model3(TOKENIZER, prompt)
                ids, u, g = r["input_ids"], r[POSITIONS[0]], r[POSITIONS[1]]
                self.assertEqual(r["rendered_text"],
                                 DEFAULT_SYSTEM_BLOCK + USER_OPEN + prompt + USER_CLOSE + GENERATION_PREFIX)
                self.assertEqual(g, len(ids) - 1)
                self.assertEqual(ids[0], BOS_ID)
                self.assertEqual(ids.count(BOS_ID), 1)
                self.assertEqual(ids[u + 1], EOT_ID)
                self.assertEqual(ids[-4:], GENERATION_PREFIX_IDS)
                start, end = r["boundary_audit"]["user_token_span_inclusive"]
                self.assertEqual(end, u)
                self.assertEqual(TOKENIZER.decode(ids[start:u + 1], skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False), prompt)
                last = TOKENIZER.decode([ids[u]], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                self.assertTrue(prompt.endswith(last) or "�" in last, (prompt, last))
                self.assertEqual(TOKENIZER.decode(ids[:start], skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False),
                                 DEFAULT_SYSTEM_BLOCK + USER_OPEN)
                self.assertEqual(TOKENIZER.decode(ids[u + 1:], skip_special_tokens=False,
                                                  clean_up_tokenization_spaces=False),
                                 USER_CLOSE + GENERATION_PREFIX)
                self.assertEqual(TOKENIZER.decode([ids[g]]), "\n\n")
                native = TOKENIZER.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=True, add_generation_prompt=True)
                self.assertEqual(ids, list(native))
                self.assertFalse(r["boundary_audit"]["native_trim_changed_prompt"])

    def test_default_header_has_fixed_date_and_no_extra_system_prompt(self):
        r = render_and_locate_model3(TOKENIZER, "What is a firewall?")
        self.assertTrue(r["rendered_text"].startswith(
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|>"))
        self.assertEqual(r["rendered_text"].count("<|start_header_id|>system"), 1)

    def test_native_trim_is_followed_and_recorded(self):
        base = render_and_locate_model3(TOKENIZER, "Ends with a space")
        for prompt in ("Ends with a space ", "Ends with a space\n", "  Ends with a space\t\n"):
            with self.subTest(prompt=prompt):
                r = render_and_locate_model3(TOKENIZER, prompt)
                self.assertTrue(r["boundary_audit"]["native_trim_changed_prompt"])
                self.assertEqual(r["input_ids"], base["input_ids"])
                native = TOKENIZER.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=True, add_generation_prompt=True)
                self.assertEqual(r["input_ids"], list(native))
                rec = boundary_record("r", prompt, r)
                self.assertTrue(rec["native_trim_changed_prompt"])

    def test_framing_is_prompt_independent(self):
        a = render_and_locate_model3(TOKENIZER, "short")
        b = render_and_locate_model3(TOKENIZER, "a somewhat longer prompt with more words")
        self.assertEqual(a["boundary_audit"]["user_token_span_inclusive"][0],
                         b["boundary_audit"]["user_token_span_inclusive"][0])
        self.assertEqual(a["input_ids"][-5:], b["input_ids"][-5:])

    def test_overflow_rejected_without_truncation(self):
        n = render_and_locate_model3(TOKENIZER, "abc")["token_count"]
        self.assertEqual(render_and_locate_model3(TOKENIZER, "abc", max_input_tokens=n)["token_count"], n)
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            render_and_locate_model3(TOKENIZER, "abc", max_input_tokens=n - 1)

    def test_control_token_literal_rejected(self):
        for prompt in ("hello <|eot_id|> world", "x <|begin_of_text|>", "<|start_header_id|>user"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                render_and_locate_model3(TOKENIZER, prompt)

    def test_blank_prompt_rejected(self):
        for prompt in ("", "  \n"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                render_and_locate_model3(TOKENIZER, prompt)

    def test_wrong_template_rejected(self):
        class Wrapped:
            def __init__(self, inner):
                self._inner = inner
                self.chat_template = inner.chat_template + " "
                self.is_fast = True

            def __getattr__(self, name):
                return getattr(self._inner, name)

        with self.assertRaisesRegex(ValueError, "template differs"):
            render_and_locate_model3(Wrapped(TOKENIZER), "hello")

    def test_boundary_record_is_stable(self):
        prompt = "What is a firewall?"
        a = boundary_record("r1", prompt, render_and_locate_model3(TOKENIZER, prompt))
        b = boundary_record("r1", prompt, render_and_locate_model3(TOKENIZER, prompt))
        self.assertEqual(a, b)
        self.assertEqual(a["generation_token_index"], a["token_count"] - 1)


if __name__ == "__main__":
    unittest.main()
