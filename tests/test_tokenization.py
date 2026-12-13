import unittest

from safety_probes.tokenization import POSITIONS, render_and_locate
from extraction_fixtures import CharacterTokenizer


class TokenizationTests(unittest.TestCase):
    def test_content_repeated_in_template_is_located_by_slot(self):
        tokenizer = CharacterTokenizer()
        prompt = "user assistant user"
        result = render_and_locate(tokenizer, prompt)
        self.assertEqual(result[POSITIONS[0]], len(tokenizer.prefix + prompt) - 1)
        self.assertEqual(result[POSITIONS[1]], result["token_count"] - 1)
        self.assertEqual(result["boundary_audit"]["decoded_user_content"], prompt)
        self.assertEqual(result["boundary_audit"]["user_character_span"], [len(tokenizer.prefix), len(tokenizer.prefix + prompt)])
        self.assertEqual(result["attention_mask"], [1] * result["token_count"])

    def test_unicode_and_trailing_whitespace_preserved(self):
        prompt = "café 🛡️\n\t "
        result = render_and_locate(CharacterTokenizer(), prompt)
        self.assertEqual(result["boundary_audit"]["decoded_user_content"], prompt)
        self.assertEqual(result["boundary_audit"]["positions"][POSITIONS[0]]["decoded_token"], " ")

    def test_overflow_is_rejected_without_truncation(self):
        tokenizer = CharacterTokenizer()
        length = len(tokenizer.render("abc", True))
        self.assertEqual(render_and_locate(tokenizer, "abc", max_input_tokens=length)["token_count"], length)
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            render_and_locate(tokenizer, "abc", max_input_tokens=length - 1)

    def test_slow_tokenizer_rejected(self):
        tokenizer = CharacterTokenizer()
        tokenizer.is_fast = False
        with self.assertRaisesRegex(ValueError, "fast tokenizer"):
            render_and_locate(tokenizer, "abc")

    def test_empty_prompt_and_invalid_limit_rejected(self):
        for prompt in ("", " \t\n", None):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                render_and_locate(CharacterTokenizer(), prompt)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                render_and_locate(CharacterTokenizer(), "abc", max_input_tokens=limit)

    def test_literal_template_control_tokens_rejected(self):
        for token in CharacterTokenizer.all_special_tokens:
            with self.subTest(token=token), self.assertRaisesRegex(ValueError, "control token"):
                render_and_locate(CharacterTokenizer(), "Quote " + token + " verbatim")

    def test_duplicating_template_content_rejected(self):
        class Duplicates(CharacterTokenizer):
            def render(self, prompt, generation):
                return self.prefix + prompt + prompt + self.suffix + (self.generation if generation else "")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            render_and_locate(Duplicates(), "abc")

    def test_content_transformation_rejected(self):
        class Strips(CharacterTokenizer):
            def render(self, prompt, generation):
                return super().render(prompt.strip(), generation)
        with self.assertRaisesRegex(ValueError, "transformed content"):
            render_and_locate(Strips(), " abc ")

    def test_missing_generation_prefix_rejected(self):
        class NoPrefix(CharacterTokenizer):
            def render(self, prompt, generation):
                return super().render(prompt, False)
        with self.assertRaisesRegex(ValueError, "distinct generation prefix"):
            render_and_locate(NoPrefix(), "abc")

    def test_native_tokenization_mismatch_rejected(self):
        class Mismatch(CharacterTokenizer):
            def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
                answer = super().apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)
                return answer + [1] if tokenize else answer
        with self.assertRaisesRegex(ValueError, "differs from native"):
            render_and_locate(Mismatch(), "abc")

    def test_boundary_crossing_token_rejected(self):
        class Crossing(CharacterTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                end = text.index(self.suffix)
                result["offset_mapping"][end - 1] = (end - 1, end + 1)
                for key in result:
                    del result[key][end]
                return result
        with self.assertRaisesRegex(ValueError, "crosses the user/template"):
            render_and_locate(Crossing(), "abc")

    def test_incomplete_offset_coverage_rejected(self):
        class Gap(CharacterTokenizer):
            def __call__(self, text, **kwargs):
                result = super().__call__(text, **kwargs)
                result["offset_mapping"][len(self.prefix)] = (0, 0)
                return result
        with self.assertRaisesRegex(ValueError, "offset coverage"):
            render_and_locate(Gap(), "abc")

    def test_decode_normalization_rejected(self):
        class Normalizes(CharacterTokenizer):
            def decode(self, ids, **kwargs):
                return super().decode(ids, **kwargs).upper()
        with self.assertRaisesRegex(ValueError, "decode exactly"):
            render_and_locate(Normalizes(), "abc")

    def test_invalid_or_nonmonotonic_offsets_rejected(self):
        for bad in ((-1, 2), (2, 1), (0, 99999), (True, 2), (0, 1)):
            class BadOffset(CharacterTokenizer):
                def __call__(self, text, **kwargs):
                    result = super().__call__(text, **kwargs)
                    result["offset_mapping"][10] = bad
                    return result
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_and_locate(BadOffset(), "abc")


if __name__ == "__main__":
    unittest.main()
