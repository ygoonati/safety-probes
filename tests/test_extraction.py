import importlib.util
from types import SimpleNamespace
import unittest

from safety_probes.extraction import extract_rows
from safety_probes.tokenization import POSITIONS, render_and_locate
from extraction_fixtures import CharacterTokenizer


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
if TORCH_AVAILABLE:
    import numpy as np
    import torch

    class AddBlock(torch.nn.Module):
        def __init__(self, amount, *, tuple_output=False):
            super().__init__()
            self.amount = amount
            self.tuple_output = tuple_output
            self.fail = False

        def forward(self, hidden):
            if self.fail:
                raise RuntimeError("deliberate forward failure")
            values = hidden + self.amount
            return (values,) if self.tuple_output else values

    class InplaceFinalNorm(torch.nn.Module):
        def forward(self, hidden):
            return hidden.mul_(100)

    class TinyDecoder(torch.nn.Module):
        def __init__(self, depth=4):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(256, 3)
            with torch.no_grad():
                tokens = torch.arange(256).float()
                self.embed_tokens.weight.copy_(torch.stack((tokens / 100, tokens / 10, tokens), dim=-1))
            self.layers = torch.nn.ModuleList(AddBlock(i + 1, tuple_output=i % 2 == 0) for i in range(depth))
            self.norm = InplaceFinalNorm()
            self.calls = []

        def get_input_embeddings(self):
            return self.embed_tokens

        def forward(self, input_ids, attention_mask, position_ids, *, use_cache,
                    output_hidden_states, output_attentions, return_dict):
            assert use_cache is False and output_hidden_states is False and output_attentions is False and return_dict is True
            assert not torch.is_grad_enabled() and not self.training
            self.calls.append((attention_mask.clone(), position_ids.clone()))
            # Deterministic causal accumulation makes padding-mask and rotary
            # position mistakes visible even in a tiny CPU engineering fixture.
            hidden = (self.embed_tokens(input_ids) * attention_mask[:, :, None]).cumsum(1)
            hidden = hidden + position_ids[:, :, None]
            for layer in self.layers:
                hidden = layer(hidden)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
            return SimpleNamespace(last_hidden_state=self.norm(hidden))

    class TinyCausalLM(torch.nn.Module):
        def __init__(self, depth=4):
            super().__init__()
            self.model = TinyDecoder(depth)

        def forward(self, *args, **kwargs):
            raise AssertionError("LM-head wrapper must never be called")


@unittest.skipUnless(TORCH_AVAILABLE, "optional torch runtime absent; raw-hook CPU tests NOT_RUN")
class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{"row_id": key, "prompt": prompt} for key, prompt in (("r3", "abc"), ("r1", "longer request"), ("r2", "user"))]
        self.tokenizer = CharacterTokenizer()
        self.model = TinyCausalLM()

    def test_row_and_representation_order_raw_values_and_no_logits(self):
        result = extract_rows(self.model, self.tokenizer, self.rows, blocks=(4, 1), batch_size=2)
        self.assertEqual(result["row_ids"], ["r3", "r1", "r2"])
        self.assertEqual(result["representations"], [f"block_{b}:{p}" for b in (4, 1) for p in POSITIONS])
        self.assertEqual(result["vectors"].shape, (3, 4, 3))
        self.assertEqual(result["vectors"].dtype, np.float32)
        for row_index, row in enumerate(self.rows):
            encoded = render_and_locate(self.tokenizer, row["prompt"])
            for block_index, block in enumerate((4, 1)):
                for position_index, position in enumerate(POSITIONS):
                    index = encoded[position]
                    ids = torch.tensor(encoded["input_ids"][:index + 1])
                    expected = self.model.model.embed_tokens(ids).sum(0).detach().numpy() + index + sum(range(1, block + 1))
                    np.testing.assert_allclose(result["vectors"][row_index, block_index * 2 + position_index], expected, rtol=1e-5)
        self.assertEqual([audit["row_id"] for audit in result["boundary_audit"]], result["row_ids"])
        self.assertTrue(np.isfinite(result["vectors"]).all())
        self.assertEqual(result["memory"]["measurement"], "not_measured_cpu")
        self.assertGreaterEqual(result["timing"]["forward_seconds"], 0)

    def test_left_and_right_padding_agree_with_individual_forwards(self):
        solo = extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=1)
        for side in ("left", "right"):
            self.tokenizer.padding_side = side
            batched = extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=3)
            np.testing.assert_allclose(solo["vectors"], batched["vectors"], rtol=1e-5)
            for audit in batched["boundary_audit"]:
                shift = audit["padded_width"] - audit["token_count"] if side == "left" else 0
                for position in POSITIONS:
                    self.assertEqual(audit["padded_positions"][position], audit["positions"][position]["token_index"] + shift)
            self.assertEqual(self.tokenizer.padding_side, side)

    def test_default_one_based_last_block_is_raw_before_final_norm(self):
        model = TinyCausalLM(depth=36)
        result = extract_rows(model, self.tokenizer, self.rows[:1])
        self.assertEqual(result["representations"][-2], "block_36:last_user_content_token")
        encoded = render_and_locate(self.tokenizer, self.rows[0]["prompt"])
        index = encoded[POSITIONS[0]]
        expected = model.model.embed_tokens(torch.tensor(encoded["input_ids"][:index + 1])).sum(0).detach().numpy() + index + sum(range(1, 37))
        np.testing.assert_allclose(result["vectors"][0, -2], expected, rtol=1e-5)
        self.assertFalse(np.allclose(result["vectors"][0, -2], expected * 100))

    def test_hooks_and_mixed_training_flags_restored_on_success_and_failure(self):
        self.model.train()
        self.model.model.layers[1].eval()
        initial = [module.training for module in self.model.modules()]
        extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4))
        self.assertEqual([module.training for module in self.model.modules()], initial)
        self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))
        self.model.model.layers[2].fail = True
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4))
        self.assertEqual([module.training for module in self.model.modules()], initial)
        self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))

    def test_nonfinite_vectors_fail_and_remove_hooks(self):
        self.model.model.layers[1].amount = float("nan")
        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
            extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4))
        self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))

    def test_missing_padding_id_fails_only_for_a_padded_batch(self):
        self.tokenizer.pad_token_id = None
        extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=1)
        with self.assertRaisesRegex(ValueError, "pad_token_id"):
            extract_rows(self.model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=2)
        self.assertTrue(all(not layer._forward_hooks for layer in self.model.model.layers))

    def test_empty_duplicate_or_invalid_requests_fail(self):
        cases = [([], (1,), 1), (self.rows * 2, (1,), 1), (self.rows, (0,), 1),
                 (self.rows, (5,), 1), (self.rows, (1, 1), 1), (self.rows, (1,), 0)]
        for rows, blocks, size in cases:
            with self.subTest(blocks=blocks, rows=len(rows), size=size), self.assertRaises(ValueError):
                extract_rows(self.model, self.tokenizer, rows, blocks=blocks, batch_size=size)

    @unittest.skipUnless(importlib.util.find_spec("transformers") is not None, "optional Transformers absent; random tiny Qwen3 compatibility NOT_RUN")
    def test_random_tiny_qwen3_decoder_batch_consistency(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(795)
        config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=4, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8,
                             max_position_embeddings=512, pad_token_id=0)
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config)
        solo = extract_rows(model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=1)
        for side in ("left", "right"):
            self.tokenizer.padding_side = side
            batched = extract_rows(model, self.tokenizer, self.rows, blocks=(1, 4), batch_size=3)
            np.testing.assert_allclose(solo["vectors"], batched["vectors"], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
