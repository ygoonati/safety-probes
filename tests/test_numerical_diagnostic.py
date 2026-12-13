import importlib.util
from pathlib import Path
import unittest

import numpy as np

from extraction_fixtures import CharacterTokenizer


spec = importlib.util.spec_from_file_location("numerical_diagnostic", Path(__file__).parents[1] / "scripts" / "numerical_diagnostic.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
GPU_DEPS_AVAILABLE = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


class NumericalDiagnosticTests(unittest.TestCase):
    def test_known_difference_retains_row_and_readout_identity(self):
        result = diagnostic.compare([[[1., 0.]]], [[[.97, .04]]], ["example"], ["block_18:user_end"])
        self.assertAlmostEqual(result["maximum_relative_l2"], .05)
        self.assertFalse(result["passes_original_thresholds"])
        self.assertEqual(result["by_row_and_readout"][0]["row_id"], "example")
        self.assertEqual(result["by_row_and_readout"][0]["representation"], "block_18:user_end")

    def test_invalid_comparisons_cannot_pass(self):
        for reference, candidate in [([[[0., 0.]]], [[[1., 0.]]]),
                                     ([[[1., 0.]]], [[[np.nan, 0.]]]),
                                     ([[[1., 0.]]], [[[1., 0.]], [[1., 0.]]])]:
            with self.assertRaises(ValueError):
                diagnostic.compare(reference, candidate, ["row"], ["rep"])

    @unittest.skipUnless(GPU_DEPS_AVAILABLE, "optional Torch/Transformers runtime absent")
    def test_tiny_qwen_runs_all_controls_and_restores_padding(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        torch.manual_seed(795)
        config = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=4, num_attention_heads=2,
                             num_key_value_heads=1, head_dim=8, max_position_embeddings=512, pad_token_id=0)
        config._attn_implementation = "sdpa"
        model = Qwen3Model(config)
        tokenizer = CharacterTokenizer()
        tokenizer.padding_side = "left"
        rows = [{"row_id": "short", "prompt": "abc"}, {"row_id": "long", "prompt": "a longer request"}]
        result, arrays = diagnostic.run_variant(model, tokenizer, rows, blocks=(1, 4), limit=512, device="cpu")
        self.assertTrue(result["duplicate_control_has_no_padding"])
        self.assertEqual(tokenizer.padding_side, "left")
        self.assertEqual(len(result["comparisons"]), 6)
        self.assertTrue(all(value["passes_original_thresholds"] for value in result["comparisons"].values()))
        self.assertEqual(arrays["duplicate_first"].shape, (2, 4, 16))
        self.assertTrue(all(not layer._forward_hooks for layer in model.layers))


if __name__ == "__main__":
    unittest.main()
