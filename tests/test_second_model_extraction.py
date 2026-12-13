"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

CPU engineering test of the model-2 extraction wrapper and the pilot checks, using the
real pinned tokenizer and a TINY randomly initialised Qwen2Model (no real weights).
Run: PYTHONPATH=src:tests:scripts/second_model:scripts .venv/bin/python -m unittest tests.test_second_model_extraction
"""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/second_model"))

TORCH = importlib.util.find_spec("torch") is not None
from test_second_model_tokenization import TOKENIZER  # noqa: E402


@unittest.skipIf(not TORCH or TOKENIZER is None, "torch or pinned tokenizer unavailable")
class TinyModelPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import Qwen2Config, Qwen2Model
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=152064, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
        cfg._attn_implementation = "sdpa"
        cls.model = Qwen2Model(cfg).float().eval()

    def test_pilot_checks_pass_on_tiny_model(self):
        from pilot_diagnostic import run_checks
        from numerical_diagnostic import TEXTS
        rows = [{"row_id": f"e{i}", "prompt": t} for i, t in enumerate(TEXTS)]
        checks, actual = run_checks(self.model, TOKENIZER, rows, {}, device="cpu", blocks=(1, 2, 3))
        for name, c in checks.items():
            self.assertTrue(c["passes"], (name, c))
        h = checks["hooks_equal_output_hidden_states"]
        self.assertEqual(h["same_pass_blocks_1_to_27_hook_minus_hidden_states_max_abs"], 0.0)
        self.assertEqual(checks["finite"]["shape"], [4, 6, 32])

    def test_wrapper_positions_and_order(self):
        import numpy as np
        from safety_probes.second_model_extraction import extract_rows_model2, representations
        rows = [{"row_id": "a", "prompt": "Hello?"}, {"row_id": "b", "prompt": "Ends with newline\n"}]
        out = extract_rows_model2(self.model, TOKENIZER, rows, max_input_tokens=512, device="cpu", blocks=(1, 2, 3))
        self.assertEqual(out["representations"], representations((1, 2, 3)))
        self.assertEqual(out["vectors"].shape, (2, 6, 32))
        self.assertTrue(np.isfinite(out["vectors"]).all())
        for loc, aud in zip(out["model2_located"], out["boundary_audit"]):
            self.assertEqual(aud["positions"]["last_nonpadding_generation_prefix_token"]["token_index"], loc["token_count"] - 1)

    def test_overflow_rejected(self):
        from safety_probes.second_model_extraction import extract_rows_model2
        with self.assertRaisesRegex(ValueError, "truncation is forbidden"):
            extract_rows_model2(self.model, TOKENIZER, [{"row_id": "a", "prompt": "word " * 600}],
                                max_input_tokens=512, device="cpu", blocks=(1,))


if __name__ == "__main__":
    unittest.main()
