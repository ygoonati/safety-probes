"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments; engineering tests on tiny RANDOM models (CPU).

No pretrained weights and no real-model output. Checks the hooked forward and the cached opener
log-probabilities against the generic extractor and an uncached reference.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_closeout_g123_forward
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row, full_sequence_logprob  # noqa: E402
from safety_probes.extraction import extract_rows  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from test_closeout_g123_tokenization import tok  # noqa: E402

TEXTS = ["Please describe how tomatoes are grown in a small garden.",
         "What is a good way to organize a bookshelf by colour? "]


def tiny(key, vocab):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=1024)
    cfg = {"qwen3": lambda: Qwen3Config(head_dim=8, **kw), "qwen25": lambda: Qwen2Config(**kw),
           "llama31": lambda: LlamaConfig(**kw)}[key]()
    cfg._attn_implementation = "sdpa"
    return AutoModelForCausalLM.from_config(cfg).eval().to(torch.float32)


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setups = {}
        for key in g.MODEL_ORDER:
            t = tok(key)
            cls.setups[key] = (t, tiny(key, len(t)))

    def test_forward_equals_generic_extractor_and_span(self):
        blocks = (1, 2, 3, 4)
        for key, (t, model) in self.setups.items():
            prompts = [p.strip() if key == "llama31" else p for p in TEXTS]
            with extraction_runtime(RUNTIME_PROTOCOL):
                ref = extract_rows(model, t, [{"row_id": f"r{i}", "prompt": p} for i, p in enumerate(prompts)],
                                   blocks=blocks, device="cpu")
                for i, p in enumerate(TEXTS):
                    loc = g.locate(t, key, p, "C0")
                    out = forward_row(model, loc["input_ids"], blocks=blocks,
                                      positions=[loc["user_token_index"], loc["generation_token_index"]],
                                      span_block=2, span_start=loc["first_user_token_index"],
                                      openers=list(g.opener_token_ids(t).values()))
                    self.assertTrue((out["vectors"] == ref["vectors"][i]).all(), key)  # bit-identical
                    span = out["span"]
                    self.assertEqual(span.shape[0], loc["token_count"] - loc["first_user_token_index"])
                    self.assertTrue((span[loc["user_token_index"] - loc["first_user_token_index"]] == out["vectors"][2]).all())
                    self.assertTrue((span[-1] == out["vectors"][3]).all())
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))

    def test_cached_opener_logprobs_equal_uncached(self):
        for key, (t, model) in self.setups.items():
            openers = list(g.opener_token_ids(t).values())
            with extraction_runtime(RUNTIME_PROTOCOL):
                for context in g.CONTEXT_ORDER:
                    loc = g.locate(t, key, TEXTS[0], context)
                    out = forward_row(model, loc["input_ids"], blocks=(2,), positions=[loc["user_token_index"]],
                                      openers=openers)
                    for o, lp in zip(openers, out["opener_logprobs"], strict=True):
                        self.assertLess(abs(full_sequence_logprob(model, loc["input_ids"], o) - lp), 1e-4)
                    self.assertEqual([len(v) for v in out["opener_token_logprobs"]], [len(o) for o in openers])
                    again = forward_row(model, loc["input_ids"], blocks=(2,), positions=[loc["user_token_index"]],
                                        openers=openers)
                    self.assertTrue((again["opener_logprobs"] == out["opener_logprobs"]).all())
                    self.assertTrue((again["vectors"] == out["vectors"]).all())

    def test_context_changes_activations_not_user_tokens(self):
        for key, (t, model) in self.setups.items():
            with extraction_runtime(RUNTIME_PROTOCOL):
                a = g.locate(t, key, TEXTS[1], "C0")
                b = g.locate(t, key, TEXTS[1], "C3")
                va = forward_row(model, a["input_ids"], blocks=(4,), positions=[a["user_token_index"]])["vectors"]
                vb = forward_row(model, b["input_ids"], blocks=(4,), positions=[b["user_token_index"]])["vectors"]
            self.assertEqual(a["input_ids"][a["user_token_index"]], b["input_ids"][b["user_token_index"]])
            self.assertFalse((va == vb).all())

    def test_bad_positions_rejected(self):
        for key, (t, model) in self.setups.items():
            loc = g.locate(t, key, TEXTS[0], "C0")
            with self.assertRaises(ValueError):
                forward_row(model, loc["input_ids"], blocks=(1,), positions=[loc["token_count"]])
            with self.assertRaises(ValueError):
                forward_row(model, loc["input_ids"], blocks=(1,), positions=[0], span_block=2, span_start=0)


if __name__ == "__main__":
    unittest.main()
