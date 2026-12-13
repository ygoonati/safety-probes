"""Runtime identity and scoped-setting regression checks; no pretrained weights."""

import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from safety_probes.runtime import extraction_runtime, runtime_settings
from safety_probes.workflow import extraction_identity


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((Path(__file__).parents[1] / "configs/experiment.resolved.json").read_text())
        self.protocol["model"].update(dtype="float32", runtime={
            "weight_load_dtype":"bfloat16", "attention_implementation":"sdpa",
            "sdpa_backend":"math", "float32_matmul_precision":"highest"})

    def test_precision_and_backend_are_bound_to_identity(self):
        current = extraction_identity(self.protocol, "c" * 64, {"kind":"ENGINEERING_ONLY"})
        earlier = copy.deepcopy(self.protocol)
        earlier["model"]["dtype"] = "bfloat16"
        earlier["model"]["runtime"]["sdpa_backend"] = "auto"
        old = extraction_identity(earlier, "c" * 64, {"kind":"ENGINEERING_ONLY"})
        self.assertNotEqual(current["runtime"], old["runtime"])
        self.assertEqual(current["runtime"]["execution_dtype"], "float32")
        self.assertEqual(current["runtime"]["sdpa_backend"], "math")

    def test_unsupported_or_incomplete_settings_rejected(self):
        for field, value in [("sdpa_backend","automatic"), ("weight_load_dtype","float16"),
                             ("float32_matmul_precision","medium"), ("attention_implementation","eager")]:
            protocol = copy.deepcopy(self.protocol)
            protocol["model"]["runtime"][field] = value
            with self.assertRaises(ValueError): runtime_settings(protocol)
        del self.protocol["model"]["runtime"]
        with self.assertRaisesRegex(ValueError,"all explicit"):
            runtime_settings(self.protocol)

    @unittest.skipUnless(HAS_TORCH, "optional torch absent")
    def test_runtime_settings_restore_even_after_failure(self):
        import torch
        old = torch.get_float32_matmul_precision()
        flags = lambda: (torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.flash_sdp_enabled(),
                         torch.backends.cuda.mem_efficient_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled())
        before = flags()
        try:
            torch.set_float32_matmul_precision("medium")
            with self.assertRaisesRegex(RuntimeError,"fixture failure"):
                with extraction_runtime(self.protocol) as actual:
                    self.assertEqual(flags(), (True,False,False,False))
                    self.assertEqual(actual["float32_matmul_precision"], "highest")
                    self.assertFalse(actual["cuda_matmul_allow_tf32"])
                    raise RuntimeError("fixture failure")
            self.assertEqual(flags(), before)
            self.assertEqual(torch.get_float32_matmul_precision(), "medium")
        finally:
            torch.set_float32_matmul_precision(old)

    @unittest.skipUnless(HAS_TORCH and HAS_TRANSFORMERS, "optional torch/transformers absent")
    def test_loader_upcasts_the_same_bf16_checkpoint_values(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        from safety_probes.cli import load_model
        cfg = Qwen3Config(vocab_size=256, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                          num_attention_heads=2, num_key_value_heads=1, head_dim=8)
        model = Qwen3Model(cfg).to(dtype=torch.bfloat16)
        original = {name: value.detach().clone().float() for name,value in model.named_parameters()}
        self.protocol["model"].update(hidden_size=16,num_blocks=4)
        with patch("transformers.AutoModel.from_pretrained", return_value=model) as create, \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=object()):
            actual, _ = load_model(self.protocol, "unused-test-cache", device="cpu")
        self.assertEqual(create.call_args.kwargs["torch_dtype"],torch.bfloat16)
        self.assertEqual(create.call_args.kwargs["attn_implementation"],"sdpa")
        for name, value in actual.named_parameters():
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.equal(value,original[name]))
            self.assertFalse(value.requires_grad)
        self.assertFalse(actual.training)


if __name__ == "__main__":
    unittest.main()
