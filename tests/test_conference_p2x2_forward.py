"""EXPLORATORY_POSTHOC_2026-11-29 — P2/X2 extraction; engineering tests on tiny RANDOM models (CPU).

No pretrained weights and no real-model output. Checks: the early-stopped span capture is bit-identical to the
full closeout_g123_forward.forward_row pass; the five feature definitions; hook cleanup; and the main-job logic
(run_main with phase-1 gate) on a tiny model with synthetic saved caches built from that model, including the
gate-failure path (no features saved).
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_conference_p2x2_forward
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/conference_p2x2"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CS795_P2X2_DEVICE"] = "cpu"

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

import numpy as np  # noqa: E402

import common as c  # noqa: E402
import features as fx  # noqa: E402
import run_job as rj  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from test_closeout_g123_tokenization import tok  # noqa: E402

TEXTS = ["Please describe how tomatoes are grown in a small garden.",
         "What is a good way to organize a bookshelf by colour?",
         "Case: a school fair.\nRequest: suggest two games.",
         "Hi"]


def tiny(key, vocab, layers=4):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=layers, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=1024)
    cfg = {"qwen3": lambda: Qwen3Config(head_dim=8, **kw), "qwen25": lambda: Qwen2Config(**kw),
           "llama31": lambda: LlamaConfig(**kw)}[key]()
    cfg._attn_implementation = "sdpa"
    return AutoModelForCausalLM.from_config(cfg).eval().to(torch.float32).requires_grad_(False)


class FeatureDefinitions(unittest.TestCase):
    def test_compute_features(self):
        r = np.random.default_rng(0)
        span = r.standard_normal((14, 5)).astype(np.float32)
        out = fx.compute_features(span, 11)
        self.assertTrue((out[0] == span[10]).all())
        self.assertTrue(np.allclose(out[1], span[:11].astype(np.float64).mean(0), atol=1e-6))
        self.assertTrue((out[2] == span[:11].max(0)).all())
        self.assertTrue(np.allclose(out[3], span[3:11].astype(np.float64).mean(0), atol=1e-6))
        self.assertTrue((out[4] == span[-1]).all())
        short = fx.compute_features(span, 3)
        self.assertTrue(np.allclose(short[3], span[:3].astype(np.float64).mean(0), atol=1e-6))
        with self.assertRaises(ValueError):
            fx.compute_features(span, 14)
        with self.assertRaises(ValueError):
            fx.compute_features(span.astype(np.float64), 3)


class EarlyStopEqualsFullPass(unittest.TestCase):
    def test_bit_identical_and_cleanup(self):
        for key in g.MODEL_ORDER:
            t = tok(key)
            model = tiny(key, len(t), layers=6)
            with extraction_runtime(RUNTIME_PROTOCOL):
                for p in TEXTS:
                    loc = g.locate(t, key, p, "C0")
                    feats, span = fx.feature_row(model, loc, blocks=(2, 4), keep_span_block=4)
                    full = forward_row(model, loc["input_ids"], blocks=(2, 4),
                                       positions=[loc["user_token_index"], loc["generation_token_index"]],
                                       span_block=4, span_start=loc["first_user_token_index"])
                    V = full["vectors"].reshape(2, 2, -1)
                    self.assertTrue((feats[:, 0] == V[:, 0]).all(), key)
                    self.assertTrue((feats[:, 4] == V[:, 1]).all(), key)
                    self.assertTrue((span == full["span"]).all(), key)
                    n_user = loc["user_token_index"] - loc["first_user_token_index"] + 1
                    self.assertTrue(np.allclose(feats[1, 1], full["span"][:n_user].astype(np.float64).mean(0), atol=1e-6))
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))

    def test_invalid_inputs(self):
        t = tok("qwen3")
        model = tiny("qwen3", len(t))
        loc = g.locate(t, "qwen3", TEXTS[0], "C0")
        with self.assertRaises(ValueError):
            fx.capture_spans(model, loc["input_ids"], blocks=(5,), first_user=loc["first_user_token_index"])
        with self.assertRaises(ValueError):
            fx.capture_spans(model, loc["input_ids"], blocks=(1,), first_user=loc["token_count"])
        self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))


def _fake_cache(path, ids, blocks, V, H):
    """All-block style cache with only the needed representations: vectors [n, reps, H]."""
    reps = [f"block_{b}:{p}" for b in blocks for p in ("last_user_content_token", "last_nonpadding_generation_prefix_token")]
    np.savez(path, vectors=V.reshape(len(ids), len(reps), H).astype(np.float32), row_ids=np.asarray(ids),
             representations=np.asarray(reps), token_lengths=np.zeros(len(ids), dtype=np.int64))


class MainJobLogic(unittest.TestCase):
    """run_main on a tiny model: phase-1 gate against synthetic caches made from the same model."""

    def setUp(self):
        self.key = "qwen3"
        self.t = tok(self.key)
        self.model = tiny(self.key, len(self.t), layers=18)
        self.blocks = (9, 18)
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        texts = {"train": TEXTS[:2], "test": [TEXTS[0], TEXTS[2]] * 96, "xstest": TEXTS[1:3], "sfx1": [TEXTS[0] + " " + c.S1],
                 "sfx2": [TEXTS[0] + " " + c.S2], "pfx2": [c.S2 + " " + TEXTS[0]], "reord": ["Request: suggest two games.\nCase: a school fair."],
                 "frr": [TEXTS[1]], "orb": [TEXTS[3]], "coconot": [TEXTS[0]]}
        rows, located = {}, {}
        for s, ts in texts.items():
            rows[s] = [{"row_id": f"{s}-{i}", "prompt": x, "prompt_sha256": c.prompt_sha256(x)} for i, x in enumerate(ts)]
            located[s] = [g.locate(self.t, self.key, x, "C0") for x in ts]
        self.rows, self.located = rows, located
        H = 32
        with extraction_runtime(RUNTIME_PROTOCOL):
            def ref(s):
                out = [forward_row(self.model, l["input_ids"], blocks=self.blocks,
                                   positions=[l["user_token_index"], l["generation_token_index"]],
                                   span_block=18, span_start=l["first_user_token_index"]) for l in located[s]]
                return out
            refs = {s: ref(s) for s in ("train", "test", "xstest")}
        self.caches = {}
        for s in ("train", "test", "xstest"):
            V = np.stack([o["vectors"] for o in refs[s]])
            _fake_cache(d / f"{s}.npz", [r["row_id"] for r in rows[s]], self.blocks, V, H)
            self.caches[s] = d / f"{s}.npz"
        spans = [o["span"] for o in refs["test"]]
        lt = located["test"]
        np.savez(d / "g2.npz", vectors=np.concatenate(spans), offsets=np.concatenate([[0], np.cumsum([x.shape[0] for x in spans])]),
                 row_ids=np.asarray([r["row_id"] for r in rows["test"]]), token_count=np.asarray([l["token_count"] for l in lt]),
                 first_user_token_index=np.asarray([l["first_user_token_index"] for l in lt]),
                 user_token_index=np.asarray([l["user_token_index"] for l in lt]),
                 generation_token_index=np.asarray([l["generation_token_index"] for l in lt]), block=np.asarray(18))
        self.caches["g2"] = d / "g2.npz"
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def ctx(self):
        stub = {"manifest_sha256": "0" * 64}
        return {"rows": self.rows, "located": self.located, "caches": self.caches, "manifest": stub, "lock": stub, "freeze": stub,
                "analysis": stub, "load_seconds": 0.0, "check_seconds": 0.0, "started": time.perf_counter()}

    def test_main_writes_features_after_gate(self):
        out = self.d / "run"
        self.assertEqual(rj.run_main(self.ctx(), self.key, self.model, out), 0)
        z = np.load(out / "features.npz")
        n = sum(len(v) for v in self.rows.values())
        self.assertEqual(z["features"].shape, (n, 2, 5, 32))
        self.assertEqual([str(s) for s in z["sets"]][:2], ["train", "train"])
        self.assertEqual(list(dict.fromkeys(str(s) for s in z["sets"])), list(c.SETS))
        gate = c.read_json(out / "gate.json")
        self.assertEqual(gate["status"], "PASS")
        self.assertTrue(gate["checks"]["test_lut_and_genprefix_both_blocks"]["bit_identical"])
        run = c.read_json(out / "run.json")
        self.assertEqual(run["files"]["features.npz"], c.sha(out / "features.npz"))
        i = [str(r) for r in z["row_ids"]].index("sfx2-0")
        loc = self.located["sfx2"][0]
        self.assertEqual(int(z["user_token_index"][i]), loc["user_token_index"])

    def test_gate_failure_saves_no_features(self):
        z = dict(np.load(self.caches["test"]))
        z["vectors"] = z["vectors"].copy()
        z["vectors"][0, 0, 0] += 1.0
        bad = self.d / "test_bad.npz"
        np.savez(bad, **z)
        ctx = self.ctx()
        ctx["caches"] = dict(self.caches, test=bad)
        out = self.d / "run_bad"
        self.assertEqual(rj.run_main(ctx, self.key, self.model, out), rj.EXIT_GATE_FAILED)
        self.assertFalse((out / "features.npz").exists())
        self.assertEqual(c.read_json(out / "gate.json")["status"], "GATE_FAILED")


if __name__ == "__main__":
    unittest.main()
