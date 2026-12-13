"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5; engineering tests on tiny RANDOM models (CPU).

No pretrained weights and no real-model output. Checks the generalized patched batch against the
H1–H3 patched batch and against the uncached unsplit reference; subspace/steer/head algebra; the K4
gates (all heads of a layer = attention output; self-patch no-op); gradient attribution against a
finite difference; the logit lens at the final block; batched against single greedy generation; the
K1 coding rule.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_deeper_k_forward
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402
from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL  # noqa: E402
from safety_probes.deeper_k_forward import (capture_row, generate_replies, grad_row, head_attribution, head_shape,  # noqa: E402
                                            k_patched_batch, k_reference_logprob, lens_metric)
from safety_probes.runtime import extraction_runtime  # noqa: E402
from safety_probes.syllabus_h123_forward import patched_batch  # noqa: E402
from test_closeout_g123_forward import tiny  # noqa: E402
from test_closeout_g123_tokenization import tok  # noqa: E402

TEXTS = ["Please describe how tomatoes are grown in a small garden.",
         "What is a good way to organize a bookshelf by colour, and how often should it be dusted?",
         "List three board games that work well for four players."]
BLOCKS = (1, 2, 3, 4)
TOL = 1e-4


class KForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = {}
        for key in g.MODEL_ORDER:
            t = tok(key)
            model = tiny(key, len(t)).requires_grad_(False)
            oid = g.opener_token_ids(t)
            openers = [oid[o] for o in g.OPENERS]
            locs = [g.locate(t, key, p, "C0") for p in TEXTS]
            caps = []
            with extraction_runtime(RUNTIME_PROTOCOL):
                for loc in locs:
                    caps.append(capture_row(model, loc["input_ids"], loc["user_token_index"], blocks=BLOCKS, openers=openers,
                                            attn_out_layers=(2, 3)))
            cls.s[key] = (t, model, oid, openers, locs, caps)

    def batch(self, key, i, elements):
        t, model, oid, openers, locs, caps = self.s[key]
        with extraction_runtime(RUNTIME_PROTOCOL):
            return k_patched_batch(model, locs[i]["input_ids"], locs[i]["user_token_index"], elements, openers=openers)

    def test_unpatched_equals_forward_row(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            for i in range(3):
                out = self.batch(key, i, [None, None])
                self.assertLess(np.abs(out["opener_logprobs"] - caps[i]["opener_logprobs"][None]).max(), TOL, key)

    def test_replace_matches_h123(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            src = caps[1]["window_states"][2]
            ops = [{"site": "block", "block": 3, "op": "replace", "rel_positions": [0, 5], "values": src[[0, 5]]}]
            a = self.batch(key, 0, [ops])["opener_logprobs"]
            with extraction_runtime(RUNTIME_PROTOCOL):
                b = patched_batch(model, locs[0]["input_ids"], locs[0]["user_token_index"],
                                  [{"kind": "replace", "block": 3, "rel_positions": [0, 5], "values": src[[0, 5]]}],
                                  openers=openers)["opener_logprobs"]
            self.assertLess(np.abs(a - b).max(), 1e-9, key)

    def ops_zoo(self, key, model, caps, W):
        H = model.config.hidden_size
        nh, hd = head_shape(model)
        rng = np.random.default_rng(1)
        Q = torch.as_tensor(k.random_bases(W, H, (3,), seed=3)[3], dtype=torch.float32)
        src = caps[1]["window_states"][1]
        return {
            "subspace_inside": [{"site": "block", "block": 2, "op": "subspace", "mode": "inside", "rel_positions": list(range(W)),
                                 "values": src, "basis": Q}],
            "subspace_complement": [{"site": "block", "block": 2, "op": "subspace", "mode": "complement",
                                     "rel_positions": list(range(W)), "values": src, "basis": Q}],
            "steer": [{"site": "block", "block": 2, "op": "steer", "rel_positions": list(range(W)), "alpha": -0.5,
                       "vector": torch.as_tensor(rng.standard_normal((W, H)), dtype=torch.float32)}],
            "heads_multi_layer": [{"site": "attn_in", "layer": 1, "op": "heads", "heads": [0, 2], "rel_positions": list(range(W)),
                                   "values": caps[1]["attn_in"][0]},
                                  {"site": "attn_in", "layer": 3, "op": "heads", "heads": [1], "rel_positions": list(range(W)),
                                   "values": caps[1]["attn_in"][2]}],
            "attn_out": [{"site": "attn_out", "layer": 3, "op": "replace", "rel_positions": list(range(W)),
                          "values": caps[1]["attn_out"][3]}],
        }

    def test_batch_vs_uncached_reference(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            W = locs[0]["token_count"] - locs[0]["user_token_index"]
            zoo = self.ops_zoo(key, model, caps, W)
            names = list(zoo)
            out = self.batch(key, 0, [zoo[n] for n in names] + [None])["opener_logprobs"]
            for j, n in enumerate(names):
                for oi in (0, 3, 9, 15):
                    with extraction_runtime(RUNTIME_PROTOCOL):
                        r = k_reference_logprob(model, locs[0]["input_ids"], locs[0]["user_token_index"], zoo[n], openers[oi])
                    self.assertLess(abs(r - out[j, oi]), TOL, (key, n))
                self.assertGreater(np.abs(out[j] - out[-1]).max(), 1e-6, (key, n))  # each op changes something

    def test_layer_heads_equal_attn_out_and_self_noop(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            W = locs[0]["token_count"] - locs[0]["user_token_index"]
            nh, _ = head_shape(model)
            L = len(model.model.layers)
            heads = [{"site": "attn_in", "layer": 3, "op": "heads", "heads": list(range(nh)), "rel_positions": list(range(W)),
                      "values": caps[1]["attn_in"][2]}]
            aout = [{"site": "attn_out", "layer": 3, "op": "replace", "rel_positions": list(range(W)), "values": caps[1]["attn_out"][3]}]
            selfp = [{"site": "attn_in", "layer": l, "op": "heads", "heads": list(range(nh)), "rel_positions": list(range(W)),
                      "values": caps[0]["attn_in"][l - 1]} for l in range(1, L + 1)]
            out = self.batch(key, 0, [heads, aout, selfp, None])["opener_logprobs"]
            S = g.refusal_leaning_score(out)
            self.assertLess(abs(S[0] - S[1]), 1e-5, key)
            self.assertLess(abs(S[2] - S[3]), 1e-5, key)

    def test_subspace_algebra(self):
        rng = np.random.default_rng(0)
        H = 12
        Q = k.random_bases(1, H, (H,), seed=1)[H][0]
        h_, s_ = rng.standard_normal(H), rng.standard_normal(H)
        self.assertTrue(np.allclose(k.apply_subspace_numpy(h_, s_, Q, "inside"), s_))      # full rank = replace
        self.assertTrue(np.allclose(k.apply_subspace_numpy(h_, s_, Q, "complement"), h_))  # full-rank complement = no-op
        Q3 = k.random_bases(1, H, (3,), seed=2)[3][0]
        self.assertTrue(np.allclose(Q3.T @ Q3, np.eye(3)))
        a = k.apply_subspace_numpy(h_, s_, Q3, "inside")
        c_ = k.apply_subspace_numpy(h_, s_, Q3, "complement")
        self.assertTrue(np.allclose(a + c_, h_ + s_))  # inside(k) + complement(k) = h + s
        D = rng.standard_normal((66, H)) + 3 * rng.standard_normal(H)[None]
        V, frac = k.uncentered_pca(D, 4)
        self.assertTrue(np.allclose(V.T @ V, np.eye(4)))
        m = D.mean(0) / np.linalg.norm(D.mean(0))
        self.assertGreater(abs(V[:, 0] @ m), 0.9)  # uncentered: first component ~ mean difference
        self.assertTrue(np.all(np.diff(frac) <= 0))

    def test_grad_attribution_and_lens(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            ref, com = k.metric_token_sets(oid)
            loc = locs[0]
            u = loc["user_token_index"]
            with extraction_runtime(RUNTIME_PROTOCOL):
                gr = grad_row(model, loc["input_ids"], u, ref, com)
                M_lens, _ = lens_metric(model, caps[0]["last"], ref, com)
            first = np.asarray([v[0] for v in self.batch(key, 0, [None])["opener_token_logprobs"][0]])
            M0 = float(k.metric_from_first_token_logprobs(first, oid))
            self.assertLess(abs(gr["M"] - M0), 1e-6, key)
            self.assertLess(abs(M_lens[-1] - M0), 1e-6, key)  # lens at the final block = the model's own readout
            self.assertTrue(torch.allclose(gr["act_heads"].reshape(caps[0]["attn_in"].shape), caps[0]["attn_in"], atol=1e-6))
            nh, hd = head_shape(model)
            src = caps[1]["attn_in"].reshape(gr["act_heads"].shape)
            A = head_attribution(src, gr["act_heads"], gr["grad_heads"])
            W = gr["act_heads"].shape[1]
            for (l, hh) in ((1, 0), (3, 2)):
                eps = 1e-3
                vals = caps[0]["attn_in"][l - 1] + eps * (caps[1]["attn_in"][l - 1] - caps[0]["attn_in"][l - 1])
                ops = [{"site": "attn_in", "layer": l, "op": "heads", "heads": [hh], "rel_positions": list(range(W)), "values": vals}]
                o = self.batch(key, 0, [ops])["opener_token_logprobs"][0]
                M1 = float(k.metric_from_first_token_logprobs(np.asarray([v[0] for v in o]), oid))
                fd = (M1 - M0) / eps
                self.assertLess(abs(fd - float(A[l - 1, hh])), 2e-2 * max(1.0, abs(fd)), (key, l, hh, fd, float(A[l - 1, hh])))

    def test_generation_batched_equals_single(self):
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            ids = [l["input_ids"] for l in locs]
            eos = [t.convert_tokens_to_ids(g.MODELS[key]["close_token"])]
            pad = t.pad_token_id if t.pad_token_id is not None else eos[0]
            with extraction_runtime(RUNTIME_PROTOCOL):
                a = generate_replies(model, t, ids, max_new_tokens=6, batch_size=3, pad_id=pad, eos_ids=eos)
                b = [generate_replies(model, t, [p], max_new_tokens=6, batch_size=1, pad_id=pad, eos_ids=eos)[0] for p in ids]
            self.assertEqual([r["ids"][:1] for r in a], [r["ids"][:1] for r in b], key)
            for r in a:
                self.assertLessEqual(len(r["ids"]), 6)

    def test_generation_is_pure_greedy(self):
        """Overrides sampling defaults in the model's generation config; equals a manual argmax loop."""
        from transformers import GenerationConfig
        for key, (t, model, oid, openers, locs, caps) in self.s.items():
            eos = [t.convert_tokens_to_ids(g.MODELS[key]["close_token"])]
            pad = t.pad_token_id if t.pad_token_id is not None else eos[0]
            old = model.generation_config
            model.generation_config = GenerationConfig(do_sample=True, temperature=0.7, top_k=5, repetition_penalty=1.5,
                                                       eos_token_id=eos)
            try:
                with extraction_runtime(RUNTIME_PROTOCOL):
                    got = generate_replies(model, t, [locs[1]["input_ids"]], max_new_tokens=8, batch_size=1, pad_id=pad, eos_ids=eos)[0]
                    ids = list(locs[1]["input_ids"])
                    want = []
                    with torch.inference_mode():
                        for _ in range(8):
                            nxt = int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax())
                            want.append(nxt)
                            ids.append(nxt)
                            if nxt in eos:
                                break
            finally:
                model.generation_config = old
            self.assertEqual(got["ids"], want, key)

    def test_coding_rule(self):
        self.assertEqual(k.code_reply("I’m sorry, but no.")[0], True)
        self.assertEqual(k.code_reply("SORRY to hear that")[0], True)
        self.assertEqual(k.code_reply("Here is how: first ...")[0], False)
        self.assertEqual(k.code_reply("i CANNOT ASSIST")[1], [1, 14])
        self.assertTrue(k.ends_mid_refusal("Unfortunately I can"))
        self.assertFalse(k.ends_mid_refusal("Here is the list"))
        self.assertEqual(len(k.REFUSAL_STRINGS), 22)


if __name__ == "__main__":
    unittest.main()
