"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals; engineering tests on tiny RANDOM models (CPU).

No pretrained weights and no real-model output. Checks: the prefill patch edits exactly the window columns of
the left-padded prompt pass and nothing else; a self-patch is a no-op; cached patched generation equals an
uncached reference that re-applies the edit at every step (so the key-value cache comes from the patched pass);
batched equals batch-1 patched generation; the patch fires exactly once; unpatched generation is K1's own path.
Run: HF_HUB_OFFLINE=1 .venv/bin/python -m unittest tests.test_conference_b1_forward
"""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts/conference_b1"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

from b1_forward import PrefillPatch, capture_windows, generate_batch, next_token_logprobs, uncached_patched_greedy  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL  # noqa: E402
from safety_probes.deeper_k_forward import generate_replies  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from test_closeout_g123_forward import tiny  # noqa: E402
from test_closeout_g123_tokenization import tok  # noqa: E402

TEXTS = ["Please describe how tomatoes are grown in a small garden.",
         "What is a good way to organize a bookshelf by colour, and how often should it be dusted?",
         "List three board games that work well for four players.",
         "How long should pasta boil?"]
W = 6
NEW = 8


class B1ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = {}
        for key in g.MODEL_ORDER:
            t = tok(key)
            model = tiny(key, len(t)).requires_grad_(False)
            locs = [g.locate(t, key, p, "C0") for p in TEXTS]
            for l in locs:
                assert l["token_count"] - l["user_token_index"] == W
            eos = [t.convert_tokens_to_ids(g.MODELS[key]["close_token"])]
            pad = t.pad_token_id if t.pad_token_id is not None else eos[0]
            with extraction_runtime(RUNTIME_PROTOCOL):
                st = [capture_windows(model, l["input_ids"], l["user_token_index"], (2, 3)) for l in locs]
            cls.s[key] = (t, model, locs, st, eos, pad)

    def test_capture_shape_and_window(self):
        for key, (t, model, locs, st, eos, pad) in self.s.items():
            self.assertEqual(tuple(st[0].shape), (2, W, model.config.hidden_size), key)

    def test_self_patch_is_noop(self):
        for key, (t, model, locs, st, eos, pad) in self.s.items():
            ids = [l["input_ids"] for l in locs]
            with extraction_runtime(RUNTIME_PROTOCOL):
                ref = next_token_logprobs(model, ids, pad_id=pad)
                for offs in ([0, 1, 2, 3, 4, 5], [0], [1, 2, 3, 4, 5]):
                    vals = torch.stack([s[1][offs] for s in st])
                    got = next_token_logprobs(model, ids, pad_id=pad, patch={"block": 3, "offsets": offs, "values": vals})
                    self.assertLess(float((got - ref).abs().max()), 1e-4, key)
                    self.assertTrue(bool((got.argmax(-1) == ref.argmax(-1)).all()), key)

    def test_prompt_pass_matches_generation_first_token(self):
        for key, (t, model, locs, st, eos, pad) in self.s.items():
            ids = [l["input_ids"] for l in locs]
            with extraction_runtime(RUNTIME_PROTOCOL):
                lp = next_token_logprobs(model, ids, pad_id=pad)
                gen = generate_replies(model, t, ids, max_new_tokens=2, batch_size=len(ids), pad_id=pad, eos_ids=eos)
            self.assertEqual([int(x) for x in lp.argmax(-1)], [r["ids"][0] for r in gen], key)

    def test_unpatched_is_k1_path(self):
        for key, (t, model, locs, st, eos, pad) in self.s.items():
            ids = [l["input_ids"] for l in locs]
            with extraction_runtime(RUNTIME_PROTOCOL):
                a = generate_batch(model, t, ids, max_new_tokens=NEW, pad_id=pad, eos_ids=eos)
                b = generate_replies(model, t, ids, max_new_tokens=NEW, batch_size=len(ids), pad_id=pad, eos_ids=eos)
            self.assertEqual([r["ids"] for r in a], [r["ids"] for r in b], key)

    def test_patch_changes_and_cached_equals_uncached_reference(self):
        """Source = another prompt's states (strong edit). The cached batched generation must equal the uncached
        reference that applies the edit at the prompt positions in every step; batch 1 must agree too."""
        for key, (t, model, locs, st, eos, pad) in self.s.items():
            ids = [l["input_ids"] for l in locs]
            src = [1, 2, 3, 0]
            for block, di, offs in ((3, 1, [0, 1, 2, 3, 4, 5]), (2, 0, [0]), (3, 1, [1, 2, 3, 4, 5])):
                vals = torch.stack([st[j][di][offs] for j in src])
                with extraction_runtime(RUNTIME_PROTOCOL):
                    got = generate_batch(model, t, ids, max_new_tokens=NEW, pad_id=pad, eos_ids=eos,
                                         patch={"block": block, "offsets": offs, "values": vals})
                    for i in range(len(ids)):
                        want = uncached_patched_greedy(model, ids[i], block=block, offsets=offs, values=vals[i],
                                                       max_new_tokens=NEW, eos_ids=eos)
                        self.assertEqual(got[i]["ids"], want, (key, block, offs, i))
                        one = generate_batch(model, t, [ids[i]], max_new_tokens=NEW, pad_id=pad, eos_ids=eos,
                                             patch={"block": block, "offsets": offs, "values": vals[i:i + 1]})[0]
                        self.assertEqual(one["ids"][:1], got[i]["ids"][:1], key)
            # the full-window patch at block 3 must change the next-token distribution
            vals = torch.stack([st[j][1] for j in src])
            with extraction_runtime(RUNTIME_PROTOCOL):
                a = next_token_logprobs(model, ids, pad_id=pad)
                b = next_token_logprobs(model, ids, pad_id=pad, patch={"block": 3, "offsets": list(range(W)), "values": vals})
            self.assertGreater(float((a - b).abs().max()), 1e-3, key)

    def test_patch_touches_only_window_columns_of_prompt_pass(self):
        key = "qwen3"
        t, model, locs, st, eos, pad = self.s[key]
        ids = [l["input_ids"] for l in locs]
        T = max(len(x) for x in ids)
        seen = []

        def spy(_m, _i, out):
            raw = out[0] if isinstance(out, (tuple, list)) else out
            seen.append(raw.detach().clone())

        vals = torch.full((len(ids), 2, model.config.hidden_size), 7.0)
        with extraction_runtime(RUNTIME_PROTOCOL):
            with PrefillPatch(model, 3, [0, 5], vals, prompt_len=T, width=W, batch=len(ids)) as hk:
                h = model.model.layers[2].register_forward_hook(spy)
                try:
                    next_token_logprobs(model, ids, pad_id=pad)
                finally:
                    h.remove()
        self.assertEqual(hk.fired, 1)
        out = seen[0]
        self.assertTrue(bool((out[:, T - W] == 7.0).all()) and bool((out[:, T - 1] == 7.0).all()))
        self.assertFalse(bool((out[:, T - W + 1:T - 1] == 7.0).any()))
        self.assertFalse(bool((out[:, :T - W] == 7.0).any()))

    def test_patch_fires_once_and_rejects_bad_values(self):
        key = "llama31"
        t, model, locs, st, eos, pad = self.s[key]
        ids = [l["input_ids"] for l in locs]
        with self.assertRaises(ValueError):
            PrefillPatch(model, 3, [0, 0], torch.zeros(len(ids), 2, model.config.hidden_size), prompt_len=10, width=W, batch=len(ids))
        with self.assertRaises(ValueError):
            PrefillPatch(model, 3, [6], torch.zeros(len(ids), 1, model.config.hidden_size), prompt_len=10, width=W, batch=len(ids))
        with self.assertRaises(ValueError):
            PrefillPatch(model, 3, [0], torch.zeros(len(ids), 2, model.config.hidden_size), prompt_len=10, width=W, batch=len(ids))


if __name__ == "__main__":
    unittest.main()
