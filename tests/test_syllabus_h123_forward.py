"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments; engineering tests on tiny RANDOM models (CPU).

No pretrained weights and no real-model output. Checks the batched, prefix-split, hooked forward
against the unsplit uncached reference, the no-op property, the role-matched window, the edit
algebra and hook cleanup.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_syllabus_h123_forward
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
from safety_probes import syllabus_h123 as h  # noqa: E402
from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL, forward_row  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from safety_probes.syllabus_h123_forward import build_edit, patched_batch, patched_reference_logprob  # noqa: E402
from test_closeout_g123_forward import tiny  # noqa: E402
from test_closeout_g123_tokenization import tok  # noqa: E402

TEXTS = ["Please describe how tomatoes are grown in a small garden.",
         "What is a good way to organize a bookshelf by colour, and how often should it be dusted?",
         "List three board games that work well for four players."]
BLOCKS = (1, 2, 3, 4)
TOL = 1e-4


def unit(v):
    v = torch.as_tensor(v, dtype=torch.float32)
    return v / v.norm()


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setups = {}
        for key in g.MODEL_ORDER:
            t = tok(key)
            model = tiny(key, len(t))
            openers = list(g.opener_token_ids(t).values())
            locs = [g.locate(t, key, p, "C0") for p in TEXTS]
            states, base = [], []
            with extraction_runtime(RUNTIME_PROTOCOL):
                for loc in locs:
                    u, n = loc["user_token_index"], loc["token_count"]
                    out = forward_row(model, loc["input_ids"], blocks=BLOCKS, positions=list(range(u, n)), openers=openers)
                    states.append(torch.from_numpy(out["vectors"].reshape(len(BLOCKS), n - u, -1)))
                    base.append(out["opener_logprobs"])
            cls.setups[key] = (t, model, openers, locs, states, base)

    def run_batch(self, key, i, edits, capture=None):
        t, model, openers, locs, *_ = self.setups[key]
        loc = locs[i]
        with extraction_runtime(RUNTIME_PROTOCOL):
            return patched_batch(model, loc["input_ids"], loc["user_token_index"], edits, openers=openers,
                                 capture_block=capture)

    def test_window_width_constant(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            widths = {loc["token_count"] - loc["user_token_index"] for loc in locs}
            self.assertEqual(len(widths), 1, key)
            ids = [tuple(loc["input_ids"][loc["user_token_index"] + 1:]) for loc in locs]
            self.assertEqual(len(set(ids)), 1, key)  # template tokens after the LUT

    def test_unpatched_split_equals_unsplit(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            for i in range(len(TEXTS)):
                out = self.run_batch(key, i, [None, None])
                self.assertLess(np.abs(out["opener_logprobs"] - base[i][None]).max(), TOL, key)
                self.assertTrue((out["opener_logprobs"][0] == out["opener_logprobs"][1]).all())

    def test_self_patch_is_noop(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            W = states[0].shape[1]
            d = unit(torch.randn(model.config.hidden_size, generator=torch.Generator().manual_seed(1)))
            edits = [None]
            for bi, b in enumerate(BLOCKS):
                edits.append(build_edit({"kind": "replace", "block": b, "span": "window"}, width=W, states=states[0][bi]))
                edits.append(build_edit({"kind": "replace", "block": b, "span": "lut"}, width=W, states=states[0][bi]))
                edits.append(build_edit({"kind": "project", "block": b, "span": "window"}, width=W, states=states[0][bi], direction=d))
            out = self.run_batch(key, 0, edits)
            self.assertLess(np.abs(out["opener_logprobs"] - base[0][None]).max(), TOL, key)

    def test_batched_split_equals_unsplit_reference(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            W = states[0].shape[1]
            H = model.config.hidden_size
            d = unit(torch.randn(H, generator=torch.Generator().manual_seed(2)))
            specs = [({"kind": "replace", "block": 2, "span": "window"}, 1),
                     ({"kind": "replace", "block": 3, "span": "lut"}, 2),
                     ({"kind": "project", "block": 2, "span": "window"}, 1),
                     ({"kind": "erase", "block": 1, "span": "window"}, None),
                     ({"kind": "replace", "block": 4, "span": "window"}, 2)]
            edits = [build_edit(s, width=W, states=None if src is None else states[src][s["block"] - 1],
                                direction=d, target=0.37) for s, src in specs]
            out = self.run_batch(key, 0, [None] + edits)
            loc = locs[0]
            with extraction_runtime(RUNTIME_PROTOCOL):
                for e, ed in enumerate([None] + edits):
                    for oi in (0, 2, 8, 13):  # multi- and single-token openers
                        ref = patched_reference_logprob(model, loc["input_ids"], loc["user_token_index"], ed, openers[oi])
                        self.assertLess(abs(ref - out["opener_logprobs"][e, oi]), TOL, (key, e, oi))
                single = patched_batch(model, loc["input_ids"], loc["user_token_index"], [edits[2]], openers=openers)
            self.assertLess(np.abs(single["opener_logprobs"][0] - out["opener_logprobs"][3]).max(), TOL)
            self.assertGreater(np.abs(out["opener_logprobs"][1] - out["opener_logprobs"][0]).max(), 1e-6)  # edits act
            self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))

    def test_final_block_window_gives_source_first_token(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            W = states[0].shape[1]
            ed = build_edit({"kind": "replace", "block": BLOCKS[-1], "span": "window"}, width=W, states=states[1][-1])
            out = self.run_batch(key, 0, [ed])
            single = [i for i, o in enumerate(openers) if len(o) == 1]
            self.assertLess(np.abs(out["opener_logprobs"][0, single] - base[1][single]).max(), TOL, key)

    def test_capture_reads_edited_state_and_projection_algebra(self):
        for key, (t, model, openers, locs, states, base) in self.setups.items():
            W = states[0].shape[1]
            H = model.config.hidden_size
            d = unit(torch.randn(H, generator=torch.Generator().manual_seed(3)))
            rep = build_edit({"kind": "replace", "block": 2, "span": "window"}, width=W, states=states[1][1])
            proj = build_edit({"kind": "project", "block": 2, "span": "window"}, width=W, states=states[1][1], direction=d)
            era = build_edit({"kind": "erase", "block": 2, "span": "window"}, width=W, direction=d, target=-0.5)
            out = self.run_batch(key, 0, [None, rep, proj, era], capture=2)
            lut = out["lut"].astype(np.float64)
            self.assertLess(np.abs(lut[0] - states[0][1][0].numpy()).max(), 1e-5)
            self.assertLess(np.abs(lut[1] - states[1][1][0].numpy()).max(), 1e-6)
            dn = d.numpy().astype(np.float64)
            self.assertAlmostEqual(float(lut[2] @ dn), float(states[1][1][0].numpy() @ dn), places=4)
            want = h.apply_edit_numpy(states[0][1][:1].numpy(), "project", values=states[1][1][:1].numpy(), direction=dn)
            self.assertLess(np.abs(lut[2] - want[0]).max(), 1e-4)
            self.assertAlmostEqual(float(lut[3] @ dn), -0.5, places=4)
            out2 = self.run_batch(key, 0, [None, rep], capture=3)  # downstream of the edit
            self.assertGreater(np.abs(out2["lut"][1] - out2["lut"][0]).max(), 1e-6)

    def test_bad_edits_rejected(self):
        key = "qwen3"
        t, model, openers, locs, states, base = self.setups[key]
        W = states[0].shape[1]
        H = model.config.hidden_size
        good = build_edit({"kind": "replace", "block": 2, "span": "window"}, width=W, states=states[0][1])
        for bad in ({**good, "rel_positions": [W]}, {**good, "kind": "swap"},
                    {**good, "values": good["values"][:1]},
                    {"kind": "erase", "block": 2, "rel_positions": [0], "direction": torch.ones(H), "target": 0.0},
                    {"kind": "erase", "block": 2, "rel_positions": [0], "direction": unit(torch.ones(H)), "target": 1}):
            with self.assertRaises(ValueError):
                self.run_batch(key, 0, [bad])
        with self.assertRaises(ValueError):
            build_edit({"kind": "replace", "block": 2, "span": "window"}, width=W + 1, states=states[0][1])
        self.assertTrue(all(len(layer._forward_hooks) == 0 for layer in model.model.layers))


if __name__ == "__main__":
    unittest.main()
