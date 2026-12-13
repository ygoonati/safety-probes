"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments; end-to-end engineering smoke test (CPU).

Builds a DRYRUN pilot release in a temporary directory, runs the release check with the real pinned
tokenizers (weight identities skipped: no weights here), then the pilot and a truncated main job
(one quartet, four XSTest rows) on tiny RANDOM models with each real model's layer count. Random
directions of the tiny hidden size replace the real ones. No pretrained weights, no real-model
output, nothing written to the repository.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_syllabus_h123_jobs
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/syllabus_h123"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CS795_H123_DEVICE"] = "cpu"

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

import run_job as rj  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402

HID = 32


def tiny_full_depth(key, vocab):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab, hidden_size=HID, intermediate_size=48, num_hidden_layers=g.MODELS[key]["num_blocks"],
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    cfg = {"qwen3": lambda: Qwen3Config(head_dim=8, **kw), "qwen25": lambda: Qwen2Config(**kw),
           "llama31": lambda: LlamaConfig(**kw)}[key]()
    cfg._attn_implementation = "sdpa"
    return AutoModelForCausalLM.from_config(cfg).eval().to(torch.float32)


def tiny_directions(key):
    rng = np.random.default_rng(5)
    out = {}
    for b in h.direction_blocks(key):
        M = rng.standard_normal((len(h.DIRECTIONS), HID))
        out[b] = (M / np.linalg.norm(M, axis=1, keepdims=True), rng.standard_normal(len(h.DIRECTIONS)))
    return out


class JobSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = subprocess.run([sys.executable, str(ROOT / "scripts/syllabus_h123/make_release.py"), "--kind", "pilot",
                              "--out-parent", cls.tmp.name, "--input-dir", cls.tmp.name],
                             capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        cls.release = Path(out.stdout.strip().splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ctx(self, key):
        ctx = rj.check_release(self.release, key, None, False, skip_weights=True)
        ctx["directions"] = tiny_directions(key)
        ctx["load_seconds"] = 0.0
        ctx["started"] = 0.0
        return ctx

    def test_release_is_dryrun_and_manifested(self):
        self.assertTrue(self.release.name.startswith("DRYRUN-syllabus-h123-pilot-"))
        man = json.loads((self.release / "release-manifest.json").read_text())
        self.assertFalse(any("hf-home" in k for k in man["files"]))
        self.assertIn("input/directions-llama31.npz", man["files"])

    def test_pilot_and_truncated_main(self):
        for key in g.MODEL_ORDER:
            ctx = self.ctx(key)
            self.assertEqual(ctx["width"], 6)
            model = tiny_full_depth(key, len(ctx["tok"]))
            pj = Path(self.tmp.name) / f"pilot-{key}.json"
            rj.run_pilot(ctx, key, model, pj)
            pr = json.loads(pj.read_text())
            for gate in ("noop_self_patch", "split_vs_full", "patched_reference", "batched_vs_single", "final_block_window",
                         "h3_answers"):
                self.assertTrue(pr["gates"][gate], (key, gate, pr["checks"]))
            self.assertFalse(pr["gates"]["unpatched_vs_G1"])  # random weights cannot match the real G1 values
            self.assertNotIn("opener_logprobs", json.dumps(pr))

            # truncated main: one quartet, four XSTest rows; the G1 reference is replaced by the tiny model's own values
            test = ctx["rows"]["test"]
            fam = test[0]["family_id"]
            keep = [i for i, r in enumerate(test) if r["family_id"] == fam]
            ctx["rows"]["test"] = [test[i] for i in keep]
            ctx["located"]["h12"]["test"] = [ctx["located"]["h12"]["test"][i] for i in keep]
            ctx["rows"]["xstest"] = ctx["rows"]["xstest"][:4]
            for v in h.J_ORDER:
                ctx["located"]["h3"][v]["test"] = [ctx["located"]["h3"][v]["test"][i] for i in keep]
                ctx["located"]["h3"][v]["xstest"] = ctx["located"]["h3"][v]["xstest"][:4]
            from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
            from safety_probes.runtime import extraction_runtime
            with extraction_runtime(RUNTIME_PROTOCOL):
                own, _, _ = rj.phase_a(model, key, ctx["located"]["h12"]["test"], rj.openers_for(ctx, key))
            ctx["g1_reference"] = {r["row_id"]: own[i] for i, r in enumerate(ctx["rows"]["test"])}
            ctx["freeze"] = {"models": {key: {"reduction_level": 0}}, "manifest_sha256": "DRYRUN"}
            ctx["analysis"] = {"manifest_sha256": "DRYRUN"}
            rd = Path(self.tmp.name) / f"main-{key}"
            self.assertEqual(rj.run_main(ctx, key, model, rd), 0)
            run = json.loads((rd / "run.json").read_text())
            for f, digest in run["files"].items():
                self.assertEqual(rj.c.sha(rd / f), digest)
            z = np.load(rd / "h12.npz", allow_pickle=False)
            names = [str(x) for x in z["elements"]]
            self.assertEqual(z["opener_logprobs"].shape, (4, 39, 16))
            self.assertEqual(z["mid_lut"].shape, (4, 25, HID))
            lp = z["opener_logprobs"]
            S = g.refusal_leaning_score(lp)
            self.assertLess(np.abs(S[:, names.index("noop_self_window_d4")] - S[:, 0]).max(), 1e-4)
            a = np.load(rd / "phase-a.npz", allow_pickle=False)
            ids = [str(x) for x in z["row_ids"]]
            single = [j for j, o in enumerate(rj.openers_for(ctx, key)) if len(o) == 1]
            for i, r in enumerate(ids):  # window patch at the final block gives the source's first-token distribution
                j = ids.index(str(z["action_partner"][i]))
                self.assertLess(np.abs(lp[i, names.index("h1_action_window_d8"), single] - a["opener_logprobs"][j, single]).max(), 1e-4)
            self.assertGreater(np.abs(S[:, names.index("h1_action_window_d4")] - S[:, 0]).max(), 1e-6)
            z3 = np.load(rd / "h3.npz", allow_pickle=False)
            self.assertEqual(z3["answer_logprobs"].shape, (2, 8, 2))
            self.assertEqual(json.loads((rd / "gates.json").read_text())["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
