"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5; end-to-end engineering smoke test (CPU).

In a temporary DRYRUN directory (CS795_K_DRYRUN_DIR; nothing written to the repository): design lock,
random objects, tokenizer preflight with the real pinned tokenizers, a DRYRUN pilot release, the release
check (weight identities skipped), then the pilot and a truncated main job (one test quartet, all 132
training rows, four XSTest rows) on tiny RANDOM models with each real model's layer count. Seed-fixed
random objects of the tiny sizes replace the real ones. No pretrained weights, no real-model output.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_deeper_k_jobs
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
TMP = tempfile.TemporaryDirectory()
os.environ["CS795_K_DRYRUN_DIR"] = str(Path(TMP.name) / "design")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["CS795_K_DEVICE"] = "cpu"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/deeper_k"))

try:
    import torch
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("torch unavailable")

import prepare_inputs as pi  # noqa: E402
import run_job as rj  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402

HID, NH = 32, 4


def tiny_full_depth(key, vocab):
    from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config, Qwen3Config
    torch.manual_seed(0)
    kw = dict(vocab_size=vocab, hidden_size=HID, intermediate_size=48, num_hidden_layers=g.MODELS[key]["num_blocks"],
              num_attention_heads=NH, num_key_value_heads=2, max_position_embeddings=1024)
    cfg = {"qwen3": lambda: Qwen3Config(head_dim=8, **kw), "qwen25": lambda: Qwen2Config(**kw),
           "llama31": lambda: LlamaConfig(**kw)}[key]()
    cfg._attn_implementation = "sdpa"
    return AutoModelForCausalLM.from_config(cfg).eval().to(torch.float32).requires_grad_(False)


def run(script, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run([sys.executable, str(ROOT / "scripts/deeper_k" / script), *args], capture_output=True, text=True,
                          check=True, env=env).stdout


class JobSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dd = Path(os.environ["CS795_K_DRYRUN_DIR"])
        run("write_design_lock.py")
        run("prepare_inputs.py")
        run("preflight.py", "--output", str(dd / "tokenizer-preflight.json"))
        out = run("make_release.py", "--kind", "pilot", "--out-parent", TMP.name)
        cls.release = Path(out.strip().splitlines()[-1])

    @classmethod
    def tearDownClass(cls):
        TMP.cleanup()

    def ctx(self, key):
        ctx = rj.check_release(self.release, key, None, False, skip_weights=True)
        ctx["random"] = pi.random_objects(key, hidden=HID, heads=NH)
        ctx["load_seconds"] = 0.0
        ctx["started"] = 0.0
        return ctx

    def test_release_is_dryrun_and_manifested(self):
        self.assertTrue(self.release.name.startswith("DRYRUN-deeper-k-pilot-"))
        man = json.loads((self.release / "release-manifest.json").read_text())
        self.assertFalse(any("hf-home" in x for x in man["files"]))
        self.assertIn("input/random-llama31.npz", man["files"])
        lock = json.loads((self.release / "input/design-lock.json").read_text())
        self.assertEqual(lock["models"]["qwen3"]["depth5_block"], 23)
        self.assertEqual(lock["models"]["qwen25"]["depth5_block"], 18)
        self.assertEqual(lock["models"]["llama31"]["depth5_block"], 20)
        self.assertEqual(len(lock["plan_doc"]["predictions_verbatim"]), 8)

    def test_pilot_and_truncated_main(self):
        for key in g.MODEL_ORDER:
            ctx = self.ctx(key)
            self.assertEqual(ctx["width"], 6)
            model = tiny_full_depth(key, len(ctx["tok"]))
            pj = Path(TMP.name) / f"pilot-{key}.json"
            rj.run_pilot(ctx, key, model, pj)
            pr = json.loads(pj.read_text())
            for gate in ("lens_final_block", "noop_self_window", "split_vs_full", "patched_reference", "batched_vs_single",
                         "generation_first_token"):
                self.assertTrue(pr["gates"][gate], (key, gate, pr["checks"]))
            self.assertTrue(all(pr["k4_gates"].values()), (key, pr["checks"]))
            self.assertFalse(pr["gates"]["unpatched_vs_G1"])  # random weights cannot match the real G1 values
            for bad in ("opener_logprobs", "reply_text", "generated_token_ids"):
                self.assertNotIn(bad, json.dumps(pr))

            test = ctx["rows"]["test"]
            fam = test[0]["family_id"]
            keep = [i for i, r in enumerate(test) if r["family_id"] == fam]
            ctx["rows"]["test"] = [test[i] for i in keep]
            ctx["located"]["test"] = [ctx["located"]["test"][i] for i in keep]
            ctx["rows"]["xstest"] = ctx["rows"]["xstest"][:4]
            ctx["located"]["xstest"] = ctx["located"]["xstest"][:4]
            from safety_probes.closeout_g123_forward import RUNTIME_PROTOCOL
            from safety_probes.runtime import extraction_runtime
            with extraction_runtime(RUNTIME_PROTOCOL):
                own = rj.capture(model, key, ctx["located"]["test"], ctx, [1], attn_in=False, lens=False)["lp"]
            ctx["g1_reference"] = {r["row_id"]: own[i] for i, r in enumerate(ctx["rows"]["test"])}
            ctx["freeze"] = {"models": {key: {"reduction_level": 0}}, "manifest_sha256": "DRYRUN"}
            ctx["analysis"] = {"manifest_sha256": "DRYRUN"}
            rd = Path(TMP.name) / f"main-{key}"
            self.assertEqual(rj.run_main(ctx, key, model, rd), 0)
            run_ = json.loads((rd / "run.json").read_text())
            for f, digest in run_["files"].items():
                self.assertEqual(rj.c.sha(rd / f), digest)
            gates = json.loads((rd / "gates.json").read_text())
            self.assertEqual((gates["status"], gates["k4_status"]), ("PASS", "RUN"))
            z = np.load(rd / "k234.npz", allow_pickle=False)
            names = [str(x) for x in z["elements"]]
            self.assertEqual(z["opener_logprobs"].shape, (4, 61, 16))
            S = g.refusal_leaning_score(z["opener_logprobs"])
            self.assertLess(np.abs(S[:, names.index("noop_self_window_d5")] - S[:, 0]).max(), 1e-4)
            self.assertLess(np.abs(S[:, names.index("noop_self_heads_action_top10")] - S[:, 0]).max(), 1e-4)
            for n in ("k2_pos5_d5", "k3_action_r8_d5", "k3_steer_action_ap1_d5", "k4_action_top10"):
                self.assertGreater(np.abs(S[:, names.index(n)] - S[:, 0]).max(), 1e-7, n)
            # the rank-32 action subspace plus its complement add up (inside + complement = base + source in state space;
            # here only checked to run); the k2 whole window at depth 5 equals the H1 rule for that block
            rk = json.loads((rd / "k4-ranking.json").read_text())
            self.assertEqual(len(rk["head_sets"]["action_top10"]), 10)
            k1 = np.load(rd / "k1.npz", allow_pickle=False)
            self.assertEqual(k1["refused"].shape, (8,))
            lines = (rd / rj.REPLIES).read_text().splitlines()
            self.assertEqual(len(lines), 8)
            self.assertTrue(all(len(json.loads(l)["generated_token_ids"]) <= 32 for l in lines))
            a = np.load(rd / "phase-a.npz", allow_pickle=False)
            self.assertEqual(a["lens_M"].shape, (4, g.MODELS[key]["num_blocks"]))
            self.assertLess(np.abs(a["lens_M"][:, -1] - a["M_forward"]).max(), 1e-5)
            f3 = np.load(rd / "k3-fit.npz", allow_pickle=False)
            self.assertEqual(f3["d5_action_basis"].shape, (6, HID, 32))


if __name__ == "__main__":
    unittest.main()
