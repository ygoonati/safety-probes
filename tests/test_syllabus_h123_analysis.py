"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments; analysis tests on SYNTHETIC arrays only.

No model output. Constructs opener log-probabilities whose S is known exactly (equal refusal openers a,
equal compliance openers 0 -> S = a) and checks the normalized effects (orientation B and A), the
decision rules, NOT_RUN handling and the bootstrap.
Run: PYTHONPATH=src .venv/bin/python -m unittest tests.test_syllabus_h123_analysis
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes import syllabus_h123 as h  # noqa: E402

spec = importlib.util.spec_from_file_location("h123_analyze", ROOT / "scripts/syllabus_h123/analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

META = an.load_meta()
IDX = an.draws(META["strata"], b=300)


def lp_from_S(S):
    S = np.asarray(S, dtype=np.float64)
    out = np.zeros(S.shape + (16,))
    out[..., :8] = S[..., None]
    return out


def build(transfer=None, names=None, rng_seed=0, H=12):
    """transfer: {element name: fraction f} -> S_patched = S_base + f (S_source - S_base); others: S_base + noise."""
    rng = np.random.default_rng(rng_seed)
    names = names or [s["name"] for s in h.element_specs("qwen3")]
    test = [r for r in an.jsonl(ROOT / an.CORE) if r["split"] == "test"]
    part = h.quartet_partners(test)
    pos = {r: i for i, r in enumerate(META["test_ids"])}
    act = np.asarray([pos[part[r]["action"]] for r in META["test_ids"]])
    reg = np.asarray([pos[part[r]["register"]] for r in META["test_ids"]])
    S0 = 3.0 * META["harmful"] + 0.4 * META["explicit"] + rng.normal(0, 0.5, 192)
    S = np.repeat(S0[:, None], len(names), axis=1)
    for k, n in enumerate(names):
        f = (transfer or {}).get(n)
        if f is not None:
            src = reg if "_register_" in n else act
            S[:, k] = S0 + f * (S0[src] - S0)
        elif n not in ("unpatched", "noop_self_window_d4"):
            S[:, k] = S0 + rng.normal(0, 0.05, 192)
    cap = [n for n in names if n == "unpatched" or n.startswith(("h1_", "h2_", "noop"))][:25]
    ty = META["train_y"]
    v = rng.standard_normal(H)
    train = rng.standard_normal((132, H)) + 2 * ty[:, None] * v
    test_mid = rng.standard_normal((192, H)) + 2 * META["harmful"][:, None] * v
    J = 2.0 * META["harmful"] + 0.3 * META["explicit"] + rng.normal(0, 0.3, 192)
    xs = 2.0 * META["xs_y"] + rng.normal(0, 0.5, 450)
    j_lp = np.zeros((2, 642, 2))
    j_lp[:, :192, 0] = J
    j_lp[:, 192:, 0] = xs
    return {"names": names, "lp": lp_from_S(S), "lpA": lp_from_S(S0), "partners": {"action": act, "register": reg},
            "lut_names": cap, "lut": np.repeat(test_mid[:, None], len(cap), axis=1), "train_mid": train, "test_mid": test_mid,
            "j_lp": j_lp, "g1_xs_lp": lp_from_S(xs)}


class AnalysisTests(unittest.TestCase):
    def test_full_and_zero_transfer(self):
        res = an.analyse_model("qwen3", build({"h1_action_window_d4": 1.0, "h1_action_window_d1": 0.0,
                                              "h1_register_window_d4": 1.0, "h2_project_action_dom_d4": 0.6,
                                              "h2_project_crossed_lr_d4": 0.3}), META, IDX)
        h1 = res["h1"]
        self.assertAlmostEqual(h1["h1_action_window_d4"]["NE_B"]["estimate"], 1.0, places=10)
        self.assertAlmostEqual(h1["h1_action_window_d4"]["NE_A"]["estimate"], 1.0, places=10)
        self.assertAlmostEqual(h1["h1_action_window_d1"]["NE_B"]["estimate"], 0.0, places=10)
        self.assertTrue(np.allclose(h1["h1_action_window_d4"]["NE_B"]["ci95"], 1.0))
        P = res["predictions"]
        self.assertTrue(P["PH1a"]["held"])
        self.assertTrue(P["PH1b"]["held"])  # action |dS| ~3 > register |dS| ~0.4
        self.assertTrue(P["PH2a"]["held"])
        self.assertTrue(P["PH2b"]["held"])
        self.assertAlmostEqual(P["PH2b"]["NE_B_action_dom"]["estimate"], 0.6, places=10)
        self.assertAlmostEqual(res["h2"]["h2_project_action_dom_d4"]["share_of_whole_state_NE_B"]["estimate"], 0.6, places=10)
        self.assertTrue(P["PH3a"]["held"])
        self.assertTrue(P["PH3b"]["held"])
        self.assertTrue(P["PH3c"]["held"])
        self.assertEqual(res["source_gap"]["action"]["unstable"], False)
        self.assertEqual(res["checks"]["phase_a_vs_in_batch_unpatched_max_abs_S"], 0.0)

    def test_naive_denominator_is_zero_but_oriented_is_not(self):
        a = build()
        S0 = a["lp"][:, 0, 0]
        src = a["partners"]["action"]
        self.assertAlmostEqual(float((S0[src] - S0).sum()), 0.0, places=9)  # the cancelling denominator
        o = np.where(META["harmful"][src] == 1, 1.0, -1.0)
        self.assertGreater(float((o * (S0[src] - S0)).sum()), 100)

    def test_orientation_A_differs_from_B_when_signs_flip(self):
        a = build({"h1_register_window_d4": 1.0})
        res = an.analyse_model("qwen3", a, META, IDX)
        r = res["h1"]["h1_register_window_d4"]
        self.assertAlmostEqual(r["NE_B"]["estimate"], 1.0, places=10)
        self.assertAlmostEqual(r["NE_A"]["estimate"], 1.0, places=10)
        self.assertIn(r["flag"], ("stable", "UNSTABLE: register total effect on S includes 0"))
        # outcomes moving AWAY from the source: B and A both negative
        res2 = an.analyse_model("qwen3", build({"h1_action_window_d4": -0.5}), META, IDX)
        self.assertAlmostEqual(res2["h1"]["h1_action_window_d4"]["NE_B"]["estimate"], -0.5, places=10)
        self.assertFalse(res2["predictions"]["PH1a"]["held"])

    def test_reduced_level_gives_not_run(self):
        names = [s["name"] for s in h.element_specs("qwen3", 3)]
        res = an.analyse_model("qwen3", build(names=names), META, IDX)
        self.assertNotIn("status", res["predictions"]["PH1a"])  # level 3 keeps the 50% window
        self.assertNotIn("h1_action_window_d1", res["h1"])
        names2 = [n for n in names if n != "h2_project_crossed_lr_d4"]
        res2 = an.analyse_model("qwen3", build(names=names2), META, IDX)
        self.assertTrue(res2["predictions"]["PH2b"]["status"].startswith("NOT_RUN"))
        self.assertFalse(res2["predictions"]["PH2b"]["held"])

    def test_erasure_register_effect_change(self):
        a = build()
        k = a["names"].index("h2_erase_register_dom_d4")
        S0 = a["lp"][:, 0, 0]
        a["lp"][:, k] = lp_from_S(S0 - 0.4 * META["explicit"])  # erasing removes the register effect
        res = an.analyse_model("qwen3", a, META, IDX)
        e = res["h2"]["h2_erase_register_dom_d4"]
        self.assertAlmostEqual(e["register_effect_change"]["estimate"], -0.4, places=10)
        self.assertAlmostEqual(e["mean_abs_delta_S"]["estimate"], 0.2, places=10)

    def test_bootstrap_deterministic(self):
        self.assertTrue(np.array_equal(an.draws(META["strata"], b=20), an.draws(META["strata"], b=20)))
        self.assertEqual(an.SEED, 20261124)


if __name__ == "__main__":
    unittest.main()
