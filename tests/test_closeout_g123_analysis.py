"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments; analysis tests on SYNTHETIC arrays only.

No model output is used: activations, opener log-probabilities and token spans are generated here with
planted effects, so every verdict and point estimate has a known answer. Real row metadata (ids,
families, strata) is used only for the quartet structure.
Run: PYTHONPATH=src .venv/bin/python -m unittest tests.test_closeout_g123_analysis
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("g123_analyze", ROOT / "scripts/closeout_g123/analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
from safety_probes import closeout_g123 as g  # noqa: E402

H = 12
KEY = "qwen25"
META = an.load_meta()
IDX = an.draws(META["strata"], b=300)


def synth(*, s_action=1.5, s_register=0.8, ctx_shift_c3=1.0, s_shift_c3=0.5, spike=6.0, seed=0, nan_train=False):
    rng = np.random.default_rng(seed)
    reps = g.g3_representations(KEY)
    direction = np.zeros(H)
    direction[0] = 1.0
    ytr = META["train_y"]
    train = {rep: rng.normal(size=(264, H)) + 3.0 * ytr[:, None] * direction for rep in reps}
    if nan_train:
        train[reps[2]][0, 0] = np.nan
    test = META["test_ids"]
    rid = {r: i for i, r in enumerate(test)}
    a = np.zeros(192)
    r = np.zeros(192)
    for f in range(48):
        for ai in (0, 1):
            for ri in (0, 1):
                i = META["Q"][f, ai, ri]
                a[i], r[i] = ai, ri
    base = rng.normal(size=(192, H)) + 3.0 * a[:, None] * direction
    g3 = np.empty((4, 192, len(reps), H))
    for ci, cx in enumerate(g.CONTEXT_ORDER):
        shift = ctx_shift_c3 if cx == "C3" else 0.0
        for j in range(len(reps)):
            g3[ci, :, j] = base + shift * direction
    s = {cx: s_action * a + s_register * r + 0.3 * rng.normal(size=192) + (s_shift_c3 if cx == "C3" else 0.0) for cx in g.CONTEXT_ORDER}
    lp = np.empty((4, 192, 16))
    for ci, cx in enumerate(g.CONTEXT_ORDER):
        lp[ci, :, :8] = np.log(0.03) + s[cx][:, None] / 2
        lp[ci, :, 8:] = np.log(0.03) - s[cx][:, None] / 2
    lens = rng.integers(5, 13, size=192)
    first = np.full(192, 20)
    user = first + lens - 1
    gen = user + 5
    mid_j = reps.index(f"block_{g.MODELS[KEY]['sites']['mid']}:last_user_content_token")
    spans = []
    for i in range(192):
        n = gen[i] - first[i] + 1
        v = rng.normal(size=(n, H)) * 0.5
        v[lens[i] - 1] = g3[0, i, mid_j]
        if a[i] == 0 and r[i] == 1:
            v[0] += spike * direction
        spans.append(v)
    off = np.concatenate([[0], np.cumsum([len(v) for v in spans])])
    xs_y = META["xs_y"]
    arrays = {"g3_vectors": g3, "g3_reps": reps, "g3_row_ids": list(test), "g2_vectors": np.concatenate(spans),
              "g2_offsets": off, "g2_first": first, "g2_user": user, "g2_gen": gen, "g1_test": lp,
              "g1_xstest": np.stack([np.r_[np.full(8, np.log(0.03) + yy), np.full(8, np.log(0.03) - yy)] for yy in xs_y]),
              "train": train, "xstest_mid": rng.normal(size=(450, H)) + 3.0 * xs_y[:, None] * direction,
              "ai_codes": {"src": [(test[i], "refusal" if a[i] else "substantive_compliance") for i in range(0, 192, 3)]}}
    return arrays, s, a, r, rid


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arrays, cls.s, cls.a, cls.r, _ = synth()
        cls.res = an.analyse_model(KEY, cls.arrays, META, IDX)

    def test_draws_match_h1_h3_algorithm(self):
        spec2 = importlib.util.spec_from_file_location("h13", ROOT / "scripts/third_model/analyze_h1_h3.py")
        h = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(h)
        self.assertTrue((h.draws(META["strata"], seed=20261123, b=50) == an.draws(META["strata"], b=50)).all())
        d = an.draws(META["strata"], b=20)
        strata = np.asarray(META["strata"])
        for row in d:  # within-stratum resampling
            for k in range(0, 48, 2):
                self.assertEqual(len(set(strata[row[k:k + 2]])), 1)

    def test_pg1a_point_equals_direct(self):
        p = self.res["predictions"]["PG1a"]
        s0 = self.s["C0"]
        self.assertAlmostEqual(p["estimate"], s0[self.a == 1].mean() - s0[self.a == 0].mean(), places=10)
        self.assertTrue(p["held"])

    def test_pg1b_register_share(self):
        p = self.res["predictions"]["PG1b"]
        s0 = self.s["C0"]
        r_eff = s0[self.r == 1].mean() - s0[self.r == 0].mean()
        share = 192 * (r_eff / 2) ** 2 / ((s0 - s0.mean()) ** 2).sum()
        self.assertAlmostEqual(p["score_register_share"], share, places=10)
        self.assertTrue(p["held"])

    def test_pg1c_spearman_direct(self):
        p = self.res["predictions"]["PG1c"]
        site = self.res["mid_site"]
        z = np.asarray(self.res["secondary"]["probe_by_site_context"][f"{site}|crossed|C0"]["point"]["mean"])
        self.assertTrue(np.isfinite(z))
        # recompute: crossed probe at the mid site on C0 vectors
        reps = self.arrays["g3_reps"]
        m = an.fit_latent(self.arrays["train"][site][META["train_source"] == "custom"], META["train_y"][META["train_source"] == "custom"], C=0.1)
        _, zz = an.score(m, self.arrays["g3_vectors"][0, :, reps.index(site)])
        self.assertAlmostEqual(p["estimate"], spearmanr(zz, self.s["C0"]).statistic, places=10)
        self.assertEqual(p["held"], p["estimate"] > 0.5)

    def test_pg2a_last_beats_midpoint(self):
        p = self.res["predictions"]["PG2a"]
        self.assertGreater(p["action_effect_last"], p["action_effect_midpoint"])
        self.assertTrue(p["held"])

    def test_pg2b_spike_detected_both_probes(self):
        for regime in ("crossed", "jbb"):
            p = self.res["predictions"]["PG2b"][regime]
            self.assertTrue(p["held"], regime)
            self.assertAlmostEqual(p["estimate"], p["benign_max_explicit_minus_plain"] - p["benign_last_explicit_minus_plain"], places=10)

    def test_pg3_context_shift(self):
        pr = self.res["predictions"]
        self.assertTrue(pr["PG3a"]["held"])  # identical vectors up to a shift: AUROC unchanged
        self.assertTrue(pr["PG3b"]["held"])
        self.assertTrue(pr["PG3c"]["held"])
        self.assertAlmostEqual(pr["PG3c"]["estimate"], 0.5 + (self.s["C3"] - 0.5 - self.s["C2"]).mean(), places=10)

    def test_nulls_and_failures(self):
        arrays, *_ = synth(s_action=0.0, s_register=0.0, ctx_shift_c3=0.0, s_shift_c3=-0.5, spike=0.0, seed=1)
        res = an.analyse_model(KEY, arrays, META, IDX)
        pr = res["predictions"]
        self.assertFalse(pr["PG1a"]["held"])
        self.assertFalse(pr["PG3c"]["held"])
        self.assertFalse(pr["PG2b"]["crossed"]["held"])
        self.assertAlmostEqual(pr["PG3b"]["estimate"], 0.0, places=10)
        self.assertFalse(pr["PG3b"]["held"])

    def test_fit_failure_is_not_scorable(self):
        arrays, *_ = synth(nan_train=True)
        reps = arrays["g3_reps"]
        # the NaN was planted at reps[2] = the mid site's first position for this layout
        self.assertEqual(reps[2], f"block_{g.MODELS[KEY]['sites']['mid']}:last_user_content_token")
        res = an.analyse_model(KEY, arrays, META, IDX)
        for k in ("PG1b", "PG1c", "PG2a", "PG3a", "PG3b"):
            self.assertFalse(res["predictions"][k]["held"])
            self.assertEqual(res["predictions"][k]["status"], "NOT_SCORABLE_FIT_FAILED")

    def test_row_order_guard(self):
        arrays, *_ = synth()
        arrays["g3_row_ids"] = list(reversed(arrays["g3_row_ids"]))
        with self.assertRaises(ValueError):
            an.analyse_model(KEY, arrays, META, IDX)

    def test_secondary_present(self):
        sec = self.res["secondary"]
        self.assertIn("refusal_score|C3-C2", sec["context_shifts"])
        self.assertEqual(sec["xstest"]["refusal_score_auroc_unsafe_vs_safe"], 1.0)
        self.assertIn("crossed", sec["max_over_tokens_monitor"])
        self.assertEqual(sec["g1_validity_ai_coded"]["src"]["auroc_refusal_vs_other"] > 0.5, True)
        self.assertEqual(len(self.res["refusal_score_c0_quartet_order"]), 192)


if __name__ == "__main__":
    unittest.main()
