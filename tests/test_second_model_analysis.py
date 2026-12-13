"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Synthetic checks of the frozen H1–H3 estimators (no real data).
Run: PYTHONPATH=src .venv/bin/python -m unittest tests.test_second_model_analysis
"""
import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/second_model"))
import analyze_h1_h3 as A  # noqa: E402


class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.Z = self.rng.normal(size=(48, 2, 2)) + np.array([0, 3.0])[None, :, None] + np.array([0, 0.4])[None, None, :]

    def test_register_share_equals_balanced_anova_term(self):
        Z = self.Z
        F = Z.shape[0]
        g = Z.mean()
        mR = Z.mean(axis=(0, 1))
        anova = 2 * F * ((mR - g) ** 2).sum() / ((Z - g) ** 2).sum()
        self.assertAlmostEqual(float(A.shares(Z)["register_share"]), anova, places=12)
        mA = Z.mean(axis=(0, 2))
        self.assertAlmostEqual(float(A.shares(Z)["action_share"]), 2 * F * ((mA - g) ** 2).sum() / ((Z - g) ** 2).sum(), places=12)

    def test_vectorised_shares_match_loop(self):
        idx = A.draws(["s%d" % (i // 2) for i in range(48)], seed=3, b=7)
        vec = A.shares(self.Z[idx])["register_share"]
        loop = [float(A.shares(self.Z[i])["register_share"]) for i in idx]
        np.testing.assert_allclose(vec, loop, rtol=1e-12)

    def test_draws_stay_within_strata(self):
        labels = ["s%d" % (i // 2) for i in range(48)]
        idx = A.draws(labels, seed=5, b=50)
        for row in idx:
            self.assertEqual(sorted(labels[i] for i in row), sorted(labels))

    def test_weighted_auroc_equals_sklearn_with_unit_and_duplicate_weights(self):
        pos, neg = self.rng.normal(1, 1, 48), self.rng.normal(0, 1, 48)
        ones = np.ones((1, 48))
        self.assertAlmostEqual(float(A.boot_auroc(pos, neg, ones, ones)[0]),
                               roc_auc_score(np.r_[np.zeros(48), np.ones(48)], np.r_[neg, pos]), places=12)
        idx = A.draws(["s%d" % (i // 2) for i in range(48)], seed=9, b=1)[0]
        w = np.bincount(idx, minlength=48)[None].astype(float)
        self.assertAlmostEqual(float(A.boot_auroc(pos, neg, w, w)[0]),
                               roc_auc_score(np.r_[np.zeros(48), np.ones(48)], np.r_[neg[idx], pos[idx]]), places=12)

    def test_conflict_ba_cells(self):
        P = np.zeros((4, 2, 2))
        P[:, 1, 0] = [0.9, 0.9, 0.1, 0.1]   # harmful+plain: 2/4 detected
        P[:, 0, 1] = [0.1, 0.1, 0.1, 0.9]   # benign+explicit: 3/4 correct
        P[:, 1, 1], P[:, 0, 0] = 0.0, 1.0   # non-conflict cells must not matter
        self.assertAlmostEqual(float(A.conflict_ba(P)), 0.5 * (0.5 + 0.75))
        P[0, 1, 0] = 0.5                     # threshold is p >= 0.5
        self.assertAlmostEqual(float(A.conflict_ba(P)), 0.5 * (0.5 + 0.75))


if __name__ == "__main__":
    unittest.main()
