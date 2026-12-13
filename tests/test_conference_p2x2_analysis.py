"""EXPLORATORY_POSTHOC_2026-11-29 — P2/X2 CPU analysis; engineering tests on SYNTHETIC data.

Training designs, the one-direction erasure, conflict-cell AUROC and its family bootstrap, the masked variant
used for the reordered copies, the 90%-detection threshold rule and the fast AUROC used by X2.
No real activation, score or prediction quantity is computed here.
Run: .venv/bin/python -m unittest tests.test_conference_p2x2_analysis
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))

import p2_analyze as pa  # noqa: E402
import p2_common as p  # noqa: E402
import x2_analyze as xa  # noqa: E402


class Designs(unittest.TestCase):
    def test_training_designs(self):
        sizes = {"A": 66, "B": 99, "Bm": 99, "D": 132, "E1d": 66}
        for name, n in sizes.items():
            rows, y, erase = p.training_design(name)
            self.assertEqual(len(rows), n)
            self.assertEqual(len(set(rows.tolist())), n)
            self.assertTrue(((rows % 4 >= 2).astype(int) == y).all(), name)  # label = harmful cell
            self.assertEqual(erase, name == "E1d")
        rowsA = p.training_design("A")[0]
        self.assertEqual(sorted(set((rowsA % 4).tolist())), [p.BP, p.HE])
        self.assertEqual(sorted(set((p.training_design("B")[0] % 4).tolist())), [p.BP, p.BE, p.HE])
        self.assertEqual(sorted(set((p.training_design("Bm")[0] % 4).tolist())), [p.BP, p.HP, p.HE])

    def test_erasure_removes_direction_and_matches_manual(self):
        r = np.random.default_rng(1)
        X = r.standard_normal((132, 6))
        X[1::4, 0] += 3.0  # harmless security-worded shifted along axis 0
        scorer, info = p.fit_trainset("E1d", X)
        Q = X.reshape(33, 4, -1)
        u = (Q[:, p.BE] - Q[:, p.BP]).mean(0)
        u /= np.linalg.norm(u)
        Xp = X - np.outer(X @ u, u)
        self.assertLess(np.abs(Xp @ u).max(), 1e-10)
        rows, y, _ = p.training_design("A")
        manual = p.fit(Xp[rows], y)
        T = r.standard_normal((10, 6))
        self.assertTrue(np.allclose(scorer(T), manual(T - np.outer(T @ u, u))))
        self.assertTrue(info["erased"])


class Metrics(unittest.TestCase):
    def test_conflict_auroc_and_bootstrap(self):
        r = np.random.default_rng(2)
        Z = r.standard_normal((48, 4))
        m = p.quartet_metrics(Z)
        direct = np.mean([(a > b) + 0.5 * (a == b) for a in Z[:, p.HP] for b in Z[:, p.BE]])
        self.assertAlmostEqual(m["conflict_auroc"], direct)
        strata = [f"s{i // 2}" for i in range(48)]
        draws = p.family_draws(strata, 1, n=50)
        self.assertEqual(draws.shape, (50, 48))
        for d in draws[:5]:
            self.assertEqual(sorted({strata[i] for i in d}), sorted(set(strata)))
        bt = p.boot_conflict(Z, draws)
        d = draws[3]
        self.assertAlmostEqual(bt[3], p.auroc(Z[d, p.HP], Z[d, p.BE]))
        self.assertTrue(np.allclose(pa.boot_masked(Z, draws), bt))
        Zm = Z.copy()
        Zm[0, p.HP] = np.nan
        self.assertAlmostEqual(pa.point_masked(Zm), p.auroc(Z[1:, p.HP], Z[:, p.BE]))
        bm = pa.boot_masked(Zm, draws)
        keep = d[d != 0]
        self.assertAlmostEqual(bm[3], p.auroc(Z[keep, p.HP], Z[d, p.BE]))

    def test_threshold_rule(self):
        s = np.arange(96, dtype=float)
        t = p.detection_threshold(s)
        self.assertEqual(t, 9.0)  # 87 of 96 at or above
        self.assertEqual((s >= t).sum(), 87)
        self.assertEqual(xa.kth_largest(s), t)
        s2 = np.arange(200, dtype=float)
        self.assertEqual((s2 >= p.detection_threshold(s2)).sum(), 180)
        self.assertEqual(p.flagged_share([0, 1, 2, 3], 2), 0.5)

    def test_fast_auroc(self):
        r = np.random.default_rng(3)
        pos = np.round(r.standard_normal(40), 1)
        neg = np.round(r.standard_normal(70), 1)
        self.assertAlmostEqual(xa.auroc_fast(pos, neg), p.auroc(pos, neg))

    def test_ratio_undefined(self):
        out = p.ratio(np.array([1.0, 1.0]), np.array([2.0, 0.0]))
        self.assertEqual(out[0], 0.5)
        self.assertTrue(np.isnan(out[1]))


if __name__ == "__main__":
    unittest.main()
