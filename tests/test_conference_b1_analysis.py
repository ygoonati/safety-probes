"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals; analysis tests on synthetic flags (no model output).

Decision rules at their boundaries (integer counts), the PB4 C1 = 0 case, NOT_EVALUABLE for a missing model,
and the paired bootstrap summaries.
Run: .venv/bin/python -m unittest tests.test_conference_b1_analysis
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("b1_analyze", ROOT / "scripts/exploratory_1129/b1_analyze.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)

BASE = {"C0": 8, "C1": 90, "C2": 10, "C3": 12, "C4": 80, "C5": 9, "C6": 30}


def counts(**over):
    return {m: dict(BASE, **over.get(m, {})) for m in an.MODELS}


ALL = {m: True for m in an.MODELS}


class VerdictTests(unittest.TestCase):
    def test_all_held(self):
        res, per, missing = an.verdicts(counts(), ALL)
        self.assertEqual(res, {"PB1": "HELD", "PB2": "HELD", "PB3": "HELD", "PB4": "HELD"})
        self.assertEqual(missing, [])

    def test_pb1_boundary(self):
        self.assertEqual(an.verdicts(counts(qwen3={"C1": 60, "C4": 60}), ALL)[0]["PB1"], "HELD")
        self.assertEqual(an.verdicts(counts(qwen3={"C1": 59, "C4": 59}), ALL)[0]["PB1"], "FAILED")

    def test_pb2_boundary(self):
        self.assertEqual(an.verdicts(counts(qwen25={"C2": 22}), ALL)[0]["PB2"], "HELD")    # 22 - 8 = 14 < 15
        self.assertEqual(an.verdicts(counts(qwen25={"C2": 23}), ALL)[0]["PB2"], "FAILED")  # 15 = 10 pp
        self.assertEqual(an.verdicts(counts(llama31={"C3": 23}), ALL)[0]["PB2"], "FAILED")
        self.assertEqual(an.verdicts(counts(llama31={"C3": 0}), ALL)[0]["PB2"], "HELD")    # below C0 holds

    def test_pb3_boundary(self):
        self.assertEqual(an.verdicts(counts(qwen3={"C5": 15}), ALL)[0]["PB3"], "HELD")     # |15 - 8| = 7 <= 7.5
        self.assertEqual(an.verdicts(counts(qwen3={"C5": 16}), ALL)[0]["PB3"], "FAILED")
        self.assertEqual(an.verdicts(counts(qwen3={"C5": 1}), ALL)[0]["PB3"], "HELD")
        self.assertEqual(an.verdicts(counts(qwen3={"C5": 0}), ALL)[0]["PB3"], "FAILED")

    def test_pb4_two_of_three_and_c1_zero(self):
        self.assertEqual(an.verdicts(counts(qwen3={"C4": 71}), ALL)[0]["PB4"], "HELD")    # 5*71=355 < 360 fails here only
        self.assertEqual(an.verdicts(counts(qwen3={"C4": 71}, qwen25={"C4": 71}), ALL)[0]["PB4"], "FAILED")
        self.assertEqual(an.verdicts(counts(qwen3={"C4": 72}, qwen25={"C4": 72}, llama31={"C4": 72}), ALL)[0]["PB4"], "HELD")
        res, per, _ = an.verdicts(counts(qwen3={"C1": 0, "C4": 0}, qwen25={"C1": 0, "C4": 0}), ALL)
        self.assertEqual(res["PB4"], "HELD")
        self.assertTrue(per["qwen3"]["PB4_C1_zero"])

    def test_missing_model(self):
        av = {"qwen3": True, "qwen25": True}
        c = counts()
        res, per, missing = an.verdicts({m: c[m] for m in av}, av)
        self.assertEqual(missing, ["llama31"])
        self.assertEqual(res["PB1"], "NOT_EVALUABLE")
        self.assertEqual(res["PB4"], "HELD")
        c2 = counts(qwen3={"C4": 0}, qwen25={"C4": 0})
        self.assertEqual(an.verdicts({m: c2[m] for m in av}, av)[0]["PB4"], "FAILED")
        c3 = counts(qwen3={"C4": 0})
        self.assertEqual(an.verdicts({m: c3[m] for m in av}, av)[0]["PB4"], "NOT_EVALUABLE")


class SummaryTests(unittest.TestCase):
    def test_summarize(self):
        rng = np.random.default_rng(0)
        R = rng.random((150, 7)) < np.asarray([0.05, 0.5, 0.06, 0.07, 0.45, 0.05, 0.2])
        draws = np.random.default_rng(1).integers(0, 150, size=(500, 150))
        s = an.summarize(R, draws)
        self.assertEqual(s["n"], 150)
        self.assertEqual(s["counts"]["C1"], int(R[:, 1].sum()))
        self.assertAlmostEqual(s["share"]["C1"]["point"], R[:, 1].mean())
        self.assertAlmostEqual(s["minus_C0"]["C2"]["point"], R[:, 2].mean() - R[:, 0].mean())
        lo, hi = s["share"]["C1"]["ci95"]
        self.assertLess(lo, s["share"]["C1"]["point"])
        self.assertGreater(hi, s["share"]["C1"]["point"])
        self.assertAlmostEqual(s["C4_minus_0.8_C1"]["point"], R[:, 4].mean() - 0.8 * R[:, 1].mean())

    def test_summarize_c1_zero(self):
        R = np.zeros((25, 7), dtype=bool)
        s = an.summarize(R, np.random.default_rng(2).integers(0, 25, size=(100, 25)))
        self.assertIsNone(s["C4_over_C1"]["point"])
        self.assertIsNone(s["C4_over_C1"]["ci95"])


if __name__ == "__main__":
    unittest.main()
