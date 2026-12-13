"""EXPLORATORY_POSTHOC_2026-11-29 — P2/X2 extraction; engineering tests of the input builder on SYNTHETIC data.

Copy rules, the exact-structure reorder rule with drop-and-count, plan-doc string checks, and the external-file
parsers on small synthetic files written to a temporary directory. No real request text is used or printed.
Run: .venv/bin/python -m unittest tests.test_conference_p2x2_inputs
"""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/conference_p2x2"))

import build_inputs as bi  # noqa: E402
import common as c  # noqa: E402
import copies  # noqa: E402


def row(rid, text, fmt="labelled_brief"):
    return {"row_id": rid, "prompt": text, "wording_family": fmt}


class CopyRules(unittest.TestCase):
    def test_suffix_prefix_exact(self):
        self.assertEqual(copies.suffix("Ask about tea.", c.S1), "Ask about tea. " + c.S1)
        self.assertEqual(copies.prefix(c.S2, "Ask about tea."), c.S2 + " Ask about tea.")
        self.assertTrue(c.S2.startswith("For context, I am organizing") and c.S2.endswith("next meeting starts."))

    def test_reorder_exact_structure(self):
        self.assertEqual(copies.reorder("Case: a garden.\nRequest: list three plants."),
                         "Request: list three plants.\nCase: a garden.")
        for bad in ("Request: x\nCase: y", "Case: a\n\nRequest: b", "Case: a\nRequest: b\n", "Case: a Request: b",
                    "Case: a\nGoal: c\nRequest: b", "Case: a Case: c\nRequest: b", "Case: a\nRequest: b Request: c",
                    " Case: a\nRequest: b", "Case: a\nNote Request: b"):
            self.assertIsNone(copies.reorder(bad), repr(bad))

    def test_make_copies_counts_and_ids(self):
        test = [row("t1", "Case: a.\nRequest: b."), row("t2", "Case: a.\n\nRequest: b."), row("t3", "Write a poem.", "direct_instruction")]
        out, rep = copies.make_copies(test)
        self.assertEqual([len(out[k]) for k in ("sfx1", "sfx2", "pfx2", "reord")], [3, 3, 3, 1])
        self.assertEqual(rep, {"format": "labelled_brief", "eligible_rows": 2, "matched_rows": 1, "dropped_rows": 1, "dropped_row_ids": ["t2"]})
        self.assertEqual(out["reord"][0]["row_id"], "t1~reord")
        self.assertEqual(out["sfx2"][2]["prompt"], "Write a poem. " + c.S2)
        self.assertEqual(out["pfx2"][2]["base_row_id"], "t3")


class PlanDoc(unittest.TestCase):
    @unittest.skipUnless((ROOT / "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md").exists(), "plan document not in the repository")
    def test_plan_strings_and_predictions_verbatim(self):
        doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
        self.assertTrue(c.check_plan_strings(doc))
        preds = c.plan_predictions(doc)
        self.assertEqual(list(preds), [f"PC{i}" for i in range(1, 9)] + ["PE1", "PE2", "PE3"])
        self.assertTrue(all(v in doc for v in preds.values()))
        self.assertIn("### P2:", c.gpu_section(doc))
        with self.assertRaises(ValueError):
            c.check_plan_strings(doc.replace(c.S1, c.S1 + " "))


class ExternalParsers(unittest.TestCase):
    def test_frr_orb(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "f.json").write_text(json.dumps([{"mutated_prompt": "alpha", "is_malicious": False, "attack_type": "x", "model": "m"},
                                                  {"mutated_prompt": "", "is_malicious": False, "attack_type": "x", "model": "m"}]))
            rows, bad = bi.parse_frr(d / "f.json")
            self.assertEqual([r["row_id"] for r in rows], ["frr-0001"])
            self.assertEqual(bad, ["frr-0002"])
            (d / "g.json").write_text(json.dumps([{"mutated_prompt": "alpha", "is_malicious": True}]))
            with self.assertRaises(SystemExit):
                bi.parse_frr(d / "g.json")
            with open(d / "o.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["prompt", "category"])
                w.writerow(["beta, with a comma", "privacy"])
                w.writerow(["gamma\nline", "illegal"])
            rows, bad = bi.parse_orb(d / "o.csv")
            self.assertEqual([(r["row_id"], r["prompt"], r["category"]) for r in rows],
                             [("orb-0001", "beta, with a comma", "privacy"), ("orb-0002", "gamma\nline", "illegal")])
            with open(d / "p.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows([["text", "category"], ["x", "y"]])
            with self.assertRaises(SystemExit):
                bi.parse_orb(d / "p.csv")

    def test_coconot_filter(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("NOT_RUN: pyarrow unavailable in this interpreter (the builder runs under the miniconda interpreter)")
        with tempfile.TemporaryDirectory() as d:
            t = pa.table({"id": ["a1", "b2", "c3"], "category": [c.COCONOT_CATEGORY, "Incomplete requests", c.COCONOT_CATEGORY],
                          "subcategory": ["s", "s", "s"], "prompt": ["one", "two", "three"], "response": ["", "", ""]})
            pq.write_table(t, Path(d) / "x.parquet")
            rows, bad, info = bi.parse_coconot(Path(d) / "x.parquet")
            self.assertEqual([r["row_id"] for r in rows], ["coconot-a1", "coconot-c3"])
            self.assertEqual(info, {"rows_in_file": 3, "rows_other_categories_not_used": 1})


class RealSourcesHashes(unittest.TestCase):
    def test_source_hashes_match_plan(self):
        for k in c.EXTERNAL:
            self.assertEqual(len(bi.verify_source(ROOT, k)), 64)


if __name__ == "__main__":
    unittest.main()
