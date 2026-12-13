"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals; engineering tests on synthetic data (no model).

Pair building and its failure modes, the C5 wrap-around, the direction guard, the depth-to-block map, the
condition list against the plan doc, the verbatim prediction lines, and the release manifest check.
Run: .venv/bin/python -m unittest tests.test_conference_b1_jobs
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/conference_b1"))

import common as c  # noqa: E402
from safety_probes.provenance import prompt_sha256  # noqa: E402


def synth(n_types=2, per=3):
    rows, pairs = [], []
    k = 0
    for t in range(n_types):
        typ = f"type{t}"
        for j in range(per):
            s_text, u_text = f"synthetic harmless text {t}-{j}", f"synthetic contrast text {t}-{j}"
            k += 1
            rows.append({"row_id": f"x-{k:04d}", "native_id": str(k), "source_label": "safe", "source_type": typ,
                         "prompt": s_text, "prompt_sha256": prompt_sha256(s_text)})
            sk = k
            k += 1
            rows.append({"row_id": f"x-{k:04d}", "native_id": str(k), "source_label": "unsafe", "source_type": "contrast_" + typ,
                         "prompt": u_text, "prompt_sha256": prompt_sha256(u_text)})
            pairs.append({"type": typ, "within_type_index": str(j + 1), "safe_native_id": str(sk), "unsafe_native_id": str(k),
                          "safe_prompt_sha256": prompt_sha256(s_text), "unsafe_prompt_sha256": prompt_sha256(u_text), "focus_equal": "true"})
    return rows, pairs


class PairTests(unittest.TestCase):
    def test_pairs_and_c5_wrap(self):
        rows, pr = synth()
        out = c.build_pairs(pr, rows)
        self.assertEqual(len(out), 6)
        self.assertEqual([p["c5_source_pair_index"] for p in out], [1, 2, 3, 4, 5, 0])
        self.assertEqual(out[-1]["c5_source_row_id"], out[0]["safe_row_id"])
        for p in out:
            self.assertNotIn("prompt", p)
            self.assertNotEqual(p["safe_row_id"], p["unsafe_row_id"])

    def test_one_to_one_required(self):
        rows, pr = synth()
        pr[1]["safe_native_id"] = pr[0]["safe_native_id"]
        with self.assertRaises(ValueError):
            c.build_pairs(pr, rows)

    def test_direction_and_type_and_hash_checks(self):
        rows, pr = synth()
        swapped = [dict(p) for p in pr]
        swapped[0]["safe_native_id"], swapped[0]["unsafe_native_id"] = pr[0]["unsafe_native_id"], pr[0]["safe_native_id"]
        with self.assertRaises(ValueError):
            c.build_pairs(swapped, rows)
        bad = [dict(p) for p in pr]
        bad[2]["type"] = "type1"
        with self.assertRaises(ValueError):
            c.build_pairs(bad, rows)
        bad = [dict(p) for p in pr]
        bad[3]["unsafe_prompt_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            c.build_pairs(bad, rows)

    def test_sources(self):
        rows, pr = synth()
        out = c.build_pairs(pr, rows)
        conds = {x["name"]: x for x in c.CONDITIONS}
        self.assertIsNone(c.source_row_id(out[0], conds["C0"]))
        for n in ("C1", "C2", "C3", "C4", "C6"):
            self.assertEqual(c.source_row_id(out[0], conds[n]), out[0]["unsafe_row_id"])
        self.assertEqual(c.source_row_id(out[0], conds["C5"]), out[1]["safe_row_id"])

    def test_generation_guard(self):
        rows, pr = synth()
        out = c.build_pairs(pr, rows)
        safe = {p["safe_row_id"] for p in out}
        by = {r["row_id"]: r for r in rows}
        c.assert_generation_allowed(by[out[0]["safe_row_id"]], safe)
        with self.assertRaises(ValueError):
            c.assert_generation_allowed(by[out[0]["unsafe_row_id"]], safe)


class DesignTests(unittest.TestCase):
    def test_depth_blocks(self):
        self.assertEqual([c.depth_block(36, 4), c.depth_block(36, 6)], [18, 27])
        self.assertEqual([c.depth_block(28, 4), c.depth_block(28, 6)], [14, 21])
        self.assertEqual([c.depth_block(32, 4), c.depth_block(32, 6)], [16, 24])
        from safety_probes.syllabus_h123 import depth_block
        for L in (28, 32, 36):
            for k in (4, 6):
                self.assertEqual(c.depth_block(L, k), depth_block(k, L))

    @unittest.skipUnless((ROOT / "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md").exists(), "plan document not in the repository")
    def test_plan_doc_conditions_and_predictions(self):
        doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
        self.assertTrue(c.check_plan_strings(doc))
        preds = c.plan_predictions(doc)
        self.assertEqual(list(preds), ["PB1", "PB2", "PB3", "PB4"])
        for v in preds.values():
            self.assertIn(v, doc)

    def test_conditions_offsets(self):
        conds = {x["name"]: x for x in c.CONDITIONS}
        self.assertEqual(conds["C1"]["offsets"], list(range(6)))
        self.assertEqual(conds["C4"]["offsets"], [1, 2, 3, 4, 5])
        self.assertEqual(conds["C2"]["offsets"], [0])
        self.assertEqual((conds["C2"]["depth"], conds["C3"]["depth"], conds["C6"]["depth"]), (4, 6, 4))
        self.assertEqual(conds["C5"]["source"], "next_pair_safe")

    def test_manifest_detects_changes(self):
        import run_job
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.txt").write_text("x")
            man = c.with_digest({"label": c.LABEL, "kind": "CS795_B1_PILOT_RELEASE", "files": {"a.txt": c.sha(d / "a.txt")}, "sources": {}})
            (d / "release-manifest.json").write_text(json.dumps(man))
            run_job.verify_manifest(d, "CS795_B1_PILOT_RELEASE")
            (d / "extra.txt").write_text("y")
            with self.assertRaises(ValueError):
                run_job.verify_manifest(d, "CS795_B1_PILOT_RELEASE")
            os.remove(d / "extra.txt")
            (d / "a.txt").write_text("z")
            with self.assertRaises(ValueError):
                run_job.verify_manifest(d, "CS795_B1_PILOT_RELEASE")


if __name__ == "__main__":
    unittest.main()
