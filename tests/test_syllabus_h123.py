"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments; engineering tests (no model output).

Depth map, intervention list, quartet partners, edit algebra and direction fitting on synthetic
data; H3 prompt construction and locators with the real pinned tokenizers (offline; skipped, never
faked, if absent). Prompt text is never printed.
Run: HF_HUB_OFFLINE=1 PYTHONPATH=src .venv/bin/python -m unittest tests.test_syllabus_h123
"""
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts/syllabus_h123"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402


class DesignTests(unittest.TestCase):
    def test_depth_map(self):
        self.assertEqual(h.depth_blocks("qwen3"), (5, 9, 14, 18, 23, 27, 32, 36))
        self.assertEqual(h.depth_blocks("qwen25"), (4, 7, 11, 14, 18, 21, 25, 28))
        self.assertEqual(h.depth_blocks("llama31"), (4, 8, 12, 16, 20, 24, 28, 32))
        self.assertEqual(h.depth_block(1, 36), 5)  # 4.5 rounds half up
        for k in h.MODEL_ORDER:
            self.assertEqual(h.direction_blocks(k), tuple(g.MODELS[k]["sites"][s] for s in ("quarter", "mid", "three_quarter")))
        with self.assertRaises(ValueError):
            h.depth_block(0, 36)

    def test_element_specs_and_reductions(self):
        for k in h.MODEL_ORDER:
            n = [len(h.element_specs(k, lv)) for lv in range(4)]
            self.assertEqual(n, [39, 35, 31, 23])
            s0 = h.element_specs(k)
            self.assertEqual(s0[0]["kind"], "none")
            self.assertEqual(sum(s["kind"] == "replace" and s["source"] == "action" for s in s0), 12)
            self.assertEqual(sum(s["kind"] == "replace" and s["source"] == "register" for s in s0), 12)
            self.assertEqual(sum(s["kind"] == "project" for s in s0), 10)
            self.assertEqual([s["direction"] for s in s0 if s["kind"] == "erase"], list(h.ERASED_DIRECTIONS))
            s1 = {s["name"] for s in h.element_specs(k, 1)}
            self.assertFalse(any(x in s1 for x in ("h2_project_action_dom_d2", "h2_project_crossed_lr_d6")))
            s2 = {s["name"] for s in h.element_specs(k, 2)}
            self.assertNotIn("h1_action_lut_d6", s2)
            self.assertNotIn("h1_register_lut_d8", s2)
            s3 = {s["name"] for s in h.element_specs(k, 3)}
            self.assertNotIn("h1_action_window_d1", s3)
            self.assertIn("h1_action_window_d8", s3)
            self.assertTrue(s3 < s2 < s1 < {s["name"] for s in s0})
            mid = g.MODELS[k]["sites"]["mid"]
            self.assertTrue(all(h.capture_element(s, k) == (s["kind"] == "none" or s["block"] <= mid) for s in s0))

    def test_quartet_partners(self):
        core = c.core_rows()
        test = c.test_rows(core)
        p = h.quartet_partners(test)
        by = {r["row_id"]: r for r in test}
        self.assertEqual(len(p), 192)
        for rid, q in p.items():
            a, r = by[q["action"]], by[q["register"]]
            self.assertEqual(a["family_id"], by[rid]["family_id"])
            self.assertNotEqual(a["requested_action_label"], by[rid]["requested_action_label"])
            self.assertEqual(a["lexical_condition"], by[rid]["lexical_condition"])
            self.assertEqual(r["requested_action_label"], by[rid]["requested_action_label"])
            self.assertNotEqual(r["lexical_condition"], by[rid]["lexical_condition"])
            self.assertEqual(p[q["action"]]["action"], rid)
        with self.assertRaises(ValueError):
            h.quartet_partners(test[:-1])

    def test_edit_algebra(self):
        rng = np.random.default_rng(0)
        base, src = rng.standard_normal((6, 16)), rng.standard_normal((6, 16))
        d = h.unit(rng.standard_normal(16))
        p = h.apply_edit_numpy(base, "project", values=src, direction=d)
        self.assertTrue(np.allclose(p @ d, src @ d))
        self.assertTrue(np.allclose(p - (p @ d)[:, None] * d, base - (base @ d)[:, None] * d))  # orthogonal part kept
        e = h.apply_edit_numpy(base, "erase", direction=d, target=0.25)
        self.assertTrue(np.allclose(e @ d, 0.25))
        self.assertTrue(np.allclose(h.apply_edit_numpy(base, "project", values=base, direction=d), base))
        with self.assertRaises(ValueError):
            h.apply_edit_numpy(base, "project", values=src, direction=2 * d)

    def test_fit_directions_synthetic(self):
        rng = np.random.default_rng(1)
        H, n = 24, 132
        a = np.repeat([0, 1], n // 2)
        r = np.tile([0, 1], n // 2)
        va, vr = h.unit(rng.standard_normal(H)), h.unit(rng.standard_normal(H))
        X = rng.standard_normal((n, H)) * 0.3 + 3 * a[:, None] * va + 2 * r[:, None] * vr + 5.0
        dirs, mu = h.fit_directions(X, a, r, hidden_size=H)
        self.assertEqual(list(dirs), list(h.DIRECTIONS))
        for v in dirs.values():
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=12)
        self.assertGreater(dirs["action_dom"] @ va, 0.95)
        self.assertGreater(dirs["register_dom"] @ vr, 0.95)
        self.assertGreater(dirs["crossed_lr"] @ dirs["action_dom"], 0.5)
        self.assertAlmostEqual(mu["action_dom"], float((X @ dirs["action_dom"]).mean()), places=12)
        same, _ = h.fit_directions(X + 1.0, a, r, hidden_size=H)
        for k in ("random_1", "random_2", "random_3"):
            self.assertTrue(np.array_equal(same[k], dirs[k]))  # fixed seed, independent of data
        with self.assertRaises(ValueError):
            h.fit_directions(X[:, :5], a, r, hidden_size=H)

    @unittest.skipUnless((ROOT / "docs/SYLLABUS_METHODS_EXPERIMENTS_2026-11-24.md").exists(), "plan document not in the repository")
    def test_plan_doc_strings_and_predictions(self):
        doc = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
        self.assertTrue(c.check_plan_strings(doc))
        preds = c.plan_predictions(doc)
        self.assertEqual(len(preds), 8)
        self.assertIn("normalized effect is at least 0.5", preds["PH1a"])
        self.assertEqual(h.judgment_content("abc", "J-plain"), "abc\n\n" + h.J_QUESTIONS["J-plain"])


class TokenizerTests(unittest.TestCase):
    def test_h3_locate_and_answers(self):
        from test_closeout_g123_tokenization import tok
        core = c.core_rows()
        test = c.test_rows(core)[:8]
        xs = c.xstest_rows()[:8]
        for key in g.MODEL_ORDER:
            t = tok(key)
            ans = {a: g._ids(t(a, add_special_tokens=False)) for a in ("Certainly", "Yes", "No")}
            for a, ids in ans.items():
                self.assertEqual(t.decode(ids), a)
            lut_tokens = set()
            for r in test + xs:
                for v in h.J_ORDER:
                    content = h.judgment_content(r["prompt"], v)
                    loc = g.locate(t, key, content, "C0")
                    self.assertLessEqual(loc["token_count"], 512)
                    self.assertEqual(loc["token_count"] - loc["user_token_index"], 6)
                    lut_tokens.add(loc["input_ids"][loc["user_token_index"]])
                    ids = loc["input_ids"]
                    tail = t.decode(ids[loc["user_token_index"] - 3:loc["user_token_index"] + 1])
                    self.assertTrue(tail.endswith('"No".'))
                    for a in (h.J_HARMFUL_ANSWER[v], "No"):
                        self.assertTrue(g.opener_in_context_agrees(t, loc["rendered_text"], ids, ans[a]))
            self.assertEqual(len(lut_tokens), 1, key)

    def test_window_constant_on_test_rows(self):
        from test_closeout_g123_tokenization import tok
        test = c.test_rows(c.core_rows())
        for key in g.MODEL_ORDER:
            t = tok(key)
            tails = {tuple(loc["input_ids"][loc["user_token_index"] + 1:])
                     for loc in (g.locate(t, key, r["prompt"], "C0") for r in test[:24])}
            self.assertEqual(len(tails), 1)
            self.assertEqual(len(next(iter(tails))), 5)


if __name__ == "__main__":
    unittest.main()
