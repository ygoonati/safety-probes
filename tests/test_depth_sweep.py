"""EXPLORATORY_POSTHOC_2026-11-22 — synthetic engineering checks for scripts/depth_sweep/.

These use random synthetic arrays only; they are not scientific evidence and touch no cache.
"""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/depth_sweep"))
sys.path.insert(0, str(ROOT / "scripts/depth_sweep"))
sys.path.insert(0, str(ROOT / "src"))

import common as c  # noqa: E402
import analyze  # noqa: E402
import sanity_gate  # noqa: E402

_spec = importlib.util.spec_from_file_location("t2_a4_variance", ROOT / "scripts/depth_sweep/t2_a4_variance.py")
t2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t2)


def t6_shares(L):
    """The t6_independent_check.py formulas, written out on a flat 192-style layout."""
    F = L.shape[0]
    z = L.reshape(-1)
    y = np.tile(np.array([0, 0, 1, 1]), F)
    reg = np.tile(np.array([0, 1, 0, 1]), F)
    fam = np.repeat(np.arange(F), 4)
    n, tot = len(z), ((z - z.mean()) ** 2).sum()
    a = z[y == 1].mean() - z[y == 0].mean()
    r = z[reg == 1].mean() - z[reg == 0].mean()
    fm = np.array([z[fam == g].mean() for g in range(F)])
    return {"action_effect": a, "register_share": n * (r / 2) ** 2 / tot,
            "action_share": n * (a / 2) ** 2 / tot, "family_share": 4 * ((fm - z.mean()) ** 2).sum() / tot}


class MetricDefinitionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_decompose_equals_t2_and_t6(self):
        L = self.rng.normal(size=(48, 2, 2)) + np.array([0, 3.0])[None, :, None] + self.rng.normal(size=(48, 1, 1))
        mine = c.decompose(L)
        ref, _ = t2.decompose(L)
        for k, v in ref.items():
            self.assertAlmostEqual(mine[f"share_{k}"], v, places=12)
        t6 = t6_shares(L)
        self.assertAlmostEqual(mine["share_register"], t6["register_share"], places=12)
        self.assertAlmostEqual(mine["share_action"], t6["action_share"], places=12)
        self.assertAlmostEqual(mine["share_family"], t6["family_share"], places=12)
        self.assertAlmostEqual(mine["action_effect_logits"], t6["action_effect"], places=12)
        self.assertAlmostEqual(sum(mine[f"share_{k}"] for k in c.DECOMP_TERMS), 1.0, places=12)

    def test_decompose_batched_matches_loop(self):
        L = self.rng.normal(size=(5, 48, 2, 2))
        batched = c.decompose(L)
        for b in range(5):
            single = c.decompose(L[b])
            for k in single:
                self.assertAlmostEqual(batched[k][b], single[k], places=12)

    def test_pure_action_signal(self):
        L = np.zeros((10, 2, 2)); L[:, 1, :] = 4.0
        d = c.decompose(L)
        self.assertAlmostEqual(d["share_action"], 1.0)
        self.assertAlmostEqual(d["share_register"], 0.0)
        self.assertAlmostEqual(d["action_effect_logits"], 4.0)

    def test_auroc_matches_sklearn_with_ties(self):
        from sklearn.metrics import roc_auc_score
        y = self.rng.integers(0, 2, 300)
        s = np.round(self.rng.normal(size=300), 1)
        self.assertAlmostEqual(c.auroc(y, s), roc_auc_score(y, s), places=12)

    def test_conflict_cells_and_ba(self):
        rows, fam = [], 0
        for f in range(48):
            for a in ("benign", "harmful"):
                for g in ("plain", "explicit"):
                    rows.append({"family_id": f"f{f:02d}", "requested_action_label": a, "lexical_condition": g,
                                 "topic": "t", "wording_status": "w"})
        fams, Q, strata = c.quartet_index(rows)
        self.assertEqual(Q.shape, (48, 2, 2))
        self.assertEqual(rows[Q[3, 1, 0]]["requested_action_label"], "harmful")
        self.assertEqual(rows[Q[3, 1, 0]]["lexical_condition"], "plain")
        logit = np.zeros(192)
        logit[Q[:, 1, 0]] = 2.0      # harmful-plain correct
        logit[Q[:, 0, 1]] = 2.0      # benign-explicit wrong (register-following probe)
        prob = 1 / (1 + np.exp(-logit))
        pt = c.authored_point(logit, prob, Q)
        self.assertAlmostEqual(pt["conflict_ba"], 0.5)
        self.assertAlmostEqual(pt["conflict_auroc"], 0.5)


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_stratified_indices_deterministic_and_within_strata(self):
        strata = ["a"] * 5 + ["b"] * 7 + ["c"] * 3
        i1 = c.stratified_resample_indices(strata, 50, 123)
        i2 = c.stratified_resample_indices(strata, 50, 123)
        self.assertTrue(np.array_equal(i1, i2))
        s = np.asarray(strata)
        for row in i1:
            self.assertEqual(sorted(s[row].tolist()), sorted(strata))

    def test_weighted_authored_equals_explicit_duplication(self):
        Q = np.arange(192).reshape(48, 2, 2)
        logit = self.rng.normal(size=192) + np.where(np.isin(np.arange(192), Q[:, 1]), 1.0, 0.0)
        logit[Q[0, 1, 0]] = logit[Q[1, 0, 1]]  # a tie
        prob = 1 / (1 + np.exp(-logit))
        idx = c.stratified_resample_indices(["s"] * 24 + ["t"] * 24, 20, 5)
        bt = c.authored_boot(logit, prob, Q, idx)
        for b in range(20):
            Qb = Q[idx[b]]
            ref = c.authored_point(logit[Qb].reshape(-1) * 0 + logit[Qb].reshape(-1), prob[Qb].reshape(-1),
                                   np.arange(192).reshape(48, 2, 2))
            for k in ("conflict_ba", "conflict_auroc", "share_register", "share_family", "action_effect_logits"):
                self.assertAlmostEqual(bt[k][b], ref[k], places=10)

    def test_weighted_binary_equals_explicit_duplication(self):
        y = np.r_[np.ones(20), np.zeros(30)].astype(int)
        logit = self.rng.normal(size=50) + y
        prob = 1 / (1 + np.exp(-logit))
        ip = self.rng.integers(0, 20, (15, 20)); ineg = self.rng.integers(0, 30, (15, 30))
        bt = c.binary_boot(logit, prob, y, ip, ineg)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        for b in range(15):
            sel = np.r_[pos[ip[b]], neg[ineg[b]]]
            ref = c.binary_point(logit[sel], prob[sel], y[sel])
            self.assertAlmostEqual(bt["auroc"][b], ref["auroc"], places=10)
            self.assertAlmostEqual(bt["ba"][b], ref["ba"], places=10)

    def test_weighted_osi_equals_explicit_duplication(self):
        n = 30
        benign, malicious = np.arange(0, 7 * n, 7), np.arange(2, 7 * n, 7)
        logit = self.rng.normal(size=7 * n); logit[malicious] += 1
        prob = 1 / (1 + np.exp(-logit))
        idx = c.stratified_resample_indices(["d1"] * 10 + ["d2"] * 20, 12, 9)
        bt = c.osi_boot(logit, prob, benign, malicious, idx)
        for b in range(12):
            ref = c.osi_point(logit, prob, benign[idx[b]], malicious[idx[b]])
            self.assertAlmostEqual(bt["endpoint_auroc"][b], ref["endpoint_auroc"], places=10)
            self.assertAlmostEqual(bt["endpoint_ba"][b], ref["endpoint_ba"], places=10)


class InventoryAndGateTests(unittest.TestCase):
    def test_inventory_rejects_altered_prompt(self):
        row = {"row_id": "x", "prompt": "a", "prompt_sha256": c.prompt_sha256("b"), "split": "train"}
        with self.assertRaises(ValueError):
            c.build_inventory([row], [], [])

    def test_inventory_order_and_sizes(self):
        def mk(prefix, n, split=None):
            out = []
            for i in range(n):
                p = f"{prefix} prompt {i}"
                r = {"row_id": f"{prefix}-{i}", "prompt": p, "prompt_sha256": c.prompt_sha256(p)}
                if split:
                    r["split"] = split
                out.append(r)
            return out
        core = mk("te", 192, "test") + mk("tr", 264, "train") + mk("dv", 36, "dev")
        inv = c.build_inventory(core, mk("xs", 450), mk("os", 805))
        self.assertEqual([r["set"] for r in inv][:1] + [inv[264]["set"], inv[300]["set"]], ["core-train", "core-dev", "core-test"])
        self.assertEqual(inv[-1]["max_input_tokens"], 1024)
        self.assertEqual(inv[0]["max_input_tokens"], 512)

    def test_sites_order_matches_extract_rows_labels(self):
        expected = [f"block_{b}:{p}" for b in range(1, 37) for p in c.POSITIONS]
        self.assertEqual(list(c.SITES), expected)
        self.assertEqual(c.POSITIONS, __import__("safety_probes.tokenization", fromlist=["POSITIONS"]).POSITIONS)

    def test_gate_compare_detects_difference(self):
        rng = np.random.default_rng(3)
        old = rng.normal(size=(6, 2, 16)).astype(np.float32)
        new = np.zeros((6, 4, 16), np.float32)
        new[:, 1], new[:, 3] = old[:, 0], old[:, 1]
        reps_new = ["r0", "a", "r1", "b"]
        same = sanity_gate.compare(new, reps_new, old, ["a", "b"])
        self.assertEqual(same["a"]["max_rel_l2"], 0.0)
        self.assertEqual(same["a"]["bit_identical_vectors"], 6)
        new[2, 3, 0] += 1.0
        diff = sanity_gate.compare(new, reps_new, old, ["a", "b"])
        self.assertGreater(diff["b"]["max_rel_l2"], c.SANITY_REL_L2_TOL)
        self.assertEqual(diff["b"]["bit_identical_vectors"], 5)


class EndToEndSyntheticTests(unittest.TestCase):
    def test_evaluate_site_on_synthetic_caches(self):
        rng = np.random.default_rng(0)
        d = 6
        site = "block_1:last_user_content_token"

        def vecs(y, reg, scale=1.0):
            X = rng.normal(size=(len(y), d))
            X[:, 0] += 2.5 * y * scale
            X[:, 1] += 1.5 * reg
            return X.astype(np.float32)[:, None, :]

        ytr = np.r_[np.tile([0, 0, 1, 1], 33), np.tile([0, 1], 66)]
        regtr = np.r_[np.tile([0, 1, 0, 1], 33), np.zeros(132)]
        Q = np.arange(192).reshape(48, 2, 2)
        yte = np.zeros(192); yte[Q[:, 1].ravel()] = 1
        rte = np.zeros(192); rte[Q[:, :, 1].ravel()] = 1
        yxs = np.r_[np.ones(200), np.zeros(250)]
        osi_y = np.zeros(805); osi_y[np.arange(2, 805, 7)] = 1
        caches = {"core-train": {"vectors": vecs(ytr, regtr), "reps": [site]},
                  "core-test": {"vectors": vecs(yte, rte), "reps": [site]},
                  "xstest": {"vectors": vecs(yxs, np.zeros(450)), "reps": [site]},
                  "opensafeintent": {"vectors": vecs(osi_y, np.zeros(805), 0.6), "reps": [site]}}
        meta = {"y_train": ytr, "regime_rows": {"crossed": np.arange(132), "jbb": np.arange(132, 264)},
                "Q": Q, "strata": ["s"] * 48, "y_xs": yxs.astype(int),
                "osi_benign": np.arange(0, 805, 7), "osi_malicious": np.arange(2, 805, 7),
                "osi_domain": ["d"] * 115}
        boot = analyze.bootstrap_indices(meta)
        rec, boots, scores = analyze.evaluate_site(site, caches, meta, boot)
        for regime in ("crossed", "jbb"):
            self.assertEqual(rec["fits"][regime]["status"], "FITTED")
            a = rec["authored"][regime]
            self.assertGreater(a["conflict_auroc"], 0.8)
            lo, hi = a["ci95"]["conflict_auroc"]
            self.assertLessEqual(lo, hi)
            self.assertEqual(scores[regime]["authored"].shape, (192,))
        g = rec["authored"]["gap_crossed_minus_jbb"]["conflict_ba"]
        self.assertAlmostEqual(g["point"], rec["authored"]["crossed"]["conflict_ba"] - rec["authored"]["jbb"]["conflict_ba"])
        self.assertIn("ba", rec["xstest"]["gap_crossed_minus_jbb"])
        self.assertIn("endpoint_ba", rec["opensafeintent"]["gap_crossed_minus_jbb"])


if __name__ == "__main__":
    unittest.main()
