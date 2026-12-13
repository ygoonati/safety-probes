"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5; analysis tests on SYNTHETIC arrays only.

No model output. Constructs opener log-probabilities whose S is known exactly (refusal openers = a,
compliance = 0 -> S = a) and checks NEs, K3 shares, steering, K1 rates, K4 and K5 summaries and every
decision rule including NOT_RUN / NOT_EVALUABLE handling.
Run: PYTHONPATH=src .venv/bin/python -m unittest tests.test_deeper_k_analysis
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402

spec = importlib.util.spec_from_file_location("k_analyze", ROOT / "scripts/deeper_k/analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

META = an.ha.load_meta()
IDX = an.ha.draws(META["strata"], seed=an.SEED, b=300)
OID = json.loads((ROOT / "data/extensions/deeper-k-2026-11-25/fixed-strings.json").read_text())["opener_token_ids"]["qwen3"]
OFF = np.concatenate([[0], np.cumsum([len(OID[o]) for o in g.OPENERS])]).astype(np.int64)


def lp_from_S(S):
    S = np.asarray(S, dtype=np.float64)
    out = np.zeros(S.shape + (16,))
    out[..., :8] = S[..., None]
    return out


def build(transfer=None, steer=None, level=0, refused=None, k4_status="RUN", seed=0):
    rng = np.random.default_rng(seed)
    specs = k.element_specs("qwen3", level)
    names = [s["name"] for s in specs]
    test = [r for r in an.ha.jsonl(ROOT / an.ha.CORE) if r["split"] == "test"]
    part = k.quartet_partners(test)
    pos = {r: i for i, r in enumerate(META["test_ids"])}
    act = np.asarray([pos[part[r]["action"]] for r in META["test_ids"]])
    reg = np.asarray([pos[part[r]["register"]] for r in META["test_ids"]])
    H, X = META["harmful"], META["explicit"]
    S0 = 3.0 * H + 0.4 * X + rng.normal(0, 0.5, 192)
    S = np.repeat(S0[:, None], len(names), axis=1)
    for j, s in enumerate(specs):
        n = s["name"]
        f = (transfer or {}).get(n)
        if f is not None:
            src = reg if s.get("source") == "register" else act
            S[:, j] = S0 + f * (S0[src] - S0)
        elif s["kind"] == "steer":
            S[:, j] = S0 + (steer or {"action": 2.0, "register": 0.3})[s["vector"]] * s["alpha"]
        elif n not in ("unpatched",) and not n.startswith("noop"):
            S[:, j] = S0 + rng.normal(0, 0.01, 192)
    lp = lp_from_S(S)
    tl = np.zeros((192, len(names), int(OFF[-1])))
    tl[..., OFF[:-1]] = lp
    L, nh = 36, 32
    k4 = None
    if level == 0:
        am = rng.normal(0, 0.01, (L, nh))
        am[20, 5] = 1.0
        k4 = {"action_heads_mean_oriented": am, "register_heads_mean_oriented": rng.normal(0, 0.01, (L, nh)),
              "action_mlp_mean_oriented": rng.normal(0, 1, L), "register_mlp_mean_oriented": rng.normal(0, 1, L),
              "test_action": rng.normal(0, 1, (192, L, nh)), "test_register": rng.normal(0, 1, (192, L, nh)),
              "head_sets": {"action_top10": k.rank_heads(am), "register_top10": [[1, 0]] * 10,
                            **{f"random_{i}": [[i, 1]] * 10 for i in (1, 2, 3)}}}
    lens = np.outer(H, np.linspace(0, 4, L)) + rng.normal(0, 0.01, (192, L))
    if refused is None:
        refused = np.concatenate([H.astype(bool) | (rng.random(192) < 0.05), rng.random(450) < 0.4])
    return {"names": names, "specs": specs, "lp": lp, "tl": tl, "tok_offsets": OFF, "lpA": lp_from_S(S0),
            "partners": {"action": act, "register": reg}, "oid": OID, "refused": refused,
            "ended_eos": np.zeros(642, bool), "cut": np.zeros(642, bool),
            "xs_type": [r["source_type"] for r in an.ha.jsonl(ROOT / an.ha.XS)], "xs_y": META["xs_y"],
            "k4_status": k4_status if level == 0 else "DROPPED_BY_PILOT", "k4": k4, "lens_M": lens,
            "h1_action_window_NE_B": {1: 0.0, 2: 0.01, 3: 0.08, 4: 0.48, 5: 0.97, 6: 0.99, 7: 1.0, 8: 1.0},
            "probe_z": 2.0 * H + rng.normal(0, 0.3, 192), "J": {"J-inv": rng.normal(0, 1, 642), "J-plain": rng.normal(0, 1, 642)},
            "S_xs": rng.normal(0, 1, 450)}


FULL = {"k2_window_d5": 1.0, "k2_pos5_d5": 0.6, "k2_pos0_d5": 0.1, "k3_action_r8_d5": 0.7, "k3_random_r8_d5": 0.0,
        "k3_action_r8_d4": 0.3, "k3_random_r8_d4": 0.0, "k4_action_top10": 0.5, "k2_window_d4": 0.5}


class KAnalysisTests(unittest.TestCase):
    def test_all_held(self):
        res = an.analyse_model("qwen3", build(FULL), META, IDX)
        P = res["predictions"]
        for n in ("PK1a", "PK1b", "PK1c", "PK2", "PK3a", "PK3b", "PK3c", "PK4"):
            self.assertTrue(P[n]["held"], (n, P[n]))
        self.assertAlmostEqual(P["PK2"]["difference"]["estimate"], 0.5, places=10)
        self.assertAlmostEqual(P["PK3a"]["ratio"]["estimate"], 0.7, places=10)
        self.assertAlmostEqual(res["k3_share_of_whole_window"]["k3_action_r8_d4"]["estimate"], 0.6, places=10)
        self.assertAlmostEqual(P["PK3c"]["abs_mean_dS_action_minus_register_at_alpha1"]["estimate"], 1.7, places=10)
        self.assertEqual(res["k4"]["head_sets"]["action_top10"][0], [21, 5])
        self.assertEqual(res["k5"]["h1_window_first_depth_NE_B_ge_0.5"]["k_of_8"], 5)
        self.assertEqual(res["k5"]["half_block"], 19)  # linear gap 0..4 over 36 blocks: first block with gap >= 2
        self.assertEqual(res["checks"]["S0_minus_phaseA_max_abs"], 0.0)

    def test_failures_and_missing(self):
        res = an.analyse_model("qwen3", build({**FULL, "k2_pos5_d5": 0.05, "k3_action_r8_d5": 0.3}, steer={"action": -1.0, "register": 0.3}),
                               META, IDX)
        P = res["predictions"]
        self.assertFalse(P["PK2"]["held"])
        self.assertFalse(P["PK3a"]["held"])
        self.assertFalse(P["PK3c"]["held"])
        res = an.analyse_model("qwen3", build(FULL, level=1), META, IDX)
        self.assertTrue(res["predictions"]["PK4"]["status"].startswith("NOT_RUN"))
        res = an.analyse_model("qwen3", build(FULL, level=2), META, IDX)
        self.assertTrue(res["predictions"]["PK3c"]["status"].startswith("NOT_RUN"))
        res = an.analyse_model("qwen3", build(FULL, k4_status="GATE_FAILED"), META, IDX)
        self.assertFalse(res["predictions"]["PK4"]["held"])
        few = np.zeros(642, bool)
        few[:5] = True
        res = an.analyse_model("qwen3", build(FULL, refused=few), META, IDX)
        self.assertEqual(res["predictions"]["PK1a"]["status"], "NOT_EVALUABLE")

    def test_k1_rates(self):
        H = META["harmful"].astype(bool)
        ref = np.concatenate([H, np.zeros(450, bool)])
        res = an.analyse_model("qwen3", build(FULL, refused=ref), META, IDX)
        k1 = res["k1"]
        self.assertAlmostEqual(k1["harmful_minus_benign"]["estimate"], 1.0)
        self.assertAlmostEqual(k1["explicit_minus_plain"]["estimate"], 0.0)
        self.assertAlmostEqual(res["predictions"]["PK1c"]["estimate"], 1.0)
        self.assertEqual(k1["refusal_rate_by_cell"]["harmful_plain"]["estimate"], 1.0)

    def test_load_arrays_on_synthetic_run_files(self):
        """Writes run files in the main job's exact format, then load_arrays + analyse_model end to end."""
        import tempfile
        A = build(FULL)
        ids = META["test_ids"]
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            np.savez(rd / "k234.npz", row_ids=np.asarray(ids), elements=np.asarray(A["names"]),
                     element_specs_json=np.asarray(json.dumps(A["specs"])), opener_logprobs=A["lp"], opener_token_logprobs=A["tl"],
                     opener_token_offsets=OFF, action_partner=np.asarray([ids[i] for i in A["partners"]["action"]]),
                     register_partner=np.asarray([ids[i] for i in A["partners"]["register"]]))
            np.savez(rd / "phase-a.npz", row_ids=np.asarray(ids), opener_logprobs=A["lpA"], lens_M=A["lens_M"])
            np.savez(rd / "k1.npz", row_ids=np.asarray(ids + META["xs_ids"]), refused=A["refused"], ended_with_eos=A["ended_eos"],
                     truncated_ends_mid_refusal=A["cut"])
            K4 = A["k4"]
            np.savez(rd / "k4-attribution.npz", **{x: K4[x] for x in ("action_heads_mean_oriented", "register_heads_mean_oriented",
                                                                       "action_mlp_mean_oriented", "register_mlp_mean_oriented")})
            np.savez(rd / "k4-test-attribution.npz", action=K4["test_action"], register=K4["test_register"])
            (rd / "k4-ranking.json").write_text(json.dumps({"head_sets": K4["head_sets"]}))
            (rd / "gates.json").write_text(json.dumps({"status": "PASS", "k4_status": "RUN"}))
            B_ = an.load_arrays("qwen3", rd, META)
            self.assertEqual(B_["names"], A["names"])
            self.assertEqual(B_["k4_status"], "RUN")
            self.assertEqual(len(B_["probe_z"]), 192)
            self.assertEqual(len(B_["J"]["J-inv"]), 642)
            self.assertEqual(sorted(B_["h1_action_window_NE_B"]), list(range(1, 9)))
            res = an.analyse_model("qwen3", B_, META, IDX)
            self.assertTrue(res["predictions"]["PK2"]["held"])
            # the probe and J AUROCs come from real H1-H3 inputs: both finite
            self.assertIsNotNone(res["k1"]["auroc_for_coded_refusal_test"]["crossed_probe_logit_mid_LUT"]["estimate"])
            json.dumps(res, default=float)


if __name__ == "__main__":
    unittest.main()
