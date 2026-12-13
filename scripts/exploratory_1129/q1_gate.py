"""EXPLORATORY_POSTHOC_2026-11-29 — track Q1 gate.

Reproduces (i) Spearman(S, mid-site crossed probe) on the 192 authored test rows (G1: 0.355,
0.202, 0.562) and (ii) the K1 coded-refusal counts (XSTest unsafe 154/151/190 of 200, safe
13/10/17 of 250, authored 7/1/12 of 192). Writes gate.json; exits non-zero on any mismatch.
"""
import json
import sys

import numpy as np
from scipy.stats import spearmanr

import q1_common as q

TARGET_RHO = {"qwen3_4b": 0.36, "qwen25_7b": 0.20, "llama31_8b": 0.56}
TARGET_N = {"qwen3_4b": (154, 13, 7), "qwen25_7b": (151, 10, 1), "llama31_8b": (190, 17, 12)}


def main():
    meta = q.load_meta()
    out = {"label": q.LABEL + " — Q1 gate", "models": {}}
    ok = True
    for key in q.MODEL_ORDER:
        m = q.MODELS[key]
        cache = q.Cache(m["files"])
        b = m["mid"]
        model = q.fit_probe(cache.get("train", b, meta["custom_ids"]), meta["custom_y"])
        z = q.logit(q.harmful_scores(model, cache.get("test", b, meta["test_ids"])))
        S_t, S_x, c0 = q.load_S(key, meta)
        rho = float(spearmanr(z, S_t).statistic)
        ref_t, ref_x = q.load_refused(key, meta)
        n = (int(ref_x[meta["xs_y"] == 1].sum()), int(ref_x[meta["xs_y"] == 0].sum()), int(ref_t.sum()))
        rho_ok = round(rho, 2) == TARGET_RHO[key]
        n_ok = n == TARGET_N[key]
        ok &= rho_ok and n_ok
        out["models"][key] = {"block": b, "spearman_S_crossed_authored": rho, "target": TARGET_RHO[key], "rho_pass": rho_ok,
                              "coded_refused_xs_unsafe_xs_safe_authored": n, "target_counts": TARGET_N[key], "counts_pass": n_ok,
                              "g1_context_index_C0": c0}
        print(key, round(rho, 4), n, "PASS" if rho_ok and n_ok else "FAIL")
        del cache
    out["gate"] = "PASS" if ok else "FAIL"
    (q.OUT / "gate.json").write_text(json.dumps(out, indent=2))
    print("GATE", out["gate"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
