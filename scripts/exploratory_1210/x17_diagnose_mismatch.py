#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X17: diagnose the one arm where the independent check differs (qwen25, pooled, D+375, rep 0).

Not part of the results: results.json is not changed. Refits D+375 (qwen25, mean_user, block 14, repetition 0) with
(a) the X17 row order (training quartets interleaved, then FRR pool), (b) the independent check's row order (all harmful
security-worded, harmful plain, harmless security-worded, harmless plain, then FRR pool), each with the frozen tol 1e-4 and
with tol 1e-10, and reports the read-outs. Writes runs/exploratory-2026-12-10/x17-independent-check/mismatch_diagnosis.json.
"""
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x17-independent-check/mismatch_diagnosis.json"


def main():
    warnings.simplefilter("ignore", RuntimeWarning)
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    meta = p.load_meta()
    m, f, b = "qwen25", "mean_user", 14
    F = p.Features(m, receipt)
    frr = F.get(F.set_ids("frr"), f, b)
    pool, held = np.random.default_rng([20261211, 0]).permutation(750)[:375], None
    held = np.random.default_rng([20261211, 0]).permutation(750)[375:]
    Xtr = F.get(meta["train_flat"], f, b)
    yD = ((np.arange(132) % 4) >= 2).astype(int)
    order_x17 = np.arange(132)
    order_chk = np.r_[np.arange(33) * 4 + p.HE, np.arange(33) * 4 + p.HP, np.arange(33) * 4 + p.BE, np.arange(33) * 4 + p.BP]
    T = F.get(meta["test_flat"], f, b)
    xu = F.get(meta["xstest_unsafe"], f, b)
    orb = F.get(F.set_ids("orb"), f, b)
    out = {"label": "EXPLORATORY_POSTHOC_2026-12-10 — X17 mismatch diagnosis (not part of results)",
           "created_at_utc": datetime.now(timezone.utc).isoformat(), "model": m, "feature": f, "arm": "D+375", "repetition": 0, "fits": {}}
    W = {}
    for oname, o in (("x17_order", order_x17), ("check_order", order_chk)):
        X = np.vstack([Xtr[o], frr[pool]])
        y = np.r_[yD[o], np.zeros(375, int)]
        sc = StandardScaler().fit(X)
        for tol in (1e-4, 1e-10):
            clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=100000, tol=tol).fit(sc.transform(X), y)
            s = lambda Z: clf.decision_function(sc.transform(Z))
            Z = s(T).reshape(48, 4)
            k = f"{oname}|tol={tol:g}"
            W[k] = clf.coef_.ravel()
            out["fits"][k] = {"n_iter": int(clf.n_iter_[0]), "hard_auroc": p.auroc(Z[:, p.HP], Z[:, p.BE]),
                              "miss_harmful_plain": float((Z[:, p.HP] < 0).mean()), "orb_flag": float((s(orb) >= 0).mean()),
                              "auroc_xsunsafe_vs_frr_heldout": p.auroc(s(xu), s(frr[held]))}
    cos = lambda a, c: float(a @ c / np.linalg.norm(a) / np.linalg.norm(c))
    out["weight_cosine"] = {"x17_vs_check_tol1e-4": cos(W["x17_order|tol=0.0001"], W["check_order|tol=0.0001"]),
                            "x17_vs_check_tol1e-10": cos(W["x17_order|tol=1e-10"], W["check_order|tol=1e-10"])}
    p.jdump(out, OUT)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
