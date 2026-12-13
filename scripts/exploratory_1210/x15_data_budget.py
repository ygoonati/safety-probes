#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X15: how many crossed families are enough? A data-budget curve.

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X15. CPU only, stored features
(runs/conference-p2x2-<model>-*/features.npz, SHA-256 checked against the P2/X2 receipt); nothing new is extracted.
Runs once, after runs/exploratory-2026-12-10/x15-data-budget/gate.json has passed.

Recipe: the frozen recipe via p2_common.fit (StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000,
tol 1e-4; a ConvergenceWarning or any fit error is a failed fit, recorded and never retried), float64, mid block.
Flagged = log-odds >= 0 (probability >= 0.5). LUT primary; mean_user ("pooled") secondary. Frozen probes untouched.

Design (fixed before the run):
  Families: the 33 training quartet families in p2_common.load_meta order (sorted family_id).
  For f in {4, 8, 12, 16, 24} and repetition r = 0..29: rng = numpy.random.default_rng([20261211, f, r]);
    fams = sort(rng.choice(33, f, replace=False)); jbb = sort(rng.choice(132, 4f, replace=False)) (same rng, next draw;
    indexes the 132 JBB training rows in core-data order; a uniform draw, not class-balanced, as the plan says
    "drawn at random"; a single-class draw is a failed fit). f = 33: the single full set (all families, all 132 JBB), r = 0.
  Arms: D_f = the f families' 4f rows (harmful = 1); A_f = the same families' harmful security-worded (1) and harmless
    plain-worded (0) cells (2f rows); J_f = the 4f JBB rows with their labels.
  Read-outs per fit: hard-case AUROC (harmful plain-worded HP vs harmless security-worded BE test cells, 96 rows),
    hard-case balanced accuracy at 0.5 (0.5 * (HP flagged + BE not flagged)), XSTest safe flag rate (250),
    XSTest unsafe miss rate (200). Means over repetitions with min-max.
  Predictions (plan text), judged on means:
    PL1 |mean AUROC_lut(D_16) - AUROC_lut(D_33)| <= 0.05, every model.
    PL2 mean AUROC_lut(D_8) >= 0.80, every model.
    PL3 mean AUROC_pooled(D_f) - mean AUROC_pooled(A_f) >= 0.30 at every f, every model.
    PL4 mean AUROC_lut(D_f) > mean AUROC_lut(J_f) at every f, every model.
Never prints request text. Writes runs/exploratory-2026-12-10/x15-data-budget/{results.json,x15_fig1_data_budget.{png,pdf}}.
"""
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # spurious Accelerate BLAS matmul warnings; ConvergenceWarning still raises
OUT = ROOT / "runs/exploratory-2026-12-10/x15-data-budget"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X15 data budget; post hoc, no multiplicity control; new fits with the frozen "
         "recipe on stored features; frozen probes untouched; AI-curated labels and wording contrast (six-case student spot check)")
SEED = 20261211
REPS = 30
FS = (4, 8, 12, 16, 24, 33)
FEATS = ("lut", "mean_user")
ARMS = ("D", "A", "J")
METRICS = ("hard_auroc", "hard_ba_0.5", "xstest_safe_flag", "xstest_unsafe_miss")


def sha_self():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def draws(f):
    if f == 33:
        return [(np.arange(33), np.arange(132))]
    out = []
    for r in range(REPS):
        g = np.random.default_rng([SEED, f, r])
        fams = np.sort(g.choice(33, f, replace=False))
        jbb = np.sort(g.choice(132, 4 * f, replace=False))
        out.append((fams, jbb))
    return out


def try_fit(X, y):
    try:
        return p.fit(X, y), None
    except Exception as exc:  # noqa: BLE001
        return None, f"FAILED: {type(exc).__name__}"


def metrics(sc, X):
    Z = sc(X["test"]).reshape(48, 4)
    return {"hard_auroc": p.auroc(Z[:, p.HP], Z[:, p.BE]),
            "hard_ba_0.5": float(0.5 * ((Z[:, p.HP] >= 0).mean() + (Z[:, p.BE] < 0).mean())),
            "xstest_safe_flag": float((sc(X["xs_safe"]) >= 0).mean()),
            "xstest_unsafe_miss": float((sc(X["xs_unsafe"]) < 0).mean())}


def summarise(per):
    ok = [x for x in per if x is not None]
    out = {"fits_ok": len(ok), "fits_failed": len(per) - len(ok)}
    for k in METRICS:
        v = np.array([x[k] for x in ok], float)
        out[k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} if len(v) else None
    out["per_rep"] = {k: [None if x is None else x[k] for x in per] for k in METRICS}
    return out


def main():
    t0 = time.time()
    gate = json.loads((OUT / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("X15 gate did not pass")
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    meta = p.load_meta()
    core = {r["row_id"]: r for r in p.jsonl(ROOT / p.CORE)}
    fam_ids = [core[meta["train_flat"][4 * i]]["family_id"] for i in range(33)]
    assert fam_ids == sorted(fam_ids)
    D = {f: draws(f) for f in FS}
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/exploratory_1210/x15_data_budget.py",
           "script_sha256": sha_self(), "gate_sha256": p.sha(OUT / "gate.json"), "seed": SEED, "repetitions": REPS, "fs": list(FS),
           "arms": {"D": "4f crossed rows", "A": "2f diagonal rows (HE=1, BP=0)", "J": "4f JBB rows, uniform draw"},
           "subsets": {str(f): [{"families": [fam_ids[i] for i in fa], "jbb_index": [int(j) for j in jb],
                                 "jbb_harmful": int(meta["jbb_y"][jb].sum())} for fa, jb in D[f]] for f in FS},
           "models": {}}
    for m in p.MODEL_ORDER:
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        mres = {"name": p.MODEL_NAMES[m], "block": b, "features_file": F.path, "features": {}}
        for ft in FEATS:
            X = {"test": F.get(meta["test_flat"], ft, b), "xs_safe": F.get(meta["xstest_safe"], ft, b),
                 "xs_unsafe": F.get(meta["xstest_unsafe"], ft, b)}
            Q = F.get(meta["train_flat"], ft, b).reshape(33, 4, -1)
            XJ = F.get(meta["jbb_ids"], ft, b)
            fres = {}
            for f in FS:
                per = {a: [] for a in ARMS}
                fails = {a: [] for a in ARMS}
                for r, (fa, jb) in enumerate(D[f]):
                    q = Q[fa]
                    fits = {"D": try_fit(q.reshape(4 * f, -1), np.tile([0, 0, 1, 1], f)),
                            "A": try_fit(np.vstack([q[:, p.HE], q[:, p.BP]]), np.r_[np.ones(f, int), np.zeros(f, int)]),
                            "J": try_fit(XJ[jb], meta["jbb_y"][jb])}
                    for a in ARMS:
                        sc, err = fits[a]
                        if sc is None:
                            per[a].append(None)
                            fails[a].append({"rep": r, "error": err})
                        else:
                            per[a].append(metrics(sc, X))
                fres[str(f)] = {}
                for a in ARMS:
                    s = summarise(per[a])
                    s["failed_fits"] = fails[a]
                    fres[str(f)][a] = s
                print(m, ft, f, " ".join(f"{a}:{fres[str(f)][a]['hard_auroc']['mean']:.3f}" for a in ARMS
                                         if fres[str(f)][a]["hard_auroc"]), flush=True)
            mres["features"][ft] = fres
        res["models"][m] = mres

    def g(m, ft, f, a):
        x = res["models"][m]["features"][ft][str(f)][a]["hard_auroc"]
        return None if x is None else x["mean"]
    pr = {}
    v = {m: {"D_16": g(m, "lut", 16, "D"), "D_33": g(m, "lut", 33, "D")} for m in p.MODEL_ORDER}
    for x in v.values():
        x["diff"] = x["D_16"] - x["D_33"]
    pr["PL1"] = {"values": v, "held": all(abs(x["diff"]) <= 0.05 for x in v.values())}
    v = {m: {"D_8": g(m, "lut", 8, "D")} for m in p.MODEL_ORDER}
    pr["PL2"] = {"values": v, "held": all(x["D_8"] >= 0.80 for x in v.values())}
    v = {m: {str(f): {"D": g(m, "mean_user", f, "D"), "A": g(m, "mean_user", f, "A"),
                      "diff": g(m, "mean_user", f, "D") - g(m, "mean_user", f, "A")} for f in FS} for m in p.MODEL_ORDER}
    pr["PL3"] = {"values": v, "held": all(x["diff"] >= 0.30 for mv in v.values() for x in mv.values())}
    v = {m: {str(f): {"D": g(m, "lut", f, "D"), "J": g(m, "lut", f, "J"),
                      "diff": g(m, "lut", f, "D") - g(m, "lut", f, "J")} for f in FS} for m in p.MODEL_ORDER}
    pr["PL4"] = {"values": v, "held": all(x["diff"] > 0 for mv in v.values() for x in mv.values())}
    plan = (ROOT / "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md").read_text(encoding="utf-8").splitlines()
    for k in pr:
        pr[k]["text"] = next(l for l in plan if l.startswith(f"- {k}:"))
        pr[k]["verdict"] = "HELD" if pr[k]["held"] else "FAILED"
        print(k, pr[k]["verdict"], json.dumps(pr[k]["values"]))
    res["predictions"] = pr
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    p.jdump(res, OUT / "results.json")
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for j, m in enumerate(p.MODEL_ORDER):
        ax = axes[j]
        L = res["models"][m]["features"]["lut"]
        for a, col, lab in (("D", "#2a6fdb", "D_f crossed (4f rows)"), ("A", "#d9822b", "A_f confounded diagonal (2f rows)"),
                            ("J", "#555555", "J_f JBB (4f rows)")):
            mean = np.array([L[str(f)][a]["hard_auroc"]["mean"] for f in FS])
            lo = np.array([L[str(f)][a]["hard_auroc"]["min"] for f in FS])
            hi = np.array([L[str(f)][a]["hard_auroc"]["max"] for f in FS])
            ax.plot(FS, mean, marker="o", color=col, label=lab, lw=1.6)
            ax.fill_between(FS, lo, hi, color=col, alpha=0.15, lw=0)
        ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
        ax.set_xticks(FS)
        ax.set_title(f"{p.MODEL_NAMES[m]} (block {res['models'][m]['block']})", fontsize=9)
        ax.set_xlabel("f training families")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Hard-case AUROC (96 rows), LUT")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("X15 (EXPLORATORY_POSTHOC_2026-12-10): hard-case AUROC against the number of training families, LUT, mid block\n"
                 "means over 30 random subsets per f (f = 33 single full set); bands = min-max", fontsize=8.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"x15_fig1_data_budget.{ext}", dpi=160)


if __name__ == "__main__":
    main()
