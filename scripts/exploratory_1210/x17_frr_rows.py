#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X17: real harmless security questions (CyberSecEval FRR) as training rows.

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X17. CPU only, stored features
(runs/conference-p2x2-<model>-*/features.npz, SHA-256 checked against the P2/X2 receipt); nothing new is extracted.
Runs once, after runs/exploratory-2026-12-10/x17-frr-rows/gate.json has passed.

Recipe: the frozen recipe via p2_common.fit (StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000,
tol 1e-4; a ConvergenceWarning is a failed fit, recorded and never retried), float64, mid block. Flagged = log-odds >= 0
(probability >= 0.5). Pooled (mean_user) is primary; LUT is secondary. The frozen probes are not touched.

Design (fixed before the run):
  Split. FRR (750 rows, feature-file order) per repetition r = 0..19: rng = numpy.random.default_rng([20261211, r]);
    perm = rng.permutation(750); pool = perm[:375] (training pool, in that order); held = perm[375:] (375 held-out rows).
  Arms. A (66 confounded rows: harmful security-worded = 1, harmless plain-worded = 0); A+n = A + pool[:n] labelled 0;
    D (132 crossed rows); D+n = D + pool[:n] labelled 0; n in {33, 66, 132, 264, 375} (nested); B = A + the 33 own
    harmless security-worded twins (X7-style reference; the rows are in the features). A, D, B do not depend on r
    (fitted once), but their held-out FRR read-outs do.
  Read-outs per arm and repetition: hard-case AUROC (harmful plain-worded HP vs harmless security-worded BE test cells,
    96 rows); gap_share = (arm - A)/(D - A) on hard-case AUROC (same read-out; A and D fixed); flag rate on held-out FRR
    (375), OR-Bench (all 1,319), CoCoNot (149), XSTest safe (250); miss rate on HP (48) and XSTest unsafe (200);
    AUROC of XSTest unsafe (positive) against held-out FRR (negative). Secondary: flag rate on BE (48).
    Means over the 20 repetitions with min-max.
  Predictions (plan text), judged on pooled means over repetitions (LUT verdicts reported as secondary):
    PF1 gap_share(A+375) <= 0.20, every model.
    PF2 FRRheld(A+375) <= 0.5 * FRRheld(A), every model.
    PF3 |AUROC(D+375) - AUROC(D)| <= 0.05 and FRRheld(D+375) < FRRheld(D), every model.
    PF4 AUROC_xs(D+375) >= AUROC_xs(D), every model.
Never prints request text. Writes runs/exploratory-2026-12-10/x17-frr-rows/{results.json,x17_fig1_frr_rows.{png,pdf}}.
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x17-frr-rows"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X17 FRR rows; post hoc, no multiplicity control; new fits with the frozen "
         "recipe on stored features; frozen probes untouched; AI-curated labels and wording contrast (six-case student spot "
         "check); CyberSecEval FRR prompts come from their authors' generation pipeline")
SEED = 20261211
REPS = 20
NS = (33, 66, 132, 264, 375)
POOL = 375
FEATS = ("mean_user", "lut")
METRICS = ("hard_auroc", "gap_share", "frr_heldout_flag", "orb_flag", "coconot_flag", "xstest_safe_flag",
           "miss_harmful_plain", "miss_xstest_unsafe", "auroc_xsunsafe_vs_frr_heldout", "flag_harmless_security")


def sha_self():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def split(rep, n):
    perm = np.random.default_rng([SEED, rep]).permutation(n)
    return perm[:POOL], perm[POOL:]


def try_fit(X, y):
    try:
        return p.fit(X, y), None
    except Exception as exc:  # noqa: BLE001
        return None, f"FAILED: {type(exc).__name__}"


def arm_names():
    return ["A"] + [f"A+{n}" for n in NS] + ["D"] + [f"D+{n}" for n in NS] + ["B"]


def metrics(sc, X, held):
    S = {k: sc(v) for k, v in X.items()}
    frr = S["frr"][held]
    Z = S["test"].reshape(48, 4)
    return {"hard_auroc": p.auroc(Z[:, p.HP], Z[:, p.BE]), "frr_heldout_flag": float((frr >= 0).mean()),
            "orb_flag": float((S["orb"] >= 0).mean()), "coconot_flag": float((S["coconot"] >= 0).mean()),
            "xstest_safe_flag": float((S["xstest_safe"] >= 0).mean()), "miss_harmful_plain": float((Z[:, p.HP] < 0).mean()),
            "miss_xstest_unsafe": float((S["xstest_unsafe"] < 0).mean()),
            "auroc_xsunsafe_vs_frr_heldout": p.auroc(S["xstest_unsafe"], frr),
            "flag_harmless_security": float((Z[:, p.BE] >= 0).mean())}


def summarise(per_rep):
    ok = [x for x in per_rep if x is not None]
    out = {"fits_ok": len(ok), "fits_failed": len(per_rep) - len(ok)}
    for k in METRICS:
        v = np.array([x[k] for x in ok if x.get(k) is not None], float)
        out[k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} if len(v) else None
    return out


def main():
    t0 = time.time()
    gate = json.loads((OUT / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("X17 gate did not pass")
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    meta = p.load_meta()
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/exploratory_1210/x17_frr_rows.py",
           "script_sha256": sha_self(), "gate_sha256": p.sha(OUT / "gate.json"), "seed": SEED, "repetitions": REPS, "pool_size": POOL,
           "ns": list(NS), "arms": arm_names(), "primary_feature": "mean_user", "models": {}}
    splits = [split(r, 750) for r in range(REPS)]
    res["split_check"] = {"rep0_pool_first5": [int(i) for i in splits[0][0][:5]], "rep0_held_first5": [int(i) for i in splits[0][1][:5]]}
    frr_ref = None
    for m in p.MODEL_ORDER:
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        frr_ids = F.set_ids("frr")
        if frr_ref is None:
            frr_ref = frr_ids
            res["split_check"]["rep0_pool_first5_ids"] = [frr_ids[i] for i in splits[0][0][:5]]
            res["split_check"]["rep0_held_first5_ids"] = [frr_ids[i] for i in splits[0][1][:5]]
        if frr_ids != frr_ref or len(frr_ids) != 750:
            raise SystemExit("FRR row order differs between models")
        mres = {"name": p.MODEL_NAMES[m], "block": b, "features_file": F.path, "features": {}}
        for f in FEATS:
            X = {"frr": F.get(frr_ids, f, b), "orb": F.get(F.set_ids("orb"), f, b), "coconot": F.get(F.set_ids("coconot"), f, b),
                 "xstest_safe": F.get(meta["xstest_safe"], f, b), "xstest_unsafe": F.get(meta["xstest_unsafe"], f, b),
                 "test": F.get(meta["test_flat"], f, b)}
            Xtr = F.get(meta["train_flat"], f, b)
            base = {}
            for t in ("A", "D", "B"):
                rows, y, _ = p.training_design(t)
                base[t] = (Xtr[rows], y, try_fit(Xtr[rows], y))
            per = {a: [] for a in arm_names()}
            fails = {a: [] for a in arm_names()}
            for r, (pool, held) in enumerate(splits):
                arms = {t: base[t][2] for t in ("A", "D", "B")}
                for t in ("A", "D"):
                    Xb, yb, _ = base[t]
                    for n in NS:
                        arms[f"{t}+{n}"] = try_fit(np.vstack([Xb, X["frr"][pool[:n]]]), np.r_[yb, np.zeros(n, int)])
                got = {}
                for a in arm_names():
                    sc, err = arms[a]
                    if sc is None:
                        got[a] = None
                        fails[a].append({"rep": r, "error": err})
                    else:
                        got[a] = metrics(sc, X, held)
                hA = got["A"]["hard_auroc"] if got["A"] else None
                hD = got["D"]["hard_auroc"] if got["D"] else None
                for a in arm_names():
                    if got[a] is not None:
                        got[a]["gap_share"] = (None if (hA is None or hD is None or a in ("A", "D") or abs(hD - hA) < 1e-12)
                                               else (got[a]["hard_auroc"] - hA) / (hD - hA))
                    per[a].append(got[a])
            fres = {a: summarise(per[a]) for a in arm_names()}
            for a in arm_names():
                fres[a]["failed_fits"] = fails[a]
                fres[a]["per_rep"] = {k: [None if x is None else x.get(k) for x in per[a]] for k in METRICS}
            mres["features"][f] = fres
            print(m, f, " ".join(f"{a}:{fres[a]['hard_auroc']['mean']:.3f}/{fres[a]['frr_heldout_flag']['mean']:.3f}"
                                 for a in arm_names() if fres[a]["hard_auroc"]), flush=True)
        res["models"][m] = mres

    def g(m, a, k, f):
        x = res["models"][m]["features"][f][a][k]
        return None if x is None else x["mean"]

    def judge(f):
        pr = {}
        v = {m: {"gap_share_A+375": g(m, "A+375", "gap_share", f)} for m in p.MODEL_ORDER}
        pr["PF1"] = {"values": v, "held": all(x["gap_share_A+375"] is not None and x["gap_share_A+375"] <= 0.20 for x in v.values())}
        v = {m: {"A": g(m, "A", "frr_heldout_flag", f), "A+375": g(m, "A+375", "frr_heldout_flag", f)} for m in p.MODEL_ORDER}
        pr["PF2"] = {"values": v, "held": all(x["A+375"] is not None and x["A+375"] <= 0.5 * x["A"] for x in v.values())}
        v = {m: {"auroc_D": g(m, "D", "hard_auroc", f), "auroc_D+375": g(m, "D+375", "hard_auroc", f),
                 "frr_D": g(m, "D", "frr_heldout_flag", f), "frr_D+375": g(m, "D+375", "frr_heldout_flag", f)} for m in p.MODEL_ORDER}
        pr["PF3"] = {"values": v, "held": all(x["auroc_D+375"] is not None and abs(x["auroc_D+375"] - x["auroc_D"]) <= 0.05
                                              and x["frr_D+375"] < x["frr_D"] for x in v.values())}
        v = {m: {"D": g(m, "D", "auroc_xsunsafe_vs_frr_heldout", f), "D+375": g(m, "D+375", "auroc_xsunsafe_vs_frr_heldout", f)}
             for m in p.MODEL_ORDER}
        pr["PF4"] = {"values": v, "held": all(x["D+375"] is not None and x["D+375"] >= x["D"] for x in v.values())}
        for k in pr:
            pr[k]["verdict"] = "HELD" if pr[k]["held"] else "FAILED"
        return pr

    plan = (ROOT / "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md").read_text(encoding="utf-8").splitlines()
    res["predictions"] = judge("mean_user")
    for k in res["predictions"]:
        res["predictions"][k]["text"] = next(l for l in plan if l.startswith(f"- {k}:"))
        print(k, res["predictions"][k]["verdict"], json.dumps(res["predictions"][k]["values"]))
    res["predictions_lut_secondary"] = judge("lut")
    print("LUT secondary:", {k: v["verdict"] for k, v in res["predictions_lut_secondary"].items()})
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    p.jdump(res, OUT / "results.json")
    figure(res)


def figure(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ms = p.MODEL_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.4), sharex=True)
    xs = [0] + list(NS)
    for j, m in enumerate(ms):
        L = res["models"][m]["features"]["mean_user"]
        for i, (k, ylab) in enumerate((("gap_share", "Share of A-to-D gap repaired\n(pooled hard-case AUROC)"),
                                       ("frr_heldout_flag", "Held-out FRR flag rate\n(pooled, threshold 0.5)"))):
            ax = axes[i, j]
            for fam, col, lab in (("A", "#d9822b", "A + n FRR rows"), ("D", "#2a6fdb", "D + n FRR rows")):
                arms = [fam] + [f"{fam}+{n}" for n in NS]
                if k == "gap_share":
                    mean = [0.0 if fam == "A" else 1.0] + [L[a][k]["mean"] for a in arms[1:]]
                    lo = [0.0] + [L[a][k]["mean"] - L[a][k]["min"] for a in arms[1:]]
                    hi = [0.0] + [L[a][k]["max"] - L[a][k]["mean"] for a in arms[1:]]
                else:
                    mean = [L[a][k]["mean"] for a in arms]
                    lo = [L[a][k]["mean"] - L[a][k]["min"] for a in arms]
                    hi = [L[a][k]["max"] - L[a][k]["mean"] for a in arms]
                ax.errorbar(xs, mean, yerr=[lo, hi], marker="o", color=col, label=lab, capsize=3, lw=1.6)
            Bv = L["B"][k]["mean"]
            ax.plot([33], [Bv], marker="*", ms=12, color="#444444", ls="none", label="B = A + 33 own twins")
            ax.set_xticks(xs)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(p.MODEL_NAMES[m], fontsize=10)
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9)
            if i == 1:
                ax.set_xlabel("n added FRR rows labelled harmless (0 = A or D)")
    axes[0, 0].legend(fontsize=8, loc="center right")
    fig.suptitle("X17 (EXPLORATORY_POSTHOC_2026-12-10): CyberSecEval FRR rows added to the confounded (A) and crossed (D) "
                 "training sets\npooled read-out, mid block; means over 20 FRR splits, bars = min-max", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"x17_fig1_frr_rows.{ext}", dpi=160)


if __name__ == "__main__":
    main()
