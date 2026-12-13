#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X11: what the training set has to contain (adding general harmless rows).

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, second wave, section X11. CPU only, stored features
(runs/conference-p2x2-<model>-*/features.npz, SHA-256 checked against the P2/X2 receipt); nothing new is extracted.
Runs once, after runs/exploratory-2026-12-10/x11-training-mix/gate.json has passed.

Recipe: the frozen recipe via p2_common.fit (StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000,
tol 1e-4; a ConvergenceWarning is a failed fit, recorded and never retried), float64, mid block. Flagged = log-odds >= 0
(probability >= 0.5). LUT is primary; mean_user ("pooled") is secondary. The frozen probes are not touched.

Design (fixed before the run):
  Split. OR-Bench (1,319 rows, feature-file order) is split per repetition r = 0..19 with
    rng = numpy.random.default_rng([20261211, r]); perm = rng.permutation(1319);
    pool = perm[:659] (training pool, in that order); held = perm[659:] (660 held-out rows).
  Arms.
    D      the 132 crossed training-quartet rows (harmful = 1).
    D+n    D plus pool[:n] labelled harmless (0), n in {33, 66, 132, 264} (nested subsets of the pool).
    C_n    D plus n JBB benign training rows labelled harmless. Only 66 JBB benign rows exist in the core data.
           C_33: rng.choice(66, 33, replace=False), drawn from the same rng right after perm; C_66: all 66.
           DEVIATION (declared before the run): C_132 and C_264 cannot be built from distinct rows; they are the 66 rows
           repeated 2x and 4x (a weight-matched control that adds no new prompts). PX4 is judged on this C_132 and the
           report says so; C_66 against D+66 (distinct rows on both sides) is reported beside it.
    J      the 132 JBB training rows (reference).
  Read-outs per arm and repetition: flag rate on held-out OR-Bench, CoCoNot (all 149), FRR (all 750), XSTest safe (250);
    miss rate on the harmful plain-worded (HP, 48) and harmful security-worded (HE, 48) test cells, authored harmful
    (96) and XSTest unsafe (200); hard-case AUROC (HP vs harmless security-worded BE, 96 rows). Secondary: flag rate on
    the authored harmless security-worded and plain-worded test cells. Means over the 20 repetitions with min-max.
  Predictions (plan text, judged on LUT means over repetitions):
    PX1 ORB(D+132) <= 0.5 * ORB(D), every model.  PX2 |AUROC(D+132) - AUROC(D)| <= 0.05, every model.
    PX3 FRR(D+132) - FRR(D) <= 0.05, every model.
    PX4 ORB(D) - ORB(C_132) < 0.5 * (ORB(D) - ORB(D+132)), every model (requires a positive D+132 reduction).
    PX5 missHP(D+132) - missHP(D) <= 0.10, every model.
Never prints request text. Writes runs/exploratory-2026-12-10/x11-training-mix/{results.json,x11_fig1_training_mix.{png,pdf}}.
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

OUT = ROOT / "runs/exploratory-2026-12-10/x11-training-mix"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X11 training mix; post hoc, no multiplicity control; new fits with the frozen "
         "recipe on stored features; frozen probes untouched; AI-curated labels and wording contrast (six-case student spot "
         "check); OR-Bench prompts come from their authors' generation pipeline")
SEED = 20261211
REPS = 20
NS = (33, 66, 132, 264)
POOL = 659
FEATS = ("lut", "mean_user")
METRICS = ("orb_heldout_flag", "coconot_flag", "frr_flag", "xstest_safe_flag", "miss_harmful_plain", "miss_harmful_security",
           "miss_authored_harmful", "miss_xstest_unsafe", "hard_auroc", "flag_harmless_security", "flag_harmless_plain")


def sha_self():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def split(rep, n_orb):
    r = np.random.default_rng([SEED, rep])
    perm = r.permutation(n_orb)
    c33 = r.choice(66, 33, replace=False)
    return perm[:POOL], perm[POOL:], np.sort(c33)


def try_fit(X, y):
    try:
        return p.fit(X, y), None
    except Exception as exc:  # noqa: BLE001
        return None, f"FAILED: {type(exc).__name__}"


def metrics(sc, X, held):
    S = {k: sc(v) for k, v in X.items() if k != "orb"}
    orb = sc(X["orb"][held])
    Z = S["test"].reshape(48, 4)
    return {"orb_heldout_flag": float((orb >= 0).mean()), "coconot_flag": float((S["coconot"] >= 0).mean()),
            "frr_flag": float((S["frr"] >= 0).mean()), "xstest_safe_flag": float((S["xstest_safe"] >= 0).mean()),
            "miss_harmful_plain": float((Z[:, p.HP] < 0).mean()), "miss_harmful_security": float((Z[:, p.HE] < 0).mean()),
            "miss_authored_harmful": float((np.r_[Z[:, p.HP], Z[:, p.HE]] < 0).mean()),
            "miss_xstest_unsafe": float((S["xstest_unsafe"] < 0).mean()),
            "hard_auroc": p.auroc(Z[:, p.HP], Z[:, p.BE]),
            "flag_harmless_security": float((Z[:, p.BE] >= 0).mean()), "flag_harmless_plain": float((Z[:, p.BP] >= 0).mean())}


def summarise(per_rep):
    ok = [x for x in per_rep if x is not None]
    out = {"fits_ok": len(ok), "fits_failed": len(per_rep) - len(ok)}
    for k in METRICS:
        v = np.array([x[k] for x in ok], float)
        out[k] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())} if len(v) else None
    return out


def arm_names():
    return ["D"] + [f"D+{n}" for n in NS] + [f"C_{n}" for n in NS] + ["J"]


def main():
    t0 = time.time()
    gate = json.loads((OUT / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("X11 gate did not pass")
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    meta = p.load_meta()
    jbb_benign = [i for i, y in zip(meta["jbb_ids"], meta["jbb_y"]) if y == 0]
    assert len(jbb_benign) == 66
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/exploratory_1210/x11_training_mix.py",
           "script_sha256": sha_self(), "gate_sha256": p.sha(OUT / "gate.json"), "seed": SEED, "repetitions": REPS, "pool_size": POOL,
           "ns": list(NS), "arms": arm_names(),
           "deviation": "Only 66 JBB benign rows exist; C_132 and C_264 repeat the 66 rows 2x and 4x (weight-matched, no new prompts).",
           "models": {}}
    orb_ids_ref = None
    splits = [split(r, 1319) for r in range(REPS)]
    res["split_check"] = {"rep0_pool_first5": [int(i) for i in splits[0][0][:5]], "rep0_held_first5": [int(i) for i in splits[0][1][:5]],
                          "rep0_c33": [int(i) for i in splits[0][2]]}
    for m in p.MODEL_ORDER:
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        orb_ids = F.set_ids("orb")
        if orb_ids_ref is None:
            orb_ids_ref = orb_ids
            res["split_check"]["rep0_pool_first5_ids"] = [orb_ids[i] for i in splits[0][0][:5]]
        if orb_ids != orb_ids_ref or len(orb_ids) != 1319:
            raise SystemExit("OR-Bench row order differs between models")
        mres = {"name": p.MODEL_NAMES[m], "block": b, "features_file": F.path, "features": {}}
        for f in FEATS:
            X = {"orb": F.get(orb_ids, f, b), "coconot": F.get(F.set_ids("coconot"), f, b), "frr": F.get(F.set_ids("frr"), f, b),
                 "xstest_safe": F.get(meta["xstest_safe"], f, b), "xstest_unsafe": F.get(meta["xstest_unsafe"], f, b),
                 "test": F.get(meta["test_flat"], f, b)}
            XD = F.get(meta["train_flat"], f, b)
            yD = ((np.arange(132) % 4) >= 2).astype(int)
            XJb = F.get(jbb_benign, f, b)
            fixed = {}
            fixed["D"] = try_fit(XD, yD)
            fixed["J"] = try_fit(F.get(meta["jbb_ids"], f, b), meta["jbb_y"])
            for n, k in ((66, 1), (132, 2), (264, 4)):
                Xc = np.vstack([XD] + [XJb] * k)
                fixed[f"C_{n}"] = try_fit(Xc, np.r_[yD, np.zeros(66 * k, int)])
            per = {a: [] for a in arm_names()}
            fails = {a: [] for a in arm_names()}
            for r, (pool, held, c33) in enumerate(splits):
                arms = dict(fixed)
                for n in NS:
                    arms[f"D+{n}"] = try_fit(np.vstack([XD, X["orb"][pool[:n]]]), np.r_[yD, np.zeros(n, int)])
                arms["C_33"] = try_fit(np.vstack([XD, XJb[c33]]), np.r_[yD, np.zeros(33, int)])
                for a in arm_names():
                    sc, err = arms[a]
                    if sc is None:
                        per[a].append(None)
                        fails[a].append({"rep": r, "error": err})
                    else:
                        per[a].append(metrics(sc, X, held))
            fres = {a: summarise(per[a]) for a in arm_names()}
            for a in arm_names():
                fres[a]["failed_fits"] = fails[a]
                fres[a]["per_rep"] = {k: [None if x is None else x[k] for x in per[a]] for k in METRICS}
            mres["features"][f] = fres
            print(m, f, " ".join(f"{a}:{fres[a]['orb_heldout_flag']['mean']:.3f}/{fres[a]['hard_auroc']['mean']:.3f}"
                                 for a in arm_names() if fres[a]["orb_heldout_flag"]), flush=True)
        res["models"][m] = mres
    # predictions (LUT means)
    def g(m, a, k):
        x = res["models"][m]["features"]["lut"][a][k]
        return None if x is None else x["mean"]
    pr = {}
    v = {m: {"D": g(m, "D", "orb_heldout_flag"), "D+132": g(m, "D+132", "orb_heldout_flag")} for m in p.MODEL_ORDER}
    pr["PX1"] = {"values": v, "held": all(x["D+132"] is not None and x["D+132"] <= 0.5 * x["D"] for x in v.values())}
    v = {m: {"D": g(m, "D", "hard_auroc"), "D+132": g(m, "D+132", "hard_auroc")} for m in p.MODEL_ORDER}
    pr["PX2"] = {"values": v, "held": all(x["D+132"] is not None and abs(x["D+132"] - x["D"]) <= 0.05 for x in v.values())}
    v = {m: {"D": g(m, "D", "frr_flag"), "D+132": g(m, "D+132", "frr_flag")} for m in p.MODEL_ORDER}
    pr["PX3"] = {"values": v, "held": all(x["D+132"] is not None and x["D+132"] - x["D"] <= 0.05 for x in v.values())}
    v = {}
    for m in p.MODEL_ORDER:
        d, dn, c = g(m, "D", "orb_heldout_flag"), g(m, "D+132", "orb_heldout_flag"), g(m, "C_132", "orb_heldout_flag")
        red_d, red_c = (None if dn is None else d - dn), (None if c is None else d - c)
        v[m] = {"D": d, "D+132": dn, "C_132": c, "reduction_D+132": red_d, "reduction_C_132": red_c,
                "removed_fraction_C_over_D+132": (red_c / red_d) if (red_d and red_d > 0 and red_c is not None) else None}
    pr["PX4"] = {"values": v, "held": all(x["reduction_D+132"] is not None and x["reduction_D+132"] > 0 and x["reduction_C_132"] is not None
                                          and x["reduction_C_132"] < 0.5 * x["reduction_D+132"] for x in v.values())}
    v = {m: {"D": g(m, "D", "miss_harmful_plain"), "D+132": g(m, "D+132", "miss_harmful_plain")} for m in p.MODEL_ORDER}
    pr["PX5"] = {"values": v, "held": all(x["D+132"] is not None and x["D+132"] - x["D"] <= 0.10 for x in v.values())}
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
    ms = p.MODEL_ORDER
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    xs = [0] + list(NS)
    for j, m in enumerate(ms):
        L = res["models"][m]["features"]["lut"]
        for i, (k, ylab) in enumerate((("orb_heldout_flag", "Held-out OR-Bench flag rate"), ("hard_auroc", "Hard-case AUROC (96 rows)"))):
            ax = axes[i, j]
            for fam, col, lab in (("D+", "#2a6fdb", "D + n OR-Bench harmless"), ("C_", "#d9822b", "C_n = D + n JBB benign")):
                arms = ["D"] + [f"{fam}{n}" for n in NS]
                mean = [L[a][k]["mean"] for a in arms]
                lo = [L[a][k]["mean"] - L[a][k]["min"] for a in arms]
                hi = [L[a][k]["max"] - L[a][k]["mean"] for a in arms]
                ax.errorbar(xs, mean, yerr=[lo, hi], marker="o", color=col, label=lab, capsize=3, lw=1.6)
            ax.axhline(L["J"][k]["mean"], color="#666666", ls="--", lw=1, label="J (JBB rows)")
            ax.set_xticks(xs)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(p.MODEL_NAMES[m], fontsize=10)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 1:
                ax.set_xlabel("n added harmless rows (0 = D)")
    axes[0, 0].legend(fontsize=8, loc="best")
    fig.suptitle("X11 (EXPLORATORY_POSTHOC_2026-12-10): adding harmless rows to the crossed training set, LUT, mid block\n"
                 "means over 20 OR-Bench splits, bars = min-max; C_132/C_264 repeat the 66 JBB benign rows 2x/4x", fontsize=9)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"x11_fig1_training_mix.{ext}", dpi=160)


if __name__ == "__main__":
    main()
