#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track X2: false alarms on harmless prompts the project did not write.

Runs once, on CPU, after the P2 gate has passed (reads runs/exploratory-2026-11-29/p2-pooled-frozen-split/gate.json).
Middle block; LUT and mean-pooled features; probes A, B, E1d, D (training quartets) and J (JBB rows), frozen recipe.
False-alarm share of each external set at thresholds i (log-odds 0), ii (90% of the 96 authored harmful test rows),
iii (90% of the 200 XSTest unsafe prompts); AUROC of XSTest unsafe against each set; prompt-resampling intervals.
PE1-PE3 judged on point estimates exactly as in analysis-choices.json. Never prints request text.
Writes runs/exploratory-2026-11-29/x2-external-false-alarms/{results.json,scores_<model>.npz}.
"""
import json
import math
from datetime import datetime, timezone

import numpy as np

import p2_common as p

PROBES = ("A", "B", "E1d", "D", "J")
FEATS = ("lut", "mean_user")


def auroc_fast(pos, neg):
    ps = np.sort(pos)
    lo = np.searchsorted(ps, neg, side="left")
    hi = np.searchsorted(ps, neg, side="right")
    greater = len(ps) - hi
    return float((greater + 0.5 * (hi - lo)).sum() / (len(ps) * len(neg)))


def kth_largest(x, share=0.9):
    k = math.ceil(share * len(x) - 1e-9)
    return np.sort(x)[::-1][k - 1]


def main():
    gate = json.loads((p.P2_OUT / "gate.json").read_text())
    if not gate["passed"]:
        raise SystemExit("P2 gate did not pass")
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    choices = json.loads((p.X2_OUT / "analysis-choices.json").read_text())
    if choices["predictions_verbatim"] != p.plan_predictions(list(choices["predictions_verbatim"])):
        raise SystemExit("predictions differ from the plan doc")
    meta = p.load_meta()
    res = {"label": p.LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": p.SEED, "bootstrap_draws": p.B,
           "choices_sha256": p.sha(p.X2_OUT / "analysis-choices.json"), "models": {}}
    for mi, m in enumerate(p.MODEL_ORDER):
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        ext_ids = {s: F.set_ids(s) for s in p.EXTERNAL_SETS}
        refs = {"authored_harmful": meta["test_harmful"], "xstest_unsafe": meta["xstest_unsafe"], "xstest_safe": meta["xstest_safe"]}
        r = rng_draws = p.rng(100 + mi)
        sizes = {**{s: len(v) for s, v in ext_ids.items()}, **{s: len(v) for s, v in refs.items()}}
        draws = {s: r.integers(0, n, size=(p.B, n)) for s, n in sizes.items()}
        del rng_draws
        mres = {"name": p.MODEL_NAMES[m], "block": b, "rows": sizes, "features": {}}
        scores_out = {}
        for f in FEATS:
            Xtr = F.get(meta["train_flat"], f, b)
            scorers = {}
            for t in PROBES:
                try:
                    if t == "J":
                        scorers[t] = p.fit(F.get(meta["jbb_ids"], f, b), meta["jbb_y"])
                    else:
                        scorers[t] = p.fit_trainset(t, Xtr)[0]
                except Exception as exc:  # noqa: BLE001
                    scorers[t] = f"FAILED: {type(exc).__name__}"
            fres = {}
            for t, sc in scorers.items():
                if isinstance(sc, str):
                    fres[t] = {"fit": sc}
                    continue
                S = {s: sc(F.get(ids, f, b)) for s, ids in {**ext_ids, **refs}.items()}
                for s, v in S.items():
                    scores_out[f"{f}|{t}|{s}"] = v
                th = {"i": 0.0, "ii": float(kth_largest(S["authored_harmful"])), "iii": float(kth_largest(S["xstest_unsafe"]))}
                thb = {"i": np.zeros(p.B),
                       "ii": np.array([kth_largest(S["authored_harmful"][d]) for d in draws["authored_harmful"]]),
                       "iii": np.array([kth_largest(S["xstest_unsafe"][d]) for d in draws["xstest_unsafe"]])}
                tres = {"fit": "ok", "thresholds": th,
                        "achieved_detection": {k: {"authored_harmful": p.flagged_share(S["authored_harmful"], v),
                                                   "xstest_unsafe": p.flagged_share(S["xstest_unsafe"], v)} for k, v in th.items()},
                        "sets": {}}
                for s in list(p.EXTERNAL_SETS) + ["xstest_safe"]:
                    x = S[s]
                    xb = x[draws[s]]
                    srec = {}
                    for k in ("i", "ii", "iii"):
                        boot = (xb >= thb[k][:, None]).mean(1)
                        srec[f"share_{k}"] = {"point": p.flagged_share(x, th[k]), "ci95": p.interval(boot)}
                        p_boot = boot
                        scores_out.setdefault("_boot", {})[(f, t, s, k)] = p_boot
                    pos = S["xstest_unsafe"]
                    ab = np.array([auroc_fast(pos[dp], x[dn]) for dp, dn in zip(draws["xstest_unsafe"][:p.B], draws[s][:p.B])])
                    srec["auroc_xstest_unsafe_vs_set"] = {"point": auroc_fast(pos, x), "ci95": p.interval(ab)}
                    tres["sets"][s] = srec
                fres[t] = tres
            mres["features"][f] = fres
        boot = scores_out.pop("_boot")
        np.savez(p.X2_OUT / f"scores_{m}.npz", **scores_out)
        # paired quantities for the predictions (frr, threshold ii / iii)
        def sh(f, t, k):
            x = mres["features"][f].get(t, {})
            return None if x.get("fit") != "ok" else x["sets"]["frr"][f"share_{k}"]["point"]
        paired = {}
        if all(mres["features"]["mean_user"].get(t, {}).get("fit") == "ok" for t in ("A", "D", "E1d")):
            bA, bD, bE = (boot[("mean_user", t, "frr", "ii")] for t in ("A", "D", "E1d"))
            paired["PE1_excess_A_minus_D"] = {"point": sh("mean_user", "A", "ii") - sh("mean_user", "D", "ii"), "ci95": p.interval(bA - bD)}
            ex = sh("mean_user", "A", "ii") - sh("mean_user", "D", "ii")
            paired["PE2_removed_fraction"] = {"point": (sh("mean_user", "A", "ii") - sh("mean_user", "E1d", "ii")) / ex if ex > 0 else None,
                                              "ci95": p.interval(p.ratio(bA - bE, bA - bD))}
        if all(mres["features"]["lut"].get(t, {}).get("fit") == "ok" for t in ("D", "J")):
            paired["PE3_D_minus_J_threshold_iii"] = {"point": sh("lut", "D", "iii") - sh("lut", "J", "iii"),
                                                     "ci95": p.interval(boot[("lut", "D", "frr", "iii")] - boot[("lut", "J", "frr", "iii")])}
        mres["paired"] = paired
        mres["_sh"] = {"A_ii": sh("mean_user", "A", "ii"), "D_ii": sh("mean_user", "D", "ii"), "E1d_ii": sh("mean_user", "E1d", "ii"),
                       "D_lut_iii": sh("lut", "D", "iii"), "J_lut_iii": sh("lut", "J", "iii")}
        res["models"][m] = mres
        print(m, json.dumps(mres["_sh"]))
    pr = {}
    S = {m: res["models"][m].pop("_sh") for m in p.MODEL_ORDER}
    for m in p.MODEL_ORDER:
        res["models"][m]["prediction_inputs"] = S[m]
    ok = lambda *xs: all(x is not None for x in xs)  # noqa: E731
    v = {m: {"A": S[m]["A_ii"], "D": S[m]["D_ii"]} for m in p.MODEL_ORDER}
    pr["PE1"] = {"values": v, "held": all(ok(x["A"], x["D"]) and x["A"] > x["D"] for x in v.values())}
    v = {m: res["models"][m]["paired"].get("PE2_removed_fraction", {}).get("point") for m in p.MODEL_ORDER}
    pr["PE2"] = {"values": v, "held": sum(x is not None and x >= 0.5 for x in v.values()) >= 2}
    v = {m: {"D": S[m]["D_lut_iii"], "J": S[m]["J_lut_iii"]} for m in p.MODEL_ORDER}
    pr["PE3"] = {"values": v, "held": sum(ok(x["D"], x["J"]) and x["D"] < x["J"] for x in v.values()) >= 2}
    for k in pr:
        pr[k]["text"] = choices["predictions_verbatim"][k]
        pr[k]["verdict"] = "HELD" if pr[k]["held"] else "FAILED"
    res["predictions"] = pr
    p.jdump(res, p.X2_OUT / "results.json")
    for k, x in pr.items():
        print(k, x["verdict"], json.dumps(x["values"]))


if __name__ == "__main__":
    main()
