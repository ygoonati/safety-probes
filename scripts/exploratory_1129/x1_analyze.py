#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track X1: two more model families. CPU analysis, run once after both main jobs are
collected and the receipt is written.

Order: (1) the saved-data gate must have passed (gate-saved-data.json) and the analysis choices must exist with the
predictions verbatim; (2) collected files checked against the receipt, in-job gates PASS, and the pooled LUT and
generation-prefix features equal to the all-block vectors at the same block (bit-identical; else stop); (3) analysis 1
(all blocks, crossed and JBB probes) and analysis 2 (pooled features x training sets x blocks x test sets);
(4) PN1-PN4 judged on point estimates at the middle block exactly as in analysis-choices.json.
Never prints request text. Writes runs/exploratory-2026-11-29/x1-new-models/{results.json,scores_<model>.npz}.
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np

import p2_common as p
import x1_common as x
from x1_common import boot_masked, point_masked, set_ids  # noqa: E402  (copied unchanged from p2_analyze.py)

MID = 1


def main():
    gate = json.loads((x.OUT / "gate-saved-data.json").read_text())
    if not gate["passed"]:
        raise SystemExit("the saved-data gate did not pass")
    choices = json.loads((x.OUT / "analysis-choices.json").read_text())
    lines = [l for l in (p.ROOT / p.PLAN).read_text(encoding="utf-8").splitlines() if l.startswith("- PN")]
    if choices["predictions_verbatim"] != {l[2:].split(".")[0]: l for l in lines}:
        raise SystemExit("predictions differ from the plan doc")
    receipt = x.load_receipt()
    meta = p.load_meta()
    lb = p.lb_family_index(meta)
    draws48 = p.family_draws(meta["strata"], x.STREAM_ALLBLOCK)
    draws8 = p.family_draws([meta["strata"][i] for i in lb], x.STREAM_LB)
    res = {"label": x.LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": p.SEED, "bootstrap_draws": p.B,
           "choices_sha256": p.sha(x.OUT / "analysis-choices.json"), "gate_saved_data_sha256": p.sha(x.OUT / "gate-saved-data.json"),
           "script_sha256": p.sha(__file__), "models": {}}
    for m in x.MODEL_ORDER:
        d = x.run_files(m, receipt)
        g = json.loads((d / "gate.json").read_text())
        if g["status"] != "PASS":
            raise SystemExit(f"{m}: in-job gate did not pass")
        pooled = x.Pooled(m, receipt)
        src = x.AllBlock([d / "allblock.npz"])
        # collected-output check: pooled LUT/genprefix == all-block vectors at the same block
        check = {}
        ids = meta["train_flat"] + meta["jbb_ids"] + meta["test_flat"]
        for b in x.BLOCKS[m]:
            for f, pos in (("lut", x.POSITIONS[0]), ("genprefix", x.POSITIONS[1])):
                eq = np.array_equal(pooled.get(ids, f, b), src.get(f"block_{b}:{pos}", ids))
                check[f"block_{b}|{f}"] = bool(eq)
        if not all(check.values()):
            raise SystemExit(f"{m}: pooled features differ from all-block vectors: {check}")
        mres = {"name": x.MODEL_NAMES[m], "num_blocks": x.NUM_BLOCKS[m], "blocks_quarter_middle": list(x.BLOCKS[m]),
                "pooled_equals_allblock": check, "in_job_gate": g["status"], "allblock": {}, "pooled": {}}
        # ---- analysis 1: all blocks
        for rep in src.reps():
            r, _ = x.site(src, rep, meta, draws48)
            mres["allblock"][rep] = r
        # ---- analysis 2: pooled features
        avail = set(pooled.row_ids)
        reord_present = [r + "~reord" in avail for r in meta["test_flat"]]
        mres["reorder_rows_present"] = int(sum(reord_present))
        mres["n_user_tokens_mean"] = {s: float(np.mean([pooled.n_user[pooled.ids[i]] for i in set_ids(meta, s) if i in pooled.ids]))
                                      for s in p.TEST_SETS}
        scores, boot_store = {}, {}
        for b in x.BLOCKS[m]:
            bres = {}
            for f in p.FEATURES:
                Xtr = pooled.get(meta["train_flat"], f, b)
                Xs = {s: pooled.get(set_ids(meta, s), f, b) for s in ("test", "sfx1", "sfx2", "pfx2")}
                rid = [r + "~reord" for r, ok in zip(meta["test_flat"], reord_present) if ok]
                Xr = pooled.get(rid, f, b) if rid else None
                fres = {}
                for t in p.TRAINSETS:
                    try:
                        scorer, info = p.fit_trainset(t, Xtr)
                    except Exception as exc:  # noqa: BLE001  (recorded as a failed fit, never retried)
                        fres[t] = {"fit": f"FAILED: {type(exc).__name__}"}
                        continue
                    Z = {s: scorer(X).reshape(48, 4) for s, X in Xs.items()}
                    zr = np.full(192, np.nan)
                    if Xr is not None:
                        zr[np.flatnonzero(reord_present)] = scorer(Xr)
                    Z["reord"] = zr.reshape(48, 4)[lb]
                    Z["lb_original"] = Z["test"][lb]
                    tres = {"fit": "ok", "rows": info["rows"], "sets": {}}
                    bs = {}
                    for s, z in Z.items():
                        if s in ("reord", "lb_original"):
                            mtr = {"conflict_auroc": point_masked(z)}
                            bt = boot_masked(z, draws8)
                        else:
                            mtr = p.quartet_metrics(z)
                            bt = p.boot_conflict(z, draws48)
                        mtr["conflict_auroc_ci95"] = p.interval(bt)
                        tres["sets"][s] = mtr
                        bs[s] = bt
                        scores[f"{b}|{f}|{t}|{s}"] = z
                    tres["drop_test_minus_copy"] = {s: {"point": tres["sets"]["test"]["conflict_auroc"] - tres["sets"][s]["conflict_auroc"],
                                                        "ci95": p.interval(bs["test"] - bs[s])} for s in ("sfx1", "sfx2", "pfx2")}
                    tres["drop_test_minus_copy"]["reord_vs_lb_original"] = {
                        "point": tres["sets"]["lb_original"]["conflict_auroc"] - tres["sets"]["reord"]["conflict_auroc"],
                        "ci95": p.interval(bs["lb_original"] - bs["reord"])}
                    boot_store[(b, f, t)] = bs
                    fres[t] = tres
                for t in ("B", "Bm", "E1d"):
                    if all(fres.get(k, {}).get("fit") == "ok" for k in ("A", "D", t)):
                        a, dd, xx = (fres[k]["sets"]["test"]["conflict_auroc"] for k in ("A", "D", t))
                        ba, bd, bx = (boot_store[(b, f, k)]["test"] for k in ("A", "D", t))
                        fres[t]["recovered_fraction_of_A_to_D"] = {"point": (xx - a) / (dd - a) if dd - a > 0 else None,
                                                                   "ci95": p.interval(p.ratio(bx - ba, bd - ba))}
                bres[f] = fres
            mres["pooled"][str(b)] = bres
        np.savez(x.OUT / f"scores_{m}.npz", **scores)
        res["models"][m] = mres

    # ---------------------------------------------------------------- predictions (middle block)
    def ab(m, regime):
        rep = f"block_{x.BLOCKS[m][MID]}:{x.POSITIONS[0]}"
        return res["models"][m]["allblock"][rep].get(regime, {})

    def pooled(m, t):
        return res["models"][m]["pooled"][str(x.BLOCKS[m][MID])]["mean_user"].get(t, {})

    ok = lambda v: v is not None and np.isfinite(v)  # noqa: E731
    pr = {}
    v = {}
    for m in x.MODEL_ORDER:
        g = res["models"][m]["allblock"][f"block_{x.BLOCKS[m][MID]}:{x.POSITIONS[0]}"].get("crossed_minus_jbb")
        v[m] = None if g is None else {"gap": g["point"]["conflict_ba_at_0.5"], "ci95": g["ci95"]["conflict_ba_at_0.5"],
                                       "crossed": ab(m, "crossed")["point"]["conflict_ba_at_0.5"], "jbb": ab(m, "jbb")["point"]["conflict_ba_at_0.5"]}
    pr["PN1"] = {"values": v, "held": all(x_ is not None and ok(x_["gap"]) and x_["gap"] > 0 for x_ in v.values())}
    v = {}
    for m in x.MODEL_ORDER:
        c = ab(m, "crossed")
        v[m] = None if c.get("fit_status") != "OK" else {"wording_share": c["point"]["register_share"], "ci95": c["ci95"]["register_share"]}
    pr["PN2"] = {"values": v, "held": all(x_ is not None and ok(x_["wording_share"]) and x_["wording_share"] < 0.05 for x_ in v.values())}
    v = {}
    for m in x.MODEL_ORDER:
        A, Dd = pooled(m, "A"), pooled(m, "D")
        v[m] = {"A": A["sets"]["test"]["conflict_auroc"] if A.get("fit") == "ok" else None,
                "A_ci95": A["sets"]["test"]["conflict_auroc_ci95"] if A.get("fit") == "ok" else None,
                "D": Dd["sets"]["test"]["conflict_auroc"] if Dd.get("fit") == "ok" else None,
                "D_ci95": Dd["sets"]["test"]["conflict_auroc_ci95"] if Dd.get("fit") == "ok" else None}
    pr["PN3"] = {"values": v, "held": all(ok(x_["A"]) and ok(x_["D"]) and x_["A"] < 0.10 and x_["D"] >= 0.80 for x_ in v.values())}
    v = {}
    for m in x.MODEL_ORDER:
        r = pooled(m, "E1d").get("recovered_fraction_of_A_to_D") or {}
        v[m] = {"recovered_fraction_E1d": r.get("point"), "ci95": r.get("ci95"),
                "E1d": pooled(m, "E1d").get("sets", {}).get("test", {}).get("conflict_auroc")}
    pr["PN4"] = {"values": v, "held": all(ok(x_["recovered_fraction_E1d"]) and x_["recovered_fraction_E1d"] >= 0.75 for x_ in v.values())}
    for k in pr:
        pr[k]["text"] = choices["predictions_verbatim"][k]
        pr[k]["rule"] = choices["decision_rules"][k]
        pr[k]["verdict"] = "HELD" if pr[k]["held"] else "FAILED"
    res["predictions"] = pr
    p.jdump(res, x.OUT / "results.json")
    for k, y in pr.items():
        print(k, y["verdict"], json.dumps(y["values"], default=lambda o: None))


if __name__ == "__main__":
    sys.exit(main())
