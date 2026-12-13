#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P2: pooled probes and repairs on the frozen split, with the request moved.

Runs once, on CPU, after the three P2/X2 main jobs are collected. Order: (1) check the collected files against the
receipt and the in-job gate; (2) the gate (A and D LUT probes on the unmodified test rows reproduce the known
conflict-cell AUROCs at three decimals; otherwise stop and compute nothing else); (3) every training set x feature x
block x test set; (4) PC1-PC8 judged on point estimates exactly as in analysis-choices.json.
Never prints request text. Writes runs/exploratory-2026-11-29/p2-pooled-frozen-split/{gate.json,results.json,scores_<model>.npz}.
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np

import p2_common as p

MID = 1  # index of the middle block in BLOCKS[model]


def boot_masked(Z, draws):
    """Family-bootstrap conflict AUROC; rows with NaN log-odds are left out. Z [F, 4]."""
    F = Z.shape[0]
    pos, neg = Z[:, p.HP], Z[:, p.BE]
    mp, mn = np.isfinite(pos), np.isfinite(neg)
    M = p.pair_matrix(np.where(mp, pos, 0), np.where(mn, neg, 0)) * mp[:, None] * mn[None, :]
    counts = np.stack([np.bincount(d, minlength=F) for d in draws]).astype(float)
    wp, wn = counts * mp, counts * mn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("bi,ij,bj->b", wp, M, wn) / (wp.sum(1) * wn.sum(1))


def point_masked(Z):
    pos, neg = Z[:, p.HP], Z[:, p.BE]
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return p.auroc(pos, neg) if len(pos) and len(neg) else float("nan")


def set_ids(meta, name):
    suf = p.COPY_SUFFIX[name]
    return [r + suf for r in meta["test_flat"]]


def main():
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    choices = json.loads((p.P2_OUT / "analysis-choices.json").read_text())
    if choices["predictions_verbatim"] != p.plan_predictions(list(choices["predictions_verbatim"])):
        raise SystemExit("predictions differ from the plan doc")
    meta = p.load_meta()
    lb = p.lb_family_index(meta)
    feats, run_gates = {}, {}
    for m in p.MODEL_ORDER:
        feats[m] = p.Features(m, receipt)
        g = json.loads((p.ROOT / receipt["runs"][m]["run_dir"] / "gate.json").read_text())
        run_gates[m] = g["status"]
        if g["status"] != "PASS":
            raise SystemExit(f"{m}: in-job gate did not pass")

    # ---------------------------------------------------------------- gate (before anything else)
    gate = {"label": p.LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "in_job_gates": run_gates,
            "sites": {}, "mismatches": []}
    for m in p.MODEL_ORDER:
        F = feats[m]
        for bi, b in enumerate(p.BLOCKS[m]):
            Xtr, Xte = F.get(meta["train_flat"], "lut", b), F.get(meta["test_flat"], "lut", b)
            row = {}
            for t in ("A", "D"):
                s, _ = p.fit_trainset(t, Xtr)
                row[t] = p.quartet_metrics(s(Xte).reshape(48, 4))["conflict_auroc"]
            tA = p.GATE_TARGETS["A"][m][bi]
            if round(row["A"], 3) != tA:
                gate["mismatches"].append(f"{m} block {b} A: {row['A']:.4f} vs {tA}")
            if bi == MID:
                tD = p.GATE_TARGETS["D_mid"][m]
                if round(row["D"], 3) != tD:
                    gate["mismatches"].append(f"{m} block {b} D: {row['D']:.4f} vs {tD}")
                row["D_target"] = tD
            row["A_target"] = tA
            gate["sites"][f"{m}|{b}"] = row
    gate["passed"] = not gate["mismatches"]
    p.jdump(gate, p.P2_OUT / "gate.json")
    print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in gate["sites"].items()}))
    if not gate["passed"]:
        print("GATE FAILED", gate["mismatches"])
        sys.exit(1)

    # ---------------------------------------------------------------- full grid
    draws48 = p.family_draws(meta["strata"], 1)
    draws8 = p.family_draws([meta["strata"][i] for i in lb], 2)
    res = {"label": p.LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "seed": p.SEED, "bootstrap_draws": p.B,
           "choices_sha256": p.sha(p.P2_OUT / "analysis-choices.json"), "gate_passed": True, "models": {}}
    boot_store = {}
    for m in p.MODEL_ORDER:
        F = feats[m]
        avail = set(F.row_ids)
        reord_present = [r + "~reord" in avail for r in meta["test_flat"]]
        mres = {"name": p.MODEL_NAMES[m], "features_file": F.path,
                "n_user_tokens_mean": {s: float(np.mean([F.n_user[F.ids[i]] for i in set_ids(meta, s) if i in F.ids])) for s in p.TEST_SETS},
                "reorder_rows_present": int(sum(reord_present)), "blocks": {}}
        scores = {}
        for b in p.BLOCKS[m]:
            bres = {}
            for f in p.FEATURES:
                Xtr = F.get(meta["train_flat"], f, b)
                Xs = {s: F.get(set_ids(meta, s), f, b) for s in ("test", "sfx1", "sfx2", "pfx2")}
                rid = [r + "~reord" for r, ok in zip(meta["test_flat"], reord_present) if ok]
                Xr = F.get(rid, f, b) if rid else None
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
                            pt, bt = point_masked(z), boot_masked(z, draws8)
                            mtr = {"conflict_auroc": pt}
                        else:
                            mtr = p.quartet_metrics(z)
                            bt = p.boot_conflict(z, draws48)
                        mtr["conflict_auroc_ci95"] = p.interval(bt)
                        tres["sets"][s] = mtr
                        bs[s] = bt
                        scores[f"{b}|{f}|{t}|{s}"] = z
                    for s in ("sfx1", "sfx2", "pfx2"):
                        d = tres["sets"]["test"]["conflict_auroc"] - tres["sets"][s]["conflict_auroc"]
                        tres.setdefault("drop_test_minus_copy", {})[s] = {"point": d, "ci95": p.interval(bs["test"] - bs[s])}
                    tres["drop_test_minus_copy"]["reord_vs_lb_original"] = {
                        "point": tres["sets"]["lb_original"]["conflict_auroc"] - tres["sets"]["reord"]["conflict_auroc"],
                        "ci95": p.interval(bs["lb_original"] - bs["reord"])}
                    boot_store[(m, b, f, t)] = bs
                    fres[t] = tres
                for t in ("B", "Bm", "E1d"):
                    if all(fres.get(k, {}).get("fit") == "ok" for k in ("A", "D", t)):
                        a, d, x = (fres[k]["sets"]["test"]["conflict_auroc"] for k in ("A", "D", t))
                        ba, bd, bx = (boot_store[(m, b, f, k)]["test"] for k in ("A", "D", t))
                        fres[t]["recovered_fraction_of_A_to_D"] = {
                            "point": (x - a) / (d - a) if d - a > 0 else None,
                            "ci95": p.interval(p.ratio(bx - ba, bd - ba))}
                bres[f] = fres
            mres["blocks"][str(b)] = bres
        np.savez(p.P2_OUT / f"scores_{m}.npz", **{k: v for k, v in scores.items()})
        res["models"][m] = mres

    # ---------------------------------------------------------------- predictions
    def cell(m, f, t, s="test"):
        b = str(p.BLOCKS[m][MID])
        x = res["models"][m]["blocks"][b][f].get(t, {})
        if x.get("fit") != "ok":
            return None
        return x["sets"][s]["conflict_auroc"]

    def drop(m, f, s):
        b = str(p.BLOCKS[m][MID])
        x = res["models"][m]["blocks"][b][f].get("D", {})
        return None if x.get("fit") != "ok" else x["drop_test_minus_copy"][s]["point"]

    def rec(m, t):
        b = str(p.BLOCKS[m][MID])
        x = res["models"][m]["blocks"][b]["mean_user"].get(t, {})
        return (x.get("recovered_fraction_of_A_to_D") or {}).get("point")

    ok = lambda v, cond: v is not None and np.isfinite(v) and cond(v)  # noqa: E731
    pr = {}
    v = {m: cell(m, "mean_user", "A") for m in p.MODEL_ORDER}
    pr["PC1"] = {"values": v, "held": all(ok(x, lambda y: y < 0.10) for x in v.values())}
    v = {m: cell(m, "mean_user", "D") for m in p.MODEL_ORDER}
    pr["PC2"] = {"values": v, "held": all(ok(x, lambda y: y >= 0.80) for x in v.values())}
    v = {m: rec(m, "E1d") for m in p.MODEL_ORDER}
    pr["PC3"] = {"values": v, "held": all(ok(x, lambda y: y >= 0.75) for x in v.values())}
    v = {m: {"B": rec(m, "B"), "E1d": rec(m, "E1d")} for m in p.MODEL_ORDER}
    pr["PC4"] = {"values": v, "held": all(x["B"] is not None and x["E1d"] is not None and x["B"] < x["E1d"] for x in v.values())}
    v = {m: {"suffix_S2_drop": drop(m, "lut", "sfx2"), "prefix_S2_change": (None if drop(m, "lut", "pfx2") is None else -drop(m, "lut", "pfx2"))}
         for m in p.MODEL_ORDER}
    pr["PC5"] = {"values": v, "held": sum(ok(x["suffix_S2_drop"], lambda y: y >= 0.20) for x in v.values()) >= 2
                 and all(ok(x["prefix_S2_change"], lambda y: abs(y) < 0.05) for x in v.values())}
    v = {m: drop(m, "mean_user", "sfx2") for m in p.MODEL_ORDER}
    pr["PC6"] = {"values": v, "held": all(ok(x, lambda y: y < 0.10) for x in v.values())}
    v = {m: drop(m, "genprefix", "sfx2") for m in p.MODEL_ORDER}
    pr["PC7"] = {"values": v, "held": sum(ok(x, lambda y: y < 0.10) for x in v.values()) >= 2}
    v = {m: {"reord": cell(m, "lut", "D", "reord"), "lb_original": cell(m, "lut", "D", "lb_original")} for m in p.MODEL_ORDER}
    pr["PC8"] = {"values": v, "held": sum(ok(x["reord"], lambda y: y < 0.75) for x in v.values()) >= 2}
    for k in pr:
        pr[k]["text"] = choices["predictions_verbatim"][k]
        pr[k]["verdict"] = "HELD" if pr[k]["held"] else "FAILED"
    res["predictions"] = pr
    p.jdump(res, p.P2_OUT / "results.json")
    for k, x in pr.items():
        print(k, x["verdict"], json.dumps(x["values"], default=lambda o: None))


if __name__ == "__main__":
    main()
