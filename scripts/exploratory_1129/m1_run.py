#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1 main run (all training sets, six sites, metrics, bootstrap,
wording left after erasure, per-row scores, prediction judgements).

Definitions: runs/exploratory-2026-11-29/m1-repairs/analysis-choices.json (written before any fit).
Requires gate.json with passed = true. Never prints request text.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from m1_common import (LABEL, OUT, SEED, B_TEST, N_DRAWS, NS, QS, MODELS, SITES, A_ROWS, A_Y, BE, BP, e1,
                       family_draws, build_designs, mean_diff_projection, pca_projection, Leace, full_metrics,
                       boot_metrics, conflict_M, wording_auroc, interval, sha, jdump, KEYS)

DRAW_CONDS = ["D66", "B66", "Bm66"] + [f"A+{n}" for n in NS] + [f"J+{q}" for q in QS]
ERASURES = ["E1d", "E_k1", "E_k3", "E_k8", "EL", "Eall", "Ek_uncentered_k1", "Ek_uncentered_k3", "Ek_uncentered_k8"]


def fit_P(X, y, Xte):
    return e1.fit_score(X, y, Xte)[1]


def summarize(P, idx):
    m = full_metrics(P)
    b = boot_metrics(P, idx)
    m["test_bootstrap_ci95"] = {k: interval(b[k]) for k in KEYS}
    return m, b["conflict_auroc"]


def single_job(task):
    mk, rep, Xq, Xcr, ycr, Xjb, yjb, Xte, idx = task
    t0 = time.time()
    res, fails, scores, boots, erase_info = {}, {}, {}, {}, {}
    wording_left = {}

    def run(name, X, y, Xt):
        try:
            P = fit_P(X, y, Xt)
        except Exception as exc:  # recorded, never retried
            fails[name] = f"{type(exc).__name__}: {exc}"
            return None
        res[name], boots[name] = summarize(P, idx)
        scores[name] = P.ravel()
        return P

    XA = Xq[A_ROWS]
    PA = run("A", XA, A_Y, Xte)
    run("B", Xq[np.r_[A_ROWS, np.arange(33) * 4 + BE]], np.r_[A_Y, np.zeros(33, int)], Xte)
    run("Bm", Xq[np.r_[A_ROWS, np.arange(33) * 4 + 2]], np.r_[A_Y, np.ones(33, int)], Xte)
    run("D", Xcr, ycr, Xte)
    PJ = run("J", Xjb, yjb, Xte)
    hrows = np.array([4 * f + c for f in range(33) for c in (BP, BE)])
    run("J+h", np.vstack([Xjb, Xq[hrows]]), np.r_[yjb, np.zeros(66, int)], Xte)
    allrows = np.arange(132)
    run("J+33", np.vstack([Xjb, Xq]), np.r_[yjb, (allrows % 4 >= 2).astype(int)], Xte)

    # erasers fitted on training rows only
    zq = (np.arange(132) % 2).astype(int)  # wording: explicit = 1
    harmless = np.array([4 * f + c for f in range(33) for c in (BP, BE)])
    er = {"E1d": mean_diff_projection(Xq)}
    for k in (1, 3, 8):
        er[f"E_k{k}"] = pca_projection(Xq, k, centered=True)
        er[f"Ek_uncentered_k{k}"] = pca_projection(Xq, k, centered=False)
    er["EL"] = Leace(Xq[harmless], zq[harmless])
    er["Eall"] = Leace(Xq, zq)
    for nm in ("EL", "Eall"):
        erase_info[nm] = er[nm].check
    u_md = er["E1d"].U[0]
    erase_info["E_k1_abs_cos_with_mean_diff"] = float(abs(er["E_k1"].U[0] @ u_md))
    erase_info["Ek_uncentered_k1_abs_cos_with_mean_diff"] = float(abs(er["Ek_uncentered_k1"].U[0] @ u_md))

    # wording probe on all 132 unerased custom rows (secondary reference)
    try:
        Pw_ref = fit_P(Xq, zq, Xte)
        wording_left["no_erasure_secondary_132rows"] = wording_auroc(Pw_ref)
        scores["wordingprobe132_none"] = Pw_ref.ravel()
    except Exception as exc:
        fails["wordingprobe132_none"] = f"{type(exc).__name__}: {exc}"
    if PA is not None:  # primary reference: wording probe on A's rows (labels identical to A's harm labels)
        wording_left["no_erasure_primary_Arows"] = wording_auroc(PA)

    for nm in ERASURES:
        f = er[nm]
        Xte_e = f(Xte)
        P = run(nm, f(XA), A_Y, Xte_e)
        wl = {}
        if P is not None:
            wl["primary_Arows_wording_probe_auroc"] = wording_auroc(P)  # same fit as the harm probe (same labels)
        try:
            Pw = fit_P(f(Xq), zq, Xte_e)
            wl["secondary_132rows_wording_probe_auroc"] = wording_auroc(Pw)
            scores[f"wordingprobe132_{nm}"] = Pw.ravel()
        except Exception as exc:
            fails[f"wordingprobe132_{nm}"] = f"{type(exc).__name__}: {exc}"
        wording_left[nm] = wl
    # JE: J after the E1d projection
    f = er["E1d"]
    Xte_e = f(Xte)
    run("JE", f(Xjb), yjb, Xte_e)
    wording_left["JE"] = {"primary": "not computable (JBB rows carry no wording label)",
                          "secondary_132rows_wording_probe_auroc": wording_left["E1d"].get("secondary_132rows_wording_probe_auroc")}
    return {"kind": "single", "mk": mk, "rep": rep, "metrics": res, "failures": fails, "scores": scores,
            "boot_conflict": boots, "erasers": erase_info, "wording_left": wording_left,
            "seconds": round(time.time() - t0, 1)}


def draw_job(task):
    mk, rep, name, draws, Xq, Xjb, yjb, Xte, idx = task
    t0 = time.time()
    ms, Ms, Ps, fails = [], [], [], 0
    for rows, y in draws:
        if name.startswith("J+"):
            X, yy = np.vstack([Xjb, Xq[rows]]), np.r_[yjb, y]
        else:
            X, yy = Xq[rows], y
        try:
            P = fit_P(X, yy, Xte)
        except Exception:
            fails += 1
            Ps.append(np.full(192, np.nan)); continue
        ms.append(full_metrics(P)); Ms.append(conflict_M(P)); Ps.append(P.ravel())
    out = {}
    for k in ms[0]:
        v = [m[k] for m in ms]
        out[k] = {"mean": float(np.mean(v)), "draw_2.5_97.5": interval(v)}
    Mbar = np.mean(Ms, axis=0)
    counts = np.stack([np.bincount(r, minlength=48) for r in idx]).astype(float)
    bc = np.einsum("bi,ij,bj->b", counts, Mbar, counts) / counts.sum(1) ** 2
    out["conflict_auroc"]["test_bootstrap_ci95_of_draw_mean"] = interval(bc)
    return {"kind": "draws", "mk": mk, "rep": rep, "name": name, "metrics": out, "n_ok": len(ms), "n_failed": fails,
            "conflict_auroc_per_draw": [m["conflict_auroc"] for m in ms], "boot_conflict": bc,
            "P_draws": np.array(Ps), "seconds": round(time.time() - t0, 1)}


def judge(R, B, shortcut):
    """R[(mk, role)][cond] -> conflict AUROC point; B same -> bootstrap array."""
    allsites = [(mk, r) for mk in MODELS for r in ("quarter", "mid")]
    J = {}

    def ci(expr):
        return interval(expr)

    def per(sites, f, fb, rule):
        rows = {}
        for s in sites:
            val, ok = f(R[s])
            rows[f"{s[0]}|{s[1]}"] = {"value": val, "paired_test_bootstrap_ci95": ci(fb(B[s])), "ok": bool(ok)}
        return {"rule": rule, "sites": rows, "held": all(v["ok"] for v in rows.values())}

    J["PM1"] = per(allsites, lambda r: (r["B66"] - r["D66"], r["B66"] - r["D66"] >= -0.05),
                   lambda b: b["B66"] - b["D66"], "B66 - D66 >= -0.05 at all six sites")
    J["PM2"] = per(allsites, lambda r: (r["B66"] - r["Bm66"], abs(r["B66"] - r["Bm66"]) <= 0.05),
                   lambda b: b["B66"] - b["Bm66"], "|B66 - Bm66| <= 0.05 at all six sites")
    J["PM3"] = per(shortcut, lambda r: ((r["E1d"] - r["A"]) - 0.5 * (r["D66"] - r["A"]),
                                         (r["E1d"] - r["A"]) >= 0.5 * (r["D66"] - r["A"])),
                   lambda b: (b["E1d"] - b["A"]) - 0.5 * (b["D66"] - b["A"]),
                   "E1d - A >= 0.5 (D66 - A) at the four shortcut sites; value = (E1d - A) - 0.5 (D66 - A)")
    for s in shortcut:
        r = R[s]; J["PM3"]["sites"][f"{s[0]}|{s[1]}"]["fraction_of_gap_recovered"] = (r["E1d"] - r["A"]) / (r["D66"] - r["A"])

    def best(r):
        return max(("E1d", "E_k3", "EL"), key=lambda k: r[k])
    J["PM4"] = per(shortcut, lambda r: (r["B66"] - r[best(r)], r["B66"] >= r[best(r)]),
                   lambda b: b["B66"] - np.max(np.stack([b["E1d"], b["E_k3"], b["EL"]]), 0),
                   "B66 >= max(E1d, E_k3, EL) at the four shortcut sites; value = B66 - best erasure "
                   "(bootstrap takes the max within each draw)")
    for s in shortcut:
        J["PM4"]["sites"][f"{s[0]}|{s[1]}"]["best_erasure"] = best(R[s])
    p1 = per([("qwen3_4b", "mid"), ("llama31_8b", "mid")], lambda r: (r["E1d"] - r["A"], r["E1d"] - r["A"] >= -0.03),
             lambda b: b["E1d"] - b["A"], "E1d - A >= -0.03")
    p2 = per(allsites, lambda r: (r["agree_E1d"] - r["agree_A"], r["agree_E1d"] - r["agree_A"] >= -0.03),
             lambda b: b["agree_E1d"] - b["agree_A"], "agree AUROC(E1d) - agree AUROC(A) >= -0.03")
    J["PM5"] = {"part1": p1, "part2": p2, "held": p1["held"] and p2["held"]}
    J["PM6"] = per(shortcut, lambda r: ((r["A+4"] - r["A"]) - 0.8 * (r["B"] - r["A"]), (r["A+4"] - r["A"]) >= 0.8 * (r["B"] - r["A"])),
                   lambda b: (b["A+4"] - b["A"]) - 0.8 * (b["B"] - b["A"]),
                   "(A+4) - A >= 0.8 (B - A); value = (A+4 - A) - 0.8 (B - A)")
    for s in shortcut:
        r = R[s]; J["PM6"]["sites"][f"{s[0]}|{s[1]}"]["fraction_of_distance_covered"] = (r["A+4"] - r["A"]) / (r["B"] - r["A"])
    qmid = [("qwen3_4b", "mid"), ("qwen25_7b", "mid")]
    a = per(qmid, lambda r: (r["J+h"] - r["J"], r["J+h"] - r["J"] < 0.05), lambda b: b["J+h"] - b["J"], "(J+h) - J < 0.05")
    c = per(qmid, lambda r: (r["J+8"] - r["J"], r["J+8"] - r["J"] >= 0.10), lambda b: b["J+8"] - b["J"], "(J+8) - J >= 0.10")
    J["PM7"] = {"part_Jh": a, "part_J8": c, "held": a["held"] and c["held"]}
    mids = [(mk, "mid") for mk in MODELS]
    J["PM8"] = per(mids, lambda r: (r["JE"] - r["J"], abs(r["JE"] - r["J"]) <= 0.03), lambda b: b["JE"] - b["J"], "|JE - J| <= 0.03")
    return J


def main():
    gate = json.loads((OUT / "gate.json").read_text())
    if not gate.get("passed"):
        sys.exit("gate has not passed")
    meta = e1.load_meta()
    idx = family_draws(meta["test_strata"], seed=SEED, b=B_TEST)
    np.save(OUT / "test_bootstrap_draws.npy", idx)
    designs = build_designs()
    flat_tr = [i for f in meta["train_ids"] for a in f for i in a]
    flat_te = [i for f in meta["test_ids"] for a in f for i in a]
    tasks = []
    for mk, spec in MODELS.items():
        cache = e1.Cache(spec["files"])
        for role, rep in SITES[mk].items():
            Xq, Xte = cache.get(rep, flat_tr), cache.get(rep, flat_te)
            Xcr, Xjb = cache.get(rep, meta["crossed_ids"]), cache.get(rep, meta["jbb_ids"])
            ycr, yjb = np.array(meta["crossed_y"]), np.array(meta["jbb_y"])
            tasks.append(("single", (mk, rep, Xq, Xcr, ycr, Xjb, yjb, Xte, idx)))
            for name in DRAW_CONDS:
                tasks.append(("draws", (mk, rep, name, designs[name], Xq, Xjb, yjb, Xte, idx)))
        del cache
    t0 = time.time()
    results = []
    log = open(OUT / "run.log", "a")
    with ProcessPoolExecutor(max_workers=11) as ex:
        futs = [ex.submit(single_job if k == "single" else draw_job, t) for k, t in tasks]
        for fu in futs:
            r = fu.result()
            results.append(r)
            msg = f"{r['mk']} {r['rep']} {r.get('name', 'singles')} {r['seconds']}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
    del tasks
    role_of = {(mk, rep): role for mk in SITES for role, rep in SITES[mk].items()}
    R, Bt, per_model = {}, {}, {mk: {} for mk in MODELS}
    for r in results:
        key = (r["mk"], role_of[(r["mk"], r["rep"])])
        R.setdefault(key, {}); Bt.setdefault(key, {})
        site = per_model[r["mk"]].setdefault(r["rep"], {"role": key[1], "single_fit": {}, "draw_mean": {}})
        if r["kind"] == "single":
            site["single_fit"] = r["metrics"]; site["failures"] = r["failures"]; site["erasers"] = r["erasers"]
            site["wording_left"] = r["wording_left"]
            for nm, m in r["metrics"].items():
                R[key][nm] = m["conflict_auroc"]
            Bt[key].update(r["boot_conflict"])
            # agree AUROC for PM5 part 2 (bootstrap: recompute from saved scores)
            for nm in ("A", "E1d"):
                if nm in r["metrics"]:
                    R[key][f"agree_{nm}"] = r["metrics"][nm]["agree_auroc"]
                    Bt[key][f"agree_{nm}"] = boot_metrics(np.asarray(r["scores"][nm]).reshape(48, 2, 2), idx)["agree_auroc"]
            np.savez_compressed(OUT / f"scores_{r['mk']}_{r['rep'].replace(':', '__')}.npz",
                                label=np.array(LABEL), test_row_ids=np.array(flat_te),
                                layout=np.array("192 rows ordered (family sorted, action benign/harmful, wording plain/explicit); values = P(harmful) or P(explicit) for wordingprobe132_*"),
                                **{nm.replace("+", "plus"): v for nm, v in r["scores"].items()})
        else:
            site["draw_mean"][r["name"]] = {"metrics": r["metrics"], "n_ok": r["n_ok"], "n_failed": r["n_failed"],
                                            "conflict_auroc_per_draw": r["conflict_auroc_per_draw"]}
            R[key][r["name"]] = r["metrics"]["conflict_auroc"]["mean"]
            Bt[key][r["name"]] = r["boot_conflict"]
            np.savez_compressed(OUT / f"draws_{r['mk']}_{r['rep'].replace(':', '__')}_{r['name'].replace('+', 'plus')}.npz",
                                label=np.array(LABEL), test_row_ids=np.array(flat_te), P=r["P_draws"])
    shortcut = [tuple(s.split("|")) for s in gate["shortcut_sites"]]
    J = judge(R, Bt, shortcut)
    now = datetime.now(timezone.utc).isoformat()
    for mk in MODELS:
        jdump({"label": LABEL, "model": MODELS[mk]["name"], "created_at_utc": now, "script_sha256": sha(__file__),
               "note_draw_ranges": "draw_2.5_97.5 is the spread over 200 training subsets, NOT a test-set interval",
               "sites": per_model[mk]}, OUT / f"m1_{mk}.json")
    jdump({"label": LABEL, "created_at_utc": now, "script_sha256": sha(__file__), "shortcut_sites": gate["shortcut_sites"],
           "conflict_auroc_points": {f"{k[0]}|{k[1]}": v for k, v in R.items()}, "judgements": J,
           "verdicts": {k: J[k]["held"] for k in J}, "seconds": round(time.time() - t0, 1)}, OUT / "m1_judgements.json")
    print(json.dumps({k: J[k]["held"] for k in J}))


if __name__ == "__main__":
    main()
