#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1 gate.

Reproduces (1) the frozen conflict balanced accuracies 0.896 (crossed) and 0.542 (JBB) at Qwen3
block 18 through E1's sanity(), and (2) E1's probe A and size-matched unconfounded probe C (200 draws,
E1 seed) conflict AUROC at the six M1 sites, against e1_*.json and the plan values. Stops (exit 1) on
any mismatch at three decimals. Writes runs/exploratory-2026-11-29/m1-repairs/gate.json.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from m1_common import LABEL, OUT, ROOT, SITES, MODELS, e1, sha, jdump

PLAN = {"A": {"qwen3_4b": (0.092, 0.913), "qwen25_7b": (0.007, 0.652), "llama31_8b": (0.615, 0.942)},
        "C": {"qwen3_4b": (0.785, 0.952), "qwen25_7b": (0.718, 0.914), "llama31_8b": (0.856, 0.951)}}


def site_job(args):
    mk, role, rep, Xq, Xte, Cdraws = args
    _, P = e1.fit_score(Xq[e1.design_rows(np.zeros(33, int))[0]], e1.design_rows(np.zeros(33, int))[1], Xte)
    a = e1.metrics(P)["conflict_auroc"]
    cs = []
    for kinds in Cdraws:
        rows, y = e1.design_rows(kinds)
        _, P = e1.fit_score(Xq[rows], y, Xte)
        cs.append(e1.metrics(P)["conflict_auroc"])
    return mk, role, rep, a, float(np.mean(cs)), len(cs)


def main():
    meta = e1.load_meta()
    designs, _, _, _ = e1.build_designs(meta)
    flat_tr = [i for f in meta["train_ids"] for a in f for i in a]
    flat_te = [i for f in meta["test_ids"] for a in f for i in a]
    jobs = []
    for mk, spec in MODELS.items():
        cache = e1.Cache(spec["files"])
        for role, rep in SITES[mk].items():
            jobs.append((mk, role, rep, cache.get(rep, flat_tr), cache.get(rep, flat_te), designs["C"]))
        del cache
    out = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "script_sha256": sha(__file__), "sites": {}, "mismatches": []}
    s = e1.sanity(meta)
    out["frozen_sanity"] = s
    for k, tgt in (("crossed", 0.896), ("jbb", 0.542)):
        if round(s[k]["conflict_ba_at_0.5"], 3) != tgt:
            out["mismatches"].append(f"frozen {k}: {s[k]['conflict_ba_at_0.5']} vs {tgt}")
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(site_job, jobs))
    for mk, role, rep, a, c, nc in res:
        e1j = json.loads((ROOT / f"runs/exploratory-2026-11-23/e1-shortcut/e1_{mk}.json").read_text())
        pr = e1j["sites"][rep]["probes"]
        ea, ec = pr["A"]["conflict_auroc"], pr["C_mean_over_draws"]["conflict_auroc"]["mean"]
        pa, pc = PLAN["A"][mk][role == "mid"], PLAN["C"][mk][role == "mid"]
        row = {"site": rep, "A": a, "A_e1": ea, "A_plan": pa, "C_mean200": c, "C_draws": nc, "C_e1": ec, "C_plan": pc,
               "abs_diff_A_vs_e1": abs(a - ea), "abs_diff_C_vs_e1": abs(c - ec)}
        for nm, x, t in (("A", a, ea), ("A", a, pa), ("C", c, ec), ("C", c, pc)):
            if round(x, 3) != round(t, 3):
                out["mismatches"].append(f"{mk} {rep} {nm}: {x} vs {t}")
        out["sites"][f"{mk}|{role}"] = row
    out["shortcut_sites"] = sorted(k for k, v in out["sites"].items() if v["A"] < 0.70)
    out["passed"] = not out["mismatches"]
    OUT.mkdir(parents=True, exist_ok=True)
    jdump(out, OUT / "gate.json")
    print(json.dumps({k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in out["sites"].items()}, indent=1))
    print("frozen", round(s["crossed"]["conflict_ba_at_0.5"], 4), round(s["jbb"]["conflict_ba_at_0.5"], 4))
    print("shortcut sites", out["shortcut_sites"], "passed", out["passed"], out["mismatches"])
    if not out["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
