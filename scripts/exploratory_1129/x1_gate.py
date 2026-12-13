#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track X1 analysis gate, on SAVED data from the three existing models only.

Run before any new-model number is computed. The X1 analysis functions (x1_common.site; p2_common.fit_trainset /
quartet_metrics as used by x1_analyze) must reproduce known numbers:
  (1) Qwen3-4B block 18 LUT (depth-sweep caches): crossed and JBB conflict-cell balanced accuracy 0.896 / 0.542,
      wording (register) share and conflict AUROC of runs/exploratory-2026-11-21/t6-synthesis/independent_check.json;
  (2) Qwen2.5-7B and Llama 3.1 8B, every all-block site (blocks 1..L x LUT and generation prefix): crossed and JBB
      conflict BA, register share and conflict AUROC of the saved second- and third-model analysis.json;
  (3) P2/M1 gate values (p2_common.GATE_TARGETS): A at the quarter and middle block and D at the middle block, LUT.
Rule: every compared value equal at three decimals (round(x, 3)); maximum absolute differences recorded.
Writes runs/exploratory-2026-11-29/x1-new-models/gate-saved-data.json; exit 1 on any mismatch.
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np

import p2_common as p
import x1_common as x

EXISTING = {"qwen25": {"files": ["runs/second-model-3852166/core.npz"], "analysis": "runs/second-model-3852166/analysis.json"},
            "llama31": {"files": ["runs/third-model-llama31-3860406/core.npz"], "analysis": "runs/third-model-llama31-3860406/analysis.json"},
            "qwen3": {"files": ["runs/depth-sweep-qwen3-3852026/core-train.npz", "runs/depth-sweep-qwen3-3852026/core-test.npz"]}}
KEYS = (("conflict_ba_at_0.5", "conflict_ba_at_0.5"), ("register_share", "register_share"), ("conflict_auroc", "conflict_auroc"))


def main():
    meta = p.load_meta()
    draws = p.family_draws(meta["strata"], x.STREAM_ALLBLOCK, n=200)  # intervals are not part of the gate
    out = {"label": x.LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": p.sha(__file__),
           "inputs_sha256": {f: p.sha(p.ROOT / f) for v in EXISTING.values() for f in v["files"]}, "checks": {},
           "max_abs_diff": {}, "mismatches": []}
    # (1) Qwen3 block 18
    ref = json.loads((p.ROOT / "runs/exploratory-2026-11-21/t6-synthesis/independent_check.json").read_text())["V1_T2_T1_original_test"]
    src = x.AllBlock([p.ROOT / f for f in EXISTING["qwen3"]["files"]])
    r, _ = x.site(src, "block_18:last_user_content_token", meta, draws)
    for reg in ("crossed", "jbb"):
        for mine, theirs in (("conflict_ba_at_0.5", "conflict_ba_at_0.5"), ("register_share", "register_variance_share"),
                             ("conflict_auroc", "auroc_conflict")):
            a, b = r[reg]["point"][mine], ref[reg][theirs]
            out["checks"][f"qwen3|block_18:lut|{reg}|{mine}"] = [a, b]
            if round(a, 3) != round(b, 3):
                out["mismatches"].append(f"qwen3 {reg} {mine}: {a} vs {b}")
    for reg, tgt in (("crossed", 0.896), ("jbb", 0.542)):
        if round(r[reg]["point"]["conflict_ba_at_0.5"], 3) != tgt:
            out["mismatches"].append(f"qwen3 {reg} BA vs {tgt}")
    # (2) every all-block site of the second and third model
    for mk in ("qwen25", "llama31"):
        an = json.loads((p.ROOT / EXISTING[mk]["analysis"]).read_text())["sites"]
        src = x.AllBlock([p.ROOT / f for f in EXISTING[mk]["files"]])
        diffs = []
        for rep in src.reps():
            r, _ = x.site(src, rep, meta, draws)
            for reg in ("crossed", "jbb"):
                for mine, theirs in KEYS:
                    a, b = r[reg]["point"][mine], an[rep][reg]["point"][theirs]
                    diffs.append(abs(a - b))
                    if round(a, 3) != round(b, 3):
                        out["mismatches"].append(f"{mk} {rep} {reg} {mine}: {a} vs {b}")
        out["checks"][f"{mk}|all_sites"] = {"sites": len(src.reps()), "values_compared": len(diffs)}
        out["max_abs_diff"][mk] = float(max(diffs))
    # (3) P2/M1 gate values through the pooled-analysis path (LUT)
    blocks = {"qwen3": (9, 18), "qwen25": (7, 14), "llama31": (8, 16)}
    for mk, b2 in blocks.items():
        src = x.AllBlock([p.ROOT / f for f in EXISTING[mk]["files"]])
        for bi, b in enumerate(b2):
            Xtr = src.get(f"block_{b}:last_user_content_token", meta["train_flat"])
            Xte = src.get(f"block_{b}:last_user_content_token", meta["test_flat"])
            for t in ("A", "D"):
                s, _ = p.fit_trainset(t, Xtr)
                v = p.quartet_metrics(s(Xte).reshape(48, 4))["conflict_auroc"]
                tgt = p.GATE_TARGETS["A"][mk][bi] if t == "A" else (p.GATE_TARGETS["D_mid"][mk] if bi == 1 else None)
                if tgt is None:
                    continue
                out["checks"][f"{mk}|block_{b}|{t}|conflict_auroc"] = [v, tgt]
                if round(v, 3) != tgt:
                    out["mismatches"].append(f"{mk} block {b} {t}: {v} vs {tgt}")
    out["passed"] = not out["mismatches"]
    p.jdump(out, x.OUT / "gate-saved-data.json")
    print(json.dumps({"passed": out["passed"], "mismatches": out["mismatches"], "max_abs_diff": out["max_abs_diff"],
                      "qwen3_block18": {k: [round(v, 4) for v in vv] for k, vv in out["checks"].items() if k.startswith("qwen3|block_18")}}, indent=1))
    if not out["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
