#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X15 gate (CPU, stored features; new fits with the frozen recipe).

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X15 ("Gate"): refit D on all 33 crossed training families
(132 rows) at the mid block from runs/conference-p2x2-<model>-*/features.npz and reproduce P2's stored hard-case
(conflict) AUROC at LUT and mean_user (pooled) to within 1e-12; also compare with X11's stored D values.
Frozen probes untouched. Never prints request text. Writes runs/exploratory-2026-12-10/x15-data-budget/gate.json.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x15-data-budget"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X15 gate; new fits with the frozen recipe on stored features; frozen probes "
         "untouched; AI-curated labels and wording contrast (six-case student spot check)")


def main():
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    p2 = json.loads((p.P2_OUT / "results.json").read_text())
    x11 = json.loads((ROOT / "runs/exploratory-2026-12-10/x11-training-mix/results.json").read_text())
    meta = p.load_meta()
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "models": {}, "mismatches": []}
    for m in p.MODEL_ORDER:
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        mr = {"features_file": F.path, "block": b}
        for f in ("lut", "mean_user"):
            sD = p.fit_trainset("D", F.get(meta["train_flat"], f, b))[0]
            Z = sD(F.get(meta["test_flat"], f, b)).reshape(48, 4)
            a = p.auroc(Z[:, p.HP], Z[:, p.BE])
            want = p2["models"][m]["blocks"][str(b)][f]["D"]["sets"]["test"]["conflict_auroc"]
            x11v = x11["models"][m]["features"][f]["D"]["hard_auroc"]["min"]
            ok = abs(a - want) < 1e-12 and abs(a - x11v) < 1e-12
            mr[f] = {"reproduced": a, "stored_p2": want, "stored_x11": x11v, "match": ok}
            if not ok:
                res["mismatches"].append(f"{m} {f}: {a} vs P2 {want} / X11 {x11v}")
            print(m, f, a, want, x11v, ok)
        res["models"][m] = mr
    res["passed"] = not res["mismatches"]
    p.jdump(res, OUT / "gate.json")
    print("GATE", "PASS" if res["passed"] else "FAIL", res["mismatches"])


if __name__ == "__main__":
    main()
