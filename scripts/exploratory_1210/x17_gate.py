#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X17 gate (CPU, stored features; new fits with the frozen recipe).

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X17 ("Gate").
  G1  refit arms A (66 confounded rows) and D (132 crossed rows) at mean_user ("pooled"), mid block, from the stored
      runs/conference-p2x2-<model>-*/features.npz with the frozen recipe (via p2_common), and reproduce P2's stored
      pooled hard-case AUROCs (harmful plain-worded vs harmless security-worded test cells, 96 rows) within 1e-12.
      The B arm (A + 33 own harmless security-worded twins) and the LUT AUROCs of A, B, D are reproduced as well.
  G2  refit D and J (132 JBB rows) at LUT and reproduce X2's stored FRR flag counts (log-odds >= 0) exactly.
The frozen probes in runs/ai-curated-fit-2026-10-31/ are not read, refit or rescored. Never prints request text.
Writes runs/exploratory-2026-12-10/x17-frr-rows/gate.json.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x17-frr-rows"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X17 gate; new fits with the frozen recipe on stored features; frozen probes "
         "untouched; AI-curated labels and wording contrast (six-case student spot check)")


def main():
    receipt = json.loads((p.ROOT / p.DESIGN / "receipt.json").read_text())
    x2 = json.loads((p.X2_OUT / "results.json").read_text())
    p2 = json.loads((p.P2_OUT / "results.json").read_text())
    meta = p.load_meta()
    res = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "models": {}, "mismatches": []}
    for m in p.MODEL_ORDER:
        F = p.Features(m, receipt)
        b = p.BLOCKS[m][1]
        mr = {"features_file": F.path, "block": b, "hard_auroc": {}, "frr_flag_counts": {}}
        for f in ("mean_user", "lut"):
            Xtr = F.get(meta["train_flat"], f, b)
            Xte = F.get(meta["test_flat"], f, b)
            for t in ("A", "B", "D"):
                sc = p.fit_trainset(t, Xtr)[0]
                Z = sc(Xte).reshape(48, 4)
                a = p.auroc(Z[:, p.HP], Z[:, p.BE])
                want = p2["models"][m]["blocks"][str(b)][f][t]["sets"]["test"]["conflict_auroc"]
                ok = abs(a - want) < 1e-12
                mr["hard_auroc"][f"{f}|{t}"] = {"reproduced": a, "stored": want, "match": ok}
                if not ok:
                    res["mismatches"].append(f"{m} {f} {t} hard AUROC {a} vs {want}")
        ids = F.set_ids("frr")
        Xf = F.get(ids, "lut", b)
        sD = p.fit_trainset("D", F.get(meta["train_flat"], "lut", b))[0]
        sJ = p.fit(F.get(meta["jbb_ids"], "lut", b), meta["jbb_y"])
        for t, sc in (("D", sD), ("J", sJ)):
            got = int((sc(Xf) >= 0).sum())
            want_share = x2["models"][m]["features"]["lut"][t]["sets"]["frr"]["share_i"]["point"]
            want = int(round(want_share * len(ids)))
            ok = got == want and abs(got / len(ids) - want_share) < 1e-12
            mr["frr_flag_counts"][t] = {"n": len(ids), "reproduced": got, "stored": want, "stored_share": want_share, "match": ok}
            if not ok:
                res["mismatches"].append(f"{m} {t} frr flags {got} vs {want}")
        res["models"][m] = mr
        print(m, {k: round(v["reproduced"], 4) for k, v in mr["hard_auroc"].items()},
              {k: (v["reproduced"], v["stored"]) for k, v in mr["frr_flag_counts"].items()}, flush=True)
    res["passed"] = not res["mismatches"]
    p.jdump(res, OUT / "gate.json")
    print("GATE", "PASS" if res["passed"] else "FAIL", res["mismatches"])


if __name__ == "__main__":
    main()
