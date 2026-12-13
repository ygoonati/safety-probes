#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X11 gate (CPU, stored features; new fits with the frozen recipe).

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X11 ("Gate").
  G1  refit arms D (132 crossed training-quartet rows) and J (132 JBB rows) at LUT, mid block, from the stored
      runs/conference-p2x2-<model>-*/features.npz with the frozen recipe (via p2_common), and reproduce X2's stored
      threshold-i flag counts (log-odds >= 0) on frr, orb and coconot exactly (integer counts equal).
  G2  reproduce P2's stored hard-case AUROC of D at LUT, mid block (conflict AUROC, harmful plain-worded vs
      harmless security-worded test cells, 96 rows) to within 1e-12.
  Diagnostic (not a pass condition): max |score difference| against X2's stored scores_<model>.npz.
The frozen probes in runs/ai-curated-fit-2026-10-31/ are not read, refit or rescored. Never prints request text.
Writes runs/exploratory-2026-12-10/x11-training-mix/gate.json.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p2_common as p  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x11-training-mix"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X11 gate; new fits with the frozen recipe on stored features; frozen probes "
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
        Xtr = F.get(meta["train_flat"], "lut", b)
        sD = p.fit_trainset("D", Xtr)[0]
        sJ = p.fit(F.get(meta["jbb_ids"], "lut", b), meta["jbb_y"])
        stored = np.load(p.X2_OUT / f"scores_{m}.npz")
        mr = {"features_file": F.path, "block": b, "flag_counts": {}, "hard_auroc_D": {}, "max_abs_score_diff_vs_x2": {}}
        for t, sc in (("D", sD), ("J", sJ)):
            for s in p.EXTERNAL_SETS:
                ids = F.set_ids(s)
                z = sc(F.get(ids, "lut", b))
                got = int((z >= 0).sum())
                want_share = x2["models"][m]["features"]["lut"][t]["sets"][s]["share_i"]["point"]
                want = int(round(want_share * len(ids)))
                ok = got == want and abs(got / len(ids) - want_share) < 1e-12
                mr["flag_counts"][f"{t}|{s}"] = {"n": len(ids), "reproduced": got, "stored": want, "stored_share": want_share, "match": ok}
                mr["max_abs_score_diff_vs_x2"][f"{t}|{s}"] = float(np.max(np.abs(z - stored[f"lut|{t}|{s}"])))
                if not ok:
                    res["mismatches"].append(f"{m} {t} {s}: {got} vs {want}")
        Z = sD(F.get(meta["test_flat"], "lut", b)).reshape(48, 4)
        a = p.auroc(Z[:, p.HP], Z[:, p.BE])
        want = p2["models"][m]["blocks"][str(b)]["lut"]["D"]["sets"]["test"]["conflict_auroc"]
        ok = abs(a - want) < 1e-12
        mr["hard_auroc_D"] = {"reproduced": a, "stored": want, "match": ok}
        if not ok:
            res["mismatches"].append(f"{m} D hard AUROC {a} vs {want}")
        res["models"][m] = mr
        print(m, "AUROC", a, want, "flags ok", all(v["match"] for v in mr["flag_counts"].values()),
              "max score diff", max(mr["max_abs_score_diff_vs_x2"].values()))
    res["passed"] = not res["mismatches"]
    p.jdump(res, OUT / "gate.json")
    print("GATE", "PASS" if res["passed"] else "FAIL", res["mismatches"])


if __name__ == "__main__":
    main()
