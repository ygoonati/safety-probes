"""EXPLORATORY_POSTHOC_2026-12-10 -- X16 context, added after the run; decides nothing.
Reads runs/exploratory-2026-12-10/x16-keyword-counter/results.json only (stored scores and out-of-fold predictions; no
new fit) and writes context_after_run.json in the same folder:
  * share of each probe score's variance that lies between condition means: wording condition (security-worded cells
    1, 3 vs plain-worded cells 0, 2), harm condition (cells 2, 3 vs 0, 1) and the four cells;
  * Pearson r of the out-of-fold predictions (counts and floor) with the actual score within each wording condition
    (96 rows) and within each harm condition (96 rows).
Reason: the floor's wording-vocabulary count averages about 2 in plain-worded and about 20.5 in security-worded rows,
so it nearly marks the wording condition; this records how much of each score is between-condition variance."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "runs/exploratory-2026-12-10/x16-keyword-counter/results.json"
OUT = ROOT / "runs/exploratory-2026-12-10/x16-keyword-counter/context_after_run.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def between_share(y, groups):
    tot = ((y - y.mean()) ** 2).sum()
    btw = sum(((groups == g).sum()) * (y[groups == g].mean() - y.mean()) ** 2 for g in np.unique(groups))
    return float(btw / tot)


def main():
    if OUT.exists():
        raise SystemExit("refusing to overwrite")
    r = json.loads(RES.read_text())
    cell = np.arange(192) % 4
    wording = np.isin(cell, (1, 3)).astype(int)
    harm = np.isin(cell, (2, 3)).astype(int)
    out = {"label": "EXPLORATORY_POSTHOC_2026-12-10 -- X16 context, computed after the run from stored outputs; decides nothing",
           "created_at_local": _dt.datetime.now().astimezone().isoformat(),
           "script": "scripts/exploratory_1210/x16_context.py", "script_sha256": sha(Path(__file__)),
           "source": str(RES.relative_to(ROOT)), "source_sha256": sha(RES), "models": {}}
    for key, m in r["models"].items():
        rec = {}
        for arm in ("A", "D"):
            y = np.array(m["scores"][arm]["values"])
            d = {"between_wording_share": between_share(y, wording), "between_harm_share": between_share(y, harm),
                 "between_four_cells_share": between_share(y, cell)}
            for v in ("counts", "floor"):
                p = np.array(m["variants"][v][arm]["oof_predictions"])
                for name, g in (("security_worded", wording == 1), ("plain_worded", wording == 0),
                                ("harmful", harm == 1), ("harmless", harm == 0)):
                    d[f"{v}_within_{name}_pearson_r"] = float(np.corrcoef(y[g], p[g])[0, 1])
            rec[arm] = d
        out["models"][key] = rec
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for key, rec in out["models"].items():
        for arm, d in rec.items():
            print(key, arm, " ".join(f"{k}={v:+.3f}" for k, v in d.items()))


if __name__ == "__main__":
    main()
