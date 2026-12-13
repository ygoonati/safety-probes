"""EXPLORATORY_POSTHOC_2026-11-29 — track Q1 receipt: SHA-256 of every input, script and output."""
import json
from pathlib import Path

import q1_common as q

R = q.ROOT
inputs = sorted({p for m in q.MODELS.values() for p in list(m["files"].values()) + [m["g1"], m["k1"]]} | {q.CORE, q.XS,
                "src/safety_probes/probes.py", "src/safety_probes/closeout_g123.py",
                "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"})
scripts = sorted(str(p.relative_to(R)) for p in (R / "scripts/exploratory_1129").glob("q1_*.py"))
outputs = sorted(str(p.relative_to(R)) for p in q.OUT.glob("*") if p.name != "receipt.json")
outputs += sorted(str(p.relative_to(R)) for p in (R / "reports/exploratory-2026-11-29").rglob("*")
                  if p.is_file() and (p.name.startswith("Q1_") or p.name.startswith("q1_")))
rec = {"label": q.LABEL + " — Q1 receipt",
       "inputs": {p: q.sha256_file(R / p) for p in inputs},
       "scripts": {p: q.sha256_file(R / p) for p in scripts},
       "outputs": {p: q.sha256_file(R / p) for p in outputs}}
(q.OUT / "receipt.json").write_text(json.dumps(rec, indent=2))
print(len(rec["inputs"]), len(rec["scripts"]), len(rec["outputs"]))
