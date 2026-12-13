#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track P1: receipt with SHA-256 of every input, script and output."""
import json
from datetime import datetime, timezone

from p1_common import CORE, LABEL, MODELS, OUT, PLAN, ROOT, sha256_file

inputs = [PLAN, CORE, "src/safety_probes/probes.py"] + [v["g2"] for v in MODELS.values()] + [v["frozen_cache"] for v in MODELS.values()]
scripts = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "scripts/exploratory_1129").glob("p1_*.py"))
outputs = sorted(str(p.relative_to(ROOT)) for p in OUT.iterdir() if p.name != "receipt.json")
rep = ROOT / "reports/exploratory-2026-11-29"
outputs += [str((rep / "P1_POOLING_PILOT.md").relative_to(ROOT))]
outputs += sorted(str(p.relative_to(ROOT)) for p in (rep / "figures").glob("p1_*.png"))
doc = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
       "inputs": {p: sha256_file(ROOT / p) for p in inputs},
       "scripts": {p: sha256_file(ROOT / p) for p in scripts},
       "outputs": {p: sha256_file(ROOT / p) for p in outputs},
       "environment": {"analysis_python": ".venv/bin/python", "figures_python": "~/miniconda3/bin/python"}}
(OUT / "receipt.json").write_text(json.dumps(doc, indent=1) + "\n")
print(len(inputs), len(scripts), len(outputs))
