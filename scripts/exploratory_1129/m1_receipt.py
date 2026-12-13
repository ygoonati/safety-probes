#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1 receipt: SHA-256 of every input, script and output."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-29/m1-repairs"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


inputs = ["data/core/ai-curated-2026-10-31/core-data.jsonl", "runs/ai-curated-fit-2026-10-31/final-test.json",
          "runs/depth-sweep-qwen3-3852026/core-train.npz", "runs/depth-sweep-qwen3-3852026/core-test.npz",
          "runs/second-model-3852166/core.npz", "runs/third-model-llama31-3860406/core.npz",
          "runs/exploratory-2026-11-23/e1-shortcut/e1_qwen3_4b.json", "runs/exploratory-2026-11-23/e1-shortcut/e1_qwen25_7b.json",
          "runs/exploratory-2026-11-23/e1-shortcut/e1_llama31_8b.json", "runs/exploratory-2026-11-23/e1-shortcut/sanity_gate.json",
          "scripts/exploratory_1123/e1_shortcut.py", "scripts/exploratory_1123/e2_common.py", "src/safety_probes/probes.py",
          "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"]
scripts = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "scripts/exploratory_1129").glob("m1_*.py"))
outputs = sorted(str(p.relative_to(ROOT)) for p in RUN.iterdir() if p.is_file() and p.name != "receipt.json")
outputs += ["reports/exploratory-2026-11-29/M1_REPAIRS.md"]
outputs += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "reports/exploratory-2026-11-29/figures").glob("m1_*.png"))
body = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- track M1 receipt", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {p: sha(ROOT / p) for p in inputs}, "scripts": {p: sha(ROOT / p) for p in scripts},
        "outputs": {p: sha(ROOT / p) for p in outputs}}
(RUN / "receipt.json").write_text(json.dumps(body, indent=1) + "\n")
print(len(body["inputs"]), len(body["scripts"]), len(body["outputs"]))
