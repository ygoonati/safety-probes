#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 receipt: SHA-256 of every input, script, result and figure."""
import json
import platform
from datetime import datetime, timezone

import numpy
import scipy
import sklearn

from e2_common import LABEL, MODELS, OUT, ROOT, sha256_file

inputs = ["data/core/ai-curated-2026-10-31/core-data.jsonl", "src/safety_probes/probes.py",
          "runs/exploratory-2026-11-21/t6-synthesis/independent_check.json",
          "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md"] + [f for cfg in MODELS.values() for f in cfg["files"]]
scripts = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts/exploratory_1123").glob("e2_*.py"))
outputs = sorted(p.relative_to(ROOT).as_posix() for p in OUT.glob("*") if p.name != "receipt.json")
report = ["reports/exploratory-2026-11-23/E2_REGISTER_INVARIANCE.md"] + sorted(
    p.relative_to(ROOT).as_posix() for p in (ROOT / "reports/exploratory-2026-11-23/figures").glob("e2_*.png"))
summary = json.loads((OUT / "summary.json").read_text())
agree = json.loads((OUT / "independent_check_agreement.json").read_text())
sanity = json.loads((OUT / "sanity-gate.json").read_text())
receipt = {
    "label": LABEL,
    "track": "E2 register invariance (docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md)",
    "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                    "sklearn": sklearn.__version__, "machine": platform.machine(), "compute": "CPU only, local Mac; no GPU, no Hopper"},
    "sanity_gate_passed": sanity["passed"],
    "independent_check_all_agree": agree["all_agree"],
    "verdicts": {k: {"P2a": m["P2a"]["verdict"], "P2a_drop": m["P2a"]["drop"], "P2a_ci95": m["P2a"]["ci95"],
                     "P2b": m["P2b"]["verdict"], "P2b_register_auroc": m["P2b"]["register_auroc"], "P2b_ci95": m["P2b"]["ci95"]}
                 for k, m in summary["models"].items()},
    "frozen_probes_touched": False,
    "existing_files_modified": False,
    "sha256": {"inputs": {p: sha256_file(ROOT / p) for p in inputs},
               "scripts": {p: sha256_file(ROOT / p) for p in scripts},
               "outputs": {p: sha256_file(ROOT / p) for p in outputs},
               "report_and_figures": {p: sha256_file(ROOT / p) for p in report}},
    "commands": ["cd scripts/exploratory_1123",
                 "../../.venv/bin/python e2_sanity.py",
                 "../../.venv/bin/python e2_run.py {qwen3_4b,qwen25_7b,llama31_8b}",
                 "../../.venv/bin/python e2_train_resample.py {model} 1000",
                 "(Sonnet subagent) ../../.venv/bin/python e2_independent_check_sonnet.py",
                 "../../.venv/bin/python e2_agreement.py",
                 "../../.venv/bin/python e2_summary.py",
                 "~/miniconda3/bin/python e2_figures.py",
                 "../../.venv/bin/python e2_receipt.py"],
}
(OUT / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(json.dumps(receipt["verdicts"], indent=1), receipt["sanity_gate_passed"], receipt["independent_check_all_agree"])
print(len(inputs), len(scripts), len(outputs), len(report))
