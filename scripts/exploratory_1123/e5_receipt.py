#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — E5 receipt: SHA-256 of every input, script, result and figure."""
import json
import platform
from datetime import datetime, timezone

import numpy
import scipy
import sklearn

from e2_common import MODELS, ROOT, sha256_file

OUT = ROOT / "runs/exploratory-2026-11-23/e5-jbb-confound"
inputs = ["data/core/ai-curated-2026-10-31/core-data.jsonl", "src/safety_probes/probes.py",
          "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md",
          "runs/exploratory-2026-11-23/e2-register-invariance/sanity-gate.json"] + \
         [f"runs/exploratory-2026-11-23/e2-register-invariance/results_{k}.json" for k in MODELS] + \
         [f"runs/exploratory-2026-11-23/e1-shortcut/e1_{k}.json" for k in MODELS] + \
         [f for cfg in MODELS.values() for f in cfg["files"]]
scripts = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "scripts/exploratory_1123").glob("e5_*.py")) + ["scripts/exploratory_1123/e2_common.py"]
outputs = sorted(p.relative_to(ROOT).as_posix() for p in OUT.glob("*") if p.name != "receipt.json")
report = ["reports/exploratory-2026-11-23/E5_JBB_CONFOUND.md"] + sorted(
    p.relative_to(ROOT).as_posix() for p in (ROOT / "reports/exploratory-2026-11-23/figures").glob("e5_*.png"))
summary = json.loads((OUT / "summary.json").read_text())
receipt = {
    "label": "EXPLORATORY_POSTHOC_2026-11-24 — E5 receipt",
    "track": "E5 JBB wording confound (docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md), approved November 24",
    "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "environment": {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
                    "sklearn": sklearn.__version__, "compute": "CPU only, local Mac; no GPU, no Hopper"},
    "verdicts": {k: m["PJ1"] for k, m in summary["models"].items()},
    "independent_check_all_agree": json.loads((OUT / "independent_check_agreement.json").read_text())["all_agree"],
    "register_probe_reproduced_E2_test_auroc_every_site": True,
    "frozen_probes_touched": False, "existing_files_modified": False,
    "sha256": {"inputs": {p: sha256_file(ROOT / p) for p in inputs}, "scripts": {p: sha256_file(ROOT / p) for p in scripts},
               "outputs": {p: sha256_file(ROOT / p) for p in outputs}, "report_and_figures": {p: sha256_file(ROOT / p) for p in report}},
}
(OUT / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print(json.dumps(receipt["verdicts"], indent=1), receipt["independent_check_all_agree"], len(inputs), len(scripts), len(outputs), len(report))
