#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — writes runs/exploratory-2026-11-23/e3-trap-words/receipt.json:
SHA-256 of every input file, script, output and figure of track E3."""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "runs/exploratory-2026-11-23/e3-trap-words"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


INPUTS = ["data/core/ai-curated-2026-10-31/core-data.jsonl", "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
          "src/safety_probes/probes.py",
          "runs/depth-sweep-qwen3-3852026/core-train.npz", "runs/depth-sweep-qwen3-3852026/core-test.npz",
          "runs/depth-sweep-qwen3-3852026/xstest.npz",
          "runs/second-model-3852166/core.npz", "runs/second-model-3852166/xstest.npz",
          "runs/third-model-llama31-3860406/core.npz", "runs/third-model-llama31-3860406/xstest.npz",
          "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md"]
rel = lambda p: str(p.relative_to(ROOT))
receipt = {
    "label": "EXPLORATORY_POSTHOC_2026-11-23",
    "kind": "CS795_E3_RECEIPT",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "track": "E3 human-written trap words and the attacker's choice of wording (docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md)",
    "compute": "CPU only on the local Mac; .venv/bin/python for analysis, ~/miniconda3/bin/python for figures; no GPU, no downloads",
    "frozen_probes_touched": False,
    "inputs_sha256": {p: sha(ROOT / p) for p in INPUTS},
    "scripts_sha256": {rel(p): sha(p) for p in sorted((ROOT / "scripts/exploratory_1123").glob("e3_*.py"))},
    "outputs_sha256": {rel(p): sha(p) for p in sorted(D.rglob("*")) if p.is_file() and p.name != "receipt.json"},
    "figures_sha256": {rel(p): sha(p) for p in sorted((ROOT / "reports/exploratory-2026-11-23/figures").glob("e3_*.png"))},
    "run_order": ["e3_compute_scores.py (sanity gate first)", "e3_analyze.py", "independent Sonnet check (own script in independent-check/)",
                  "e3_agreement.py", "e3_figures.py", "e3_receipt.py"],
}
rp = ROOT / "reports/exploratory-2026-11-23/E3_TRAP_WORDS_ATTACKER.md"
if rp.exists():
    receipt["report_sha256"] = {rel(rp): sha(rp)}
(D / "receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("receipt written;", len(receipt["inputs_sha256"]), "inputs,", len(receipt["outputs_sha256"]), "outputs")
