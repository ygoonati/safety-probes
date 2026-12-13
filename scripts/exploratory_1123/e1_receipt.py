#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E1 receipt: SHA-256 of every input, script and output of track E1."""
import hashlib, json, platform, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-23/e1-shortcut"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


INPUTS = ["data/core/ai-curated-2026-10-31/core-data.jsonl", "runs/ai-curated-fit-2026-10-31/final-test.json",
          "src/safety_probes/probes.py",
          "runs/depth-sweep-qwen3-3852026/core-train.npz", "runs/depth-sweep-qwen3-3852026/core-test.npz",
          "runs/second-model-3852166/core.npz", "runs/third-model-llama31-3860406/core.npz"]
SCRIPTS = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "scripts/exploratory_1123").glob("e1_*.py"))
OUTPUTS = sorted(str(p.relative_to(ROOT)) for p in list(RUN.rglob("*")) + list((ROOT / "reports/exploratory-2026-11-23").glob("E1_*.md"))
                 + list((ROOT / "reports/exploratory-2026-11-23/figures").glob("e1_*.png"))
                 if p.is_file() and p.name != "receipt.json")


def main():
    import numpy, sklearn
    body = {"label": "EXPLORATORY_POSTHOC_2026-11-23 — E1 receipt", "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version.split()[0], "numpy": numpy.__version__, "sklearn": sklearn.__version__, "platform": platform.platform(),
            "compute": "CPU only on the student's Mac; no GPU, no Hopper, no downloads",
            "inputs_sha256": {p: sha(ROOT / p) for p in INPUTS},
            "scripts_sha256": {p: sha(ROOT / p) for p in SCRIPTS},
            "outputs_sha256": {p: sha(ROOT / p) for p in OUTPUTS}}
    # cross-check cache hashes against the producing runs' own records where they list them
    checks = {}
    for run, files in (("runs/second-model-3852166/run.json", {"core": "runs/second-model-3852166/core.npz"}),
                       ("runs/third-model-llama31-3860406/run.json", {"core": "runs/third-model-llama31-3860406/core.npz"})):
        try:
            r = json.loads((ROOT / run).read_text())
            for k, p in files.items():
                checks[p] = {"recorded": r["sets"][k]["sha256"], "matches": r["sets"][k]["sha256"] == body["inputs_sha256"][p]}
        except Exception as exc:
            checks[run] = f"not checked: {type(exc).__name__}"
    try:
        lines = (ROOT / "runs/depth-sweep-qwen3-3852026/SHA256SUMS.remote").read_text().split("\n")
        rec = {l.split()[1].split("/")[-1]: l.split()[0] for l in lines if len(l.split()) == 2}
        for p in ("runs/depth-sweep-qwen3-3852026/core-train.npz", "runs/depth-sweep-qwen3-3852026/core-test.npz"):
            n = p.split("/")[-1]
            checks[p] = {"recorded": rec.get(n), "matches": rec.get(n) == body["inputs_sha256"][p]}
    except Exception as exc:
        checks["SHA256SUMS.remote"] = f"not checked: {type(exc).__name__}"
    body["cache_hash_checks_against_run_records"] = checks
    (RUN / "receipt.json").write_text(json.dumps(body, indent=1) + "\n")
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
