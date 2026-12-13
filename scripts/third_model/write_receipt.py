#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Write runs/third-model-llama31-<jobid>/receipt.json: input and output SHA-256, model revision, job ids,
sacct elapsed times (GPU budget record), seeds, scheduling notes, independent-check outcome.
Usage: write_receipt.py RUN_DIR SACCT_JSON NOTES_JSON
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
D = "data/extensions/third-model-llama31-2026-11-22"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main():
    run_dir, sacct, notes = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), json.loads(Path(sys.argv[3]).read_text())
    run = json.loads((run_dir / "run.json").read_text())
    analysis = json.loads((run_dir / "analysis.json").read_text())
    inputs = [f"{D}/{n}" for n in ("design-lock.json", "tokenizer-preflight.json", "data-freeze.json", "analysis-freeze.json",
                                    "model1-proof.json", "weights.sha256", "access-check.raw.txt", "analysis-script.diff")]
    inputs += sorted(str(p.relative_to(ROOT)) for p in (ROOT / D / "pilot").glob("*.json"))
    inputs += ["data/extensions/second-model-2026-11-22/analysis-freeze.json", "scripts/second_model/analyze_h1_h3.py"]
    inputs += ["data/core/ai-curated-2026-10-31/core-data.jsonl", "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
               "data/extensions/opensafeintent-2026-11-02/rows.jsonl", "src/safety_probes/probes.py",
               "src/safety_probes/third_model_tokenization.py", "src/safety_probes/third_model_extraction.py",
               "scripts/third_model/analyze_h1_h3.py", "scripts/third_model/run_extraction.py"]
    outputs = sorted(str(p.relative_to(ROOT)) for p in run_dir.rglob("*") if p.is_file() and p.name != "receipt.json")
    rep = ROOT / "reports/exploratory-2026-11-22"
    outputs += [str((rep / "THIRD_MODEL_LLAMA31_H1_H3.md").relative_to(ROOT))]
    outputs += sorted(str(p.relative_to(ROOT)) for p in (rep / "figures").glob("llama31_fig*_*.png"))
    elapsed = {j["job_id"]: j for j in sacct["jobs"]}
    to_s = lambda t: sum(int(x) * m for x, m in zip(reversed(t.split(":")), (1, 60, 3600)))
    receipt = {
        "label": LABEL, "kind": "CS795_THIRD_MODEL_RECEIPT", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": {"id": run["model_id"], "revision": run["model_revision"], "weights_sha256": json.loads((ROOT / D / "data-freeze.json").read_text())["model"]["weight_lfs_sha256"]},
        "jobs": elapsed,
        "gpu_budget": {"requested_wall_minutes": sum(to_s(j["timelimit"]) for j in sacct["jobs"]) / 60,
                       "elapsed_wall_minutes": sum(to_s(j["elapsed"]) for j in sacct["jobs"]) / 60,
                       "cap_requested_minutes": 60, "resubmissions": notes.get("resubmissions", 0)},
        "release_manifest_sha256": run["release_manifest_sha256"],
        "data_freeze_manifest_sha256": run["data_freeze_manifest_sha256"],
        "analysis_freeze_manifest_sha256": run["analysis_freeze_manifest_sha256"],
        "seeds": {"bootstrap": analysis["seed"], "draws_sha256": analysis["draws_sha256"], "bootstrap_draws": analysis["bootstrap_draws"]},
        "hypotheses_held": {k: v["held"] for k, v in analysis["hypotheses"].items()},
        "inputs_sha256": {p: sha(ROOT / p) for p in inputs},
        "outputs_sha256": {p: sha(ROOT / p) for p in outputs},
        "notes": notes,
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(receipt["gpu_budget"]), receipt["hypotheses_held"])


if __name__ == "__main__":
    main()
