#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

Build an immutable, hash-manifested release directory (one for all three models).
  --kind pilot : code + core rows + requests.jsonl + design lock + preflight + weight identities
  --kind main  : the above + data freeze + analysis freeze + the three pilot reports + the analysis scripts
No credential and no hf-home content is ever included (only the repository files listed here).
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

ROOT = c.ROOT
COMMON = {
    **{f"src/safety_probes/{p.name}": f"src/safety_probes/{p.name}" for p in sorted((ROOT / "src/safety_probes").glob("*.py"))},
    "scripts/numerical_diagnostic.py": "scripts/numerical_diagnostic.py",
    **{f"scripts/conference_p2x2/{p.name}": f"scripts/conference_p2x2/{p.name}"
       for p in sorted((ROOT / "scripts/conference_p2x2").iterdir()) if p.suffix in (".py", ".sbatch")},
    "input/core-data.jsonl": c.CORE,
    **{f"input/{n}": f"{c.D}/{n}" for n in ("requests.jsonl", "inputs-summary.json", "design-lock.json", "tokenizer-preflight.json")},
    "input/weights-identity.json": f"{c.G123_D}/weights-identity.json",
}
ANALYSIS_SCRIPTS = ("scripts/exploratory_1129/p2_common.py", "scripts/exploratory_1129/p2_analyze.py",
                    "scripts/exploratory_1129/x2_analyze.py")
MAIN = {**{f"input/{n}": f"{c.D}/{n}" for n in ("data-freeze.json", "analysis-freeze.json", "pilot-qwen3.json",
                                                 "pilot-qwen25.json", "pilot-llama31.json")},
        **{p: p for p in ANALYSIS_SCRIPTS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("pilot", "main"), required=True)
    p.add_argument("--out-parent", type=Path, required=True)
    a = p.parse_args()
    real = not c.DRYRUN_DIR
    files = dict(COMMON)
    if a.kind == "main":
        files.update(MAIN)
    for dst in files:
        if "hf-home" in dst or Path(dst).name in ("token", "stored_tokens") or "replies" in dst or "DO-NOT-PRINT" in dst:
            raise SystemExit(f"refusing suspicious release path: {dst}")
    man = {"label": c.LABEL, "kind": f"CS795_P2X2_{a.kind.upper()}_RELEASE",
           "files": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())}, "sources": dict(sorted(files.items()))}
    man = c.with_digest(man)
    out = a.out_parent / f"{'' if real else 'DRYRUN-'}conference-p2x2-{a.kind}-{man['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    c.write_new_json(out / "release-manifest.json", man)
    print(out)


if __name__ == "__main__":
    main()
