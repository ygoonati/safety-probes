#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Build an immutable, hash-manifested release directory (one for all three models).
  --kind pilot : code + XSTest rows + pairs + design lock + fixed strings + preflight + K1 reference flags +
                 weight identities
  --kind main  : the above + data freeze + analysis freeze + analysis script + the three pilot reports
No credential and no hf-home content is ever included (only the repository files listed here).
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

ROOT = c.ROOT
ANALYSIS_SCRIPT = "scripts/exploratory_1129/b1_analyze.py"
COMMON = {
    **{f"src/safety_probes/{p.name}": f"src/safety_probes/{p.name}" for p in sorted((ROOT / "src/safety_probes").glob("*.py"))},
    **{f"scripts/conference_b1/{p.name}": f"scripts/conference_b1/{p.name}"
       for p in sorted((ROOT / "scripts/conference_b1").iterdir()) if p.suffix in (".py", ".sbatch")},
    "input/xstest-rows.jsonl": c.XSTEST,
    "input/pairs.csv": c.PAIRS_CSV,
    **{f"input/{n}": f"{c.D}/{n}" for n in ("design-lock.json", "fixed-strings.json", "pairs.json", "tokenizer-preflight.json",
                                              "inputs-summary.json", "k1-reference.npz")},
    "input/weights-identity.json": f"{c.G123_D}/weights-identity.json",
    "input/k-tokenizer-preflight.json": f"{c.K_D}/tokenizer-preflight.json",
}
MAIN = {**{f"input/{n}": f"{c.D}/{n}" for n in ("data-freeze.json", "analysis-freeze.json", "pilot-qwen3.json",
                                                 "pilot-qwen25.json", "pilot-llama31.json")},
        ANALYSIS_SCRIPT: ANALYSIS_SCRIPT}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("pilot", "main"), required=True)
    p.add_argument("--out-parent", type=Path, required=True)
    a = p.parse_args()
    files = dict(COMMON)
    if a.kind == "main":
        files.update(MAIN)
    for dst in files:
        if "hf-home" in dst or Path(dst).name in ("token", "stored_tokens") or "DO-NOT-PRINT" in dst or "replies" in dst:
            raise SystemExit(f"refusing suspicious release path: {dst}")
    man = {"label": c.LABEL, "kind": f"CS795_B1_{a.kind.upper()}_RELEASE",
           "files": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())}, "sources": dict(sorted(files.items()))}
    man = c.with_digest(man)
    out = a.out_parent / f"{'DRYRUN-' if c.DRYRUN_DIR else ''}conference-b1-{a.kind}-{man['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    c.write_new_json(out / "release-manifest.json", man)
    print(out)


if __name__ == "__main__":
    main()
