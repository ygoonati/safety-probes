#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Build an immutable, hash-manifested release directory (one for all three models).
  --kind pilot : code + core/XSTest rows + design lock + fixed strings + preflight + directions +
                 G1 reference + weight identities
  --kind main  : the above + data freeze + analysis freeze + the three pilot reports
No credential and no hf-home content is ever included (only the repository files listed here).
Prints the release directory; its name carries the manifest hash prefix.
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
    **{f"scripts/syllabus_h123/{p.name}": f"scripts/syllabus_h123/{p.name}"
       for p in sorted((ROOT / "scripts/syllabus_h123").iterdir()) if p.suffix in (".py", ".sbatch")},
    "input/core-data.jsonl": c.CORE,
    "input/xstest-rows.jsonl": c.XSTEST,
    **{f"input/{n}": f"{c.D}/{n}" for n in ("design-lock.json", "fixed-strings.json", "tokenizer-preflight.json",
                                              "directions-summary.json", "directions-qwen3.npz", "directions-qwen25.npz",
                                              "directions-llama31.npz", "g1-reference.npz")},
    "input/weights-identity.json": f"{c.G123_D}/weights-identity.json",
}
MAIN = {f"input/{n}": f"{c.D}/{n}" for n in ("data-freeze.json", "analysis-freeze.json", "pilot-qwen3.json",
                                              "pilot-qwen25.json", "pilot-llama31.json")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("pilot", "main"), required=True)
    p.add_argument("--out-parent", type=Path, required=True)
    p.add_argument("--input-dir", type=Path, default=ROOT / c.D, help="source of the freezes and pilot reports; anything else = DRYRUN")
    a = p.parse_args()
    real = a.input_dir.resolve() == (ROOT / c.D).resolve()
    files = dict(COMMON)
    if a.kind == "main":
        files.update(MAIN if real else {dst: str((a.input_dir / Path(src).name).resolve()) for dst, src in MAIN.items()})
    for dst in files:
        if "hf-home" in dst or Path(dst).name in ("token", "stored_tokens"):
            raise SystemExit(f"refusing suspicious release path: {dst}")
    man = {"label": c.LABEL, "kind": f"CS795_H123_{a.kind.upper()}_RELEASE",
           "files": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())}, "sources": dict(sorted(files.items()))}
    man = c.with_digest(man)
    out = a.out_parent / f"{'' if real else 'DRYRUN-'}syllabus-h123-{a.kind}-{man['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    c.write_new_json(out / "release-manifest.json", man)
    print(out)


if __name__ == "__main__":
    main()
