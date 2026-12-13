#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X12: build the immutable, hash-manifested main release (one for all six models).
Adapted from scripts/conference_x7/make_release.py (only names changed).

Contents: src/safety_probes/*.py, scripts/numerical_diagnostic.py, scripts/conference_p2x2/*.py, scripts/conference_x1/*.py
and scripts/conference_x6/*.py (byte-for-byte copies of the released extraction code), scripts/conference_x12/* (.py and
.sbatch), and input/: requests.jsonl, inputs-summary.json, design-lock.json, tokenizer-preflight.json,
ref-vectors-<model>.npz (six), weights-identity-{p2x2,x1,x6}.json. No credential, no hf-home content, no reply file,
and (unlike X5) no core-data.jsonl, which no job code reads.

  make_release.py --out-parent DIR
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x12_common as c  # noqa: E402

ROOT = c.ROOT


def code_files():
    files = {f"src/safety_probes/{p.name}": f"src/safety_probes/{p.name}" for p in sorted((ROOT / "src/safety_probes").glob("*.py"))}
    files["scripts/numerical_diagnostic.py"] = "scripts/numerical_diagnostic.py"
    for track in ("conference_p2x2", "conference_x1", "conference_x6", "conference_x12"):
        for p in sorted((ROOT / "scripts" / track).iterdir()):
            if p.suffix in (".py", ".sbatch"):
                files[f"scripts/{track}/{p.name}"] = f"scripts/{track}/{p.name}"
    return files


def all_files():
    files = code_files()
    files.update({f"input/{n}": f"{c.D}/{n}" for n in ("requests.jsonl", "inputs-summary.json", "design-lock.json", "tokenizer-preflight.json")})
    files.update({f"input/ref-vectors-{m}.npz": f"{c.D}/ref-vectors-{m}.npz" for m in c.MODEL_ORDER})
    files.update({f"input/weights-identity-{t}.json": p for t, p in c.WEIGHTS_IDENTITY.items()})
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-parent", type=Path, required=True)
    a = p.parse_args()
    files = all_files()
    for dst in files:
        if "hf-home" in dst or Path(dst).name in ("token", "stored_tokens") or "replies" in dst or "DO-NOT-PRINT" in dst:
            raise SystemExit(f"refusing suspicious release path: {dst}")
    man = c.with_digest({"label": c.LABEL, "kind": "CS795_X12_MAIN_RELEASE",
                         "files": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())}, "sources": dict(sorted(files.items()))})
    out = a.out_parent / f"conference-x12-main-{man['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    c.write_new_json(out / "release-manifest.json", man)
    print(out)


if __name__ == "__main__":
    main()
