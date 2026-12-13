#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6: build the immutable, hash-manifested main release (one model).

Contents: src/safety_probes/*.py, scripts/conference_x1/features.py (byte-for-byte copy of the released X1 extraction
code), scripts/conference_x6/* (.py and .sbatch), and input/: requests.jsonl, inputs-summary.json, design-lock.json,
tokenizer-preflight.json, weights-identity.json. No credential, no hf-home content, no reply file.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_common as c  # noqa: E402

ROOT = c.ROOT


def code_files():
    files = {f"src/safety_probes/{p.name}": f"src/safety_probes/{p.name}" for p in sorted((ROOT / "src/safety_probes").glob("*.py"))}
    files["scripts/conference_x1/features.py"] = "scripts/conference_x1/features.py"
    for p in sorted((ROOT / "scripts/conference_x6").iterdir()):
        if p.suffix in (".py", ".sbatch"):
            files[f"scripts/conference_x6/{p.name}"] = f"scripts/conference_x6/{p.name}"
    return files


def all_files():
    files = code_files()
    files.update({f"input/{n}": f"{c.D}/{n}" for n in ("requests.jsonl", "inputs-summary.json", "design-lock.json",
                                                       "tokenizer-preflight.json", "weights-identity.json")})
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-parent", type=Path, required=True)
    a = p.parse_args()
    files = all_files()
    for dst in files:
        if "hf-home" in dst or Path(dst).name in ("token", "stored_tokens") or "replies" in dst or "DO-NOT-PRINT" in dst:
            raise SystemExit(f"refusing suspicious release path: {dst}")
    man = c.with_digest({"label": c.LABEL, "kind": "CS795_X6_MAIN_RELEASE",
                         "files": {dst: c.sha(ROOT / src) for dst, src in sorted(files.items())}, "sources": dict(sorted(files.items()))})
    out = a.out_parent / f"conference-x6-main-{man['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    c.write_new_json(out / "release-manifest.json", man)
    print(out)


if __name__ == "__main__":
    main()
