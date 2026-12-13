#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Stage the immutable depth-sweep release (exact frozen bytes + manifest) in a NEW local directory
and write a tarball beside it. The directory name carries the manifest digest prefix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402
import freeze  # noqa: E402

sys.path.insert(0, str(c.ROOT / "src"))
from safety_probes.provenance import canonical_hash  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging", type=Path, required=True, help="parent directory for the new release")
    args = parser.parse_args()
    data = freeze.verified(freeze.DESIGN / "data-freeze.json", "DATA_EXTRACTION_FROZEN")
    analysis = freeze.verified(freeze.DESIGN / "analysis-freeze.json", "ANALYSIS_FROZEN_BEFORE_EXTRACTION")
    if analysis["data_freeze_manifest_sha256"] != data["manifest_sha256"]:
        raise ValueError("freezes disagree")
    mapping = dict(freeze.release_map())
    mapping["input/data-freeze.json"] = freeze.DESIGN / "data-freeze.json"
    mapping["input/analysis-freeze.json"] = freeze.DESIGN / "analysis-freeze.json"
    files = {rel: c.sha256_file(p) for rel, p in sorted(mapping.items())}
    for rel, expected in data["release_file_sha256"].items():
        if files[rel] != expected:
            raise ValueError(f"file changed since data freeze: {rel}")
    manifest = {"kind": "CS795_DEPTH_SWEEP_QWEN3_RELEASE", "label": c.LABEL,
                "data_freeze_manifest_sha256": data["manifest_sha256"],
                "analysis_freeze_manifest_sha256": analysis["manifest_sha256"],
                "files": files}
    manifest["manifest_sha256"] = canonical_hash(manifest)
    name = f"depth-sweep-qwen3-{manifest['manifest_sha256'][:12]}"
    target = args.staging / name
    if target.exists():
        raise FileExistsError(target)
    for rel, src in mapping.items():
        dst = target / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if c.sha256_file(dst) != files[rel]:
            raise ValueError(f"copy differs: {rel}")
    (target / "release-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tar_path = args.staging / f"{name}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(target, arcname=name)
    print(json.dumps({"release": name, "manifest_sha256": manifest["manifest_sha256"],
                      "tarball": str(tar_path), "tarball_sha256": c.sha256_file(tar_path), "files": len(files) + 1}))


if __name__ == "__main__":
    main()
