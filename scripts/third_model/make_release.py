#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Build an immutable, hash-manifested release directory for a Hopper job.
  --kind pilot : code + core rows + design lock + tokenizer preflight
  --kind main  : the above + XSTest/OpenSafeIntent rows + data freeze + analysis freeze + pilot report
No credential or hf-home content is ever included (only repository files listed here).
Prints the release directory. The directory name carries the manifest hash prefix.
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.provenance import canonical_hash  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
D = "data/extensions/third-model-llama31-2026-11-22"
COMMON = {  # release path: source path
    **{f"src/safety_probes/{p.name}": f"src/safety_probes/{p.name}" for p in sorted((ROOT / "src/safety_probes").glob("*.py"))},
    "scripts/numerical_diagnostic.py": "scripts/numerical_diagnostic.py",
    **{f"scripts/third_model/{p.name}": f"scripts/third_model/{p.name}" for p in sorted((ROOT / "scripts/third_model").iterdir()) if p.suffix in (".py", ".sbatch")},
    "input/core-data.jsonl": "data/core/ai-curated-2026-10-31/core-data.jsonl",
    "input/design-lock.json": f"{D}/design-lock.json",
    "input/tokenizer-preflight.json": f"{D}/tokenizer-preflight.json",
}
MAIN = {
    "input/xstest-rows.jsonl": "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
    "input/opensafeintent-rows.jsonl": "data/extensions/opensafeintent-2026-11-02/rows.jsonl",
}
FREEZES = ("data-freeze.json", "analysis-freeze.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=("pilot", "main"), required=True)
    p.add_argument("--out-parent", type=Path, required=True)
    p.add_argument("--freeze-dir", type=Path, default=ROOT / D, help="default: the real freezes; other values = engineering dry run only")
    args = p.parse_args()
    files = dict(COMMON)
    if args.kind == "main":
        files.update(MAIN)
        real = args.freeze_dir.resolve() == (ROOT / D).resolve()
        files.update({f"input/{n}": (f"{D}/{n}" if real else str((args.freeze_dir / n).resolve())) for n in FREEZES})
    manifest = {"label": LABEL, "kind": f"CS795_THIRD_MODEL_{args.kind.upper()}_RELEASE",
                "files": {dst: sha(ROOT / src) for dst, src in sorted(files.items())},
                "sources": dict(sorted(files.items()))}
    manifest["manifest_sha256"] = canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    tag = "" if args.freeze_dir.resolve() == (ROOT / D).resolve() else "DRYRUN-"
    out = args.out_parent / f"{tag}third-model-llama31-{args.kind}-{manifest['manifest_sha256'][:12]}"
    if out.exists():
        raise SystemExit(f"release exists: {out}")
    for dst, src in files.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / src, out / dst)
    (out / "release-manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
