"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Verify a release directory against its manifest (every file hash, no extra files, manifest digest)."""
import hashlib, json
from pathlib import Path


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_manifest(root, expected_kind):
    root = Path(root)
    manifest = json.loads((root / "release-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != expected_kind:
        raise ValueError("wrong release kind")
    if manifest["manifest_sha256"] != canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"}):
        raise ValueError("release manifest digest differs")
    for name, digest in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"release file differs: {name}")
    present = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    extra = present - set(manifest["files"]) - {"release-manifest.json"}
    if extra:
        raise ValueError(f"unmanifested files in release: {sorted(extra)}")
    return manifest
