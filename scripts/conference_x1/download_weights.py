#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Login-node download of the two chosen checkpoints at the revisions pinned by choose_models.py, anonymous
(token=False, HF_HOME = an empty directory without a token file). Only safetensors weights and the
config/tokenizer/template files are fetched (no custom code). Every LFS file is checked against the SHA-256 that
the Hub lists for that revision; every resolved blob name is recorded. Prints one JSON record.

  python -I download_weights.py <repo>=<revision> [<repo>=<revision> ...]
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone

CACHE = "/scratch/ygoonati/cs795-safety-probes/models"
PATTERNS = ["*.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
            "chat_template.jinja", "model.safetensors.index.json"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    from huggingface_hub import HfApi, snapshot_download
    if os.path.exists(os.path.join(os.environ.get("HF_HOME", ""), "token")):
        raise SystemExit("HF_HOME must be an empty directory without a token file")
    out = {"label": "EXPLORATORY_POSTHOC_2026-11-29 — X1 weight download (anonymous, pinned revisions)",
           "started_at_utc": datetime.now(timezone.utc).isoformat(), "models": {}}
    for arg in sys.argv[1:]:
        repo, rev = arg.split("=")
        info = HfApi().model_info(repo, revision=rev, token=False, files_metadata=True)
        if info.sha != rev:
            raise SystemExit(f"{repo}: revision differs")
        lfs = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}
        path = snapshot_download(repo, revision=rev, cache_dir=CACHE, allow_patterns=PATTERNS, token=False)
        files = {}
        for name in sorted(os.listdir(path)):
            real = os.path.realpath(os.path.join(path, name))
            rec = {"blob": os.path.basename(real), "bytes": os.path.getsize(real)}
            if name in lfs:
                digest = sha256(real)
                if digest != lfs[name] or rec["blob"] != digest:
                    raise SystemExit(f"{repo}/{name}: SHA-256 differs from the Hub listing")
                rec["sha256"] = digest
            files[name] = rec
        out["models"][repo] = {"revision": rev, "snapshot_path": path, "files": files,
                               "lfs_files_verified": sorted(n for n in files if n in lfs)}
    out["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
