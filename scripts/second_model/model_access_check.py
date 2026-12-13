#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Apply the fixed second-model choice rule on the Hopper login node: for each candidate,
in order, ask the Hub anonymously (token=False; the project hf-home holds no token) for
the current commit and try to fetch config.json at that commit into a throwaway
directory. No weights, no license acceptance, no credential. Prints one JSON record.
"""
import json, os, sys, tempfile, traceback
from datetime import datetime, timezone

CANDIDATES = ["meta-llama/Llama-3.1-8B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen2.5-7B-Instruct"]

def main():
    from huggingface_hub import HfApi, hf_hub_download
    import huggingface_hub, transformers
    hf_home = os.environ.get("HF_HOME")
    out = {"label": "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result",
           "checked_at_utc": datetime.now(timezone.utc).isoformat(), "host": os.uname().nodename,
           "hf_home": hf_home, "project_hf_home_token_file_present": bool(hf_home and os.path.isfile(os.path.join(hf_home, "token"))),
           "hf_token_env_present": bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")),
           "access_mode": "anonymous (token=False)", "huggingface_hub": huggingface_hub.__version__,
           "transformers": transformers.__version__, "candidates": []}
    api = HfApi(token=False)
    chosen = None
    for repo in CANDIDATES:
        rec = {"repo": repo}
        try:
            info = api.model_info(repo, token=False)
            rec.update(sha=info.sha, gated=info.gated, private=info.private)
        except Exception as exc:
            rec.update(model_info_error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
        if chosen is None and rec.get("sha"):
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    path = hf_hub_download(repo, "config.json", revision=rec["sha"], cache_dir=tmp, token=False)
                    cfg = json.load(open(path))
                    rec.update(config_download="OK", model_type=cfg.get("model_type"),
                               num_hidden_layers=cfg.get("num_hidden_layers"), hidden_size=cfg.get("hidden_size"),
                               architectures=cfg.get("architectures"), torch_dtype=cfg.get("torch_dtype"))
                    from transformers import AutoConfig
                    AutoConfig.from_pretrained(repo, revision=rec["sha"], cache_dir=tmp, token=False, trust_remote_code=False)
                    rec["transformers_autoconfig"] = "OK"
                    files = [s.rfilename for s in (api.model_info(repo, revision=rec["sha"], files_metadata=True, token=False).siblings or [])]
                    rec["safetensors_files"] = sorted(f for f in files if f.endswith(".safetensors"))
                except Exception as exc:
                    rec.update(config_download="FAILED", error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}")
            if rec.get("transformers_autoconfig") == "OK":
                chosen = repo
        elif chosen is not None:
            rec["note"] = "not tried for download: an earlier candidate qualified"
        out["candidates"].append(rec)
    out["first_accessible"] = chosen
    print(json.dumps(out, indent=1, default=str))

if __name__ == "__main__":
    main()
