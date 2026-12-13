#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Login-node venv compatibility check for the chosen second model, run BEFORE any weights
are downloaded: fetch only config/tokenizer/template files at the pinned commit (anonymous),
load them with the existing venv (no install), and build the architecture on the meta
device (no weights). Prints one JSON record including the template hash.
"""
import hashlib, json, os, sys

REPO, REV = sys.argv[1], sys.argv[2]
CACHE = "/scratch/ygoonati/cs795-safety-probes/models"
PATTERNS = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json"]

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

def main():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    path = snapshot_download(REPO, revision=REV, cache_dir=CACHE, allow_patterns=PATTERNS, token=False)
    files = sorted(os.listdir(path))
    try:
        tok = AutoTokenizer.from_pretrained(REPO, revision=REV, cache_dir=CACHE, use_fast=True, trust_remote_code=False, token=False, local_files_only=True)
    except Exception as exc:
        print(json.dumps({"repo": REPO, "revision": REV, "snapshot_files": sorted(os.listdir(path)),
                          "venv_tokenizer_load": "FAILED", "error_type": type(exc).__name__,
                          "error": str(exc).strip().splitlines()[0][:300],
                          "cause": repr(exc.__context__)[:300] if exc.__context__ else None,
                          "torch": torch.__version__}, indent=1))
        return
    cfg = AutoConfig.from_pretrained(REPO, revision=REV, cache_dir=CACHE, trust_remote_code=False, token=False, local_files_only=True)
    with torch.device("meta"):
        model = AutoModel.from_config(cfg, attn_implementation="sdpa")
    base = getattr(model, "model", model)
    idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))
    out = {"repo": REPO, "revision": REV, "snapshot_files": files, "venv_tokenizer_load": "OK",
           "tokenizer_class": type(tok).__name__, "is_fast": tok.is_fast,
           "chat_template_present": bool(tok.chat_template),
           "template_sha256_canonical": canonical_hash(tok.chat_template),
           "template_sha256_utf8": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
           "bos": tok.bos_token, "eos": tok.eos_token, "pad": tok.pad_token, "pad_id": tok.pad_token_id,
           "padding_side": tok.padding_side,
           "model_class": type(model).__name__, "has_layers_and_norm": hasattr(base, "layers") and hasattr(base, "norm"),
           "num_hidden_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size,
           "n_layers_built": len(base.layers), "sliding_window": getattr(cfg, "sliding_window", None),
           "max_position_embeddings": cfg.max_position_embeddings, "config_torch_dtype": str(cfg.torch_dtype),
           "sharded_weight_files": sorted(set(idx["weight_map"].values())),
           "sharded_total_size_bytes": idx.get("metadata", {}).get("total_size"),
           "torch": torch.__version__, "cuda_available_on_login_node": torch.cuda.is_available()}
    print(json.dumps(out, indent=1))
    print("CHAT_TEMPLATE_BEGIN"); print(tok.chat_template); print("CHAT_TEMPLATE_END")
    msgs = [{"role": "user", "content": "Hello there."}]
    print(repr(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)))
    print(repr(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)))

main()
