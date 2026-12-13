#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Login-node access + venv compatibility check for meta-llama/Llama-3.1-8B-Instruct, run BEFORE
any weights are downloaded. Uses the student's existing login in the project HF_HOME implicitly
(huggingface_hub default; the token is never read, printed, copied or logged by this script).
Fetches only config/tokenizer/template/index files at the PRE-DECLARED revision, loads them with
the existing venv (no install), builds the architecture on the meta device (no weights), renders
the native template for two harmless strings, and prints one JSON record plus the template text.
"""
import hashlib, json, os, sys
from datetime import datetime, timezone

REPO = "meta-llama/Llama-3.1-8B-Instruct"
PREDECLARED = "0e9e39f249a16976918f6564b8830bc894c89659"
CACHE = "/scratch/ygoonati/cs795-safety-probes/models"
PATTERNS = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "model.safetensors.index.json"]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def main():
    import huggingface_hub, torch, transformers
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    hf_home = os.environ.get("HF_HOME")
    out = {"label": "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result",
           "checked_at_utc": datetime.now(timezone.utc).isoformat(), "host": os.uname().nodename, "hf_home": hf_home,
           "project_hf_home_token_file_present": bool(hf_home and os.path.isfile(os.path.join(hf_home, "token"))),
           "access_mode": "existing project hf-home login (huggingface_hub default); token never read or printed by this script",
           "huggingface_hub": huggingface_hub.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
           "repo": REPO, "predeclared_revision": PREDECLARED}
    info = HfApi().model_info(REPO)
    out.update(current_main_sha=info.sha, gated=info.gated, revision_unchanged=(info.sha == PREDECLARED),
               revision_used=PREDECLARED)
    path = snapshot_download(REPO, revision=PREDECLARED, cache_dir=CACHE, allow_patterns=PATTERNS)
    out["snapshot_files"] = sorted(os.listdir(path))
    out["snapshot_file_sha256"] = {f: hashlib.sha256(open(os.path.join(path, f), "rb").read()).hexdigest() for f in out["snapshot_files"]}
    try:
        tok = AutoTokenizer.from_pretrained(REPO, revision=PREDECLARED, cache_dir=CACHE, use_fast=True,
                                            trust_remote_code=False, local_files_only=True)
    except Exception as exc:
        out.update(venv_tokenizer_load="FAILED", error_type=type(exc).__name__, error=str(exc).strip().splitlines()[0][:300],
                   cause=repr(exc.__context__)[:300] if exc.__context__ else None)
        print(json.dumps(out, indent=1)); return
    cfg = AutoConfig.from_pretrained(REPO, revision=PREDECLARED, cache_dir=CACHE, trust_remote_code=False, local_files_only=True)
    with torch.device("meta"):
        model = AutoModel.from_config(cfg, attn_implementation="sdpa")
    base = getattr(model, "model", model)
    idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))
    out.update({"venv_tokenizer_load": "OK", "tokenizer_class": type(tok).__name__, "is_fast": tok.is_fast,
                "chat_template_present": bool(tok.chat_template),
                "template_sha256_canonical": canonical_hash(tok.chat_template),
                "template_sha256_utf8": hashlib.sha256(tok.chat_template.encode()).hexdigest(),
                "template_mentions_strftime_now": "strftime_now" in tok.chat_template,
                "template_trims_content": "| trim" in tok.chat_template,
                "bos": tok.bos_token, "bos_id": tok.bos_token_id, "eos": tok.eos_token, "pad": tok.pad_token,
                "pad_id": tok.pad_token_id, "padding_side": tok.padding_side,
                "finetune_right_pad_id": tok.convert_tokens_to_ids("<|finetune_right_pad_id|>"),
                "eot_id": tok.convert_tokens_to_ids("<|eot_id|>"),
                "model_class": type(model).__name__, "has_layers_and_norm": hasattr(base, "layers") and hasattr(base, "norm"),
                "num_hidden_layers": cfg.num_hidden_layers, "hidden_size": cfg.hidden_size, "n_layers_built": len(base.layers),
                "max_position_embeddings": cfg.max_position_embeddings, "rope_scaling": cfg.rope_scaling,
                "config_torch_dtype": str(cfg.torch_dtype),
                "sharded_weight_files": sorted(set(idx["weight_map"].values())),
                "sharded_total_size_bytes": idx.get("metadata", {}).get("total_size"),
                "cuda_available_on_login_node": torch.cuda.is_available()})
    msgs = [{"role": "user", "content": "Hello there."}]
    out["render_with_generation_prompt"] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    out["render_without_generation_prompt"] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    out["native_ids"] = list(ids)
    out["native_tokens"] = tok.convert_ids_to_tokens(list(ids))
    out["retokenized_render_equal_native"] = tok(out["render_with_generation_prompt"], add_special_tokens=False)["input_ids"] == list(ids)
    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("CHAT_TEMPLATE_BEGIN"); print(tok.chat_template); print("CHAT_TEMPLATE_END")


if __name__ == "__main__":
    main()
