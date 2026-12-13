#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result.

Login-node check of the fixed X6 model-choice rule (docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, "X6"): the FIRST model,
in the fixed order, that (i) is not gated, (ii) loads in the existing cluster environment without any install,
(iii) has a chat template with a user turn, and (iv) fits one A100 80GB in float32. Same checks as
scripts/conference_x1/choose_models.py for (i)-(iii), plus (iv):
  (i)   HfApi().model_info(repo, token=False). A gated repo, or one that needs a token, fails.
  (ii)  config/tokenizer/template/index files ONLY (no weights) fetched at the commit returned by model_info (pinned here),
        token=False; fast tokenizer and config load with trust_remote_code=False; the installed transformers maps the
        config to a causal-LM class; the architecture builds on the meta device (no weights, no memory) and exposes
        .model.layers and .model.norm. The real test of (ii) is the job itself (no pilot).
  (iii) the tokenizer has a chat template; rendering one user message places the content exactly once.
  (iv)  float32 parameter bytes (exact count from the meta-device build x 4) at most 70 GiB, leaving at least ~9 GiB of an
        A100 80GB (79.2 GiB usable) for activations; 70 GiB is the peak-memory ceiling the X1 pilot gate used.
Stops at the first candidate that passes; later candidates are recorded as not evaluated.
Run with HF_HOME = an EMPTY directory (no token file) and HF_HUB_DISABLE_IMPLICIT_TOKEN=1. Prints one JSON record.
"""
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone

CANDIDATES = ("Qwen/Qwen2.5-14B-Instruct", "microsoft/phi-4", "Qwen/Qwen3-14B")
CACHE = "/scratch/ygoonati/cs795-safety-probes/models"
PATTERNS = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "chat_template.jinja", "chat_template.json", "added_tokens.json", "tokenizer.model", "vocab.json", "merges.txt",
            "model.safetensors.index.json"]
FP32_CEILING_GIB = 70.0
A100_80GB_USABLE_GIB = 79.25


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def check(repo):
    rec = {"repo": repo}
    from huggingface_hub import HfApi, snapshot_download
    try:
        info = HfApi().model_info(repo, token=False, files_metadata=True)
    except Exception as exc:
        rec.update(gated=True, criterion_failed="i_not_gated", error_type=type(exc).__name__, error=str(exc).splitlines()[0][:300])
        return rec
    rec.update(gated=info.gated, revision=info.sha, last_modified=str(info.last_modified),
               license=(info.card_data or {}).get("license") if info.card_data else None)
    if info.gated not in (False, None):
        rec["criterion_failed"] = "i_not_gated"
        return rec
    sib = {s.rfilename: s.size for s in info.siblings}
    rec["weight_files"] = {k: v for k, v in sorted(sib.items()) if k.endswith(".safetensors")}
    rec["weight_bytes_total"] = sum(rec["weight_files"].values()) if all(v is not None for v in rec["weight_files"].values()) else None
    rec["has_custom_code_files"] = sorted(k for k in sib if k.endswith(".py"))
    try:
        path = snapshot_download(repo, revision=info.sha, cache_dir=CACHE, allow_patterns=PATTERNS, token=False)
        rec["snapshot_files"] = sorted(os.listdir(path))
        rec["snapshot_file_sha256"] = {f: hashlib.sha256(open(os.path.join(path, f), "rb").read()).hexdigest()
                                       for f in rec["snapshot_files"]}
    except Exception as exc:
        rec.update(criterion_failed="i_not_gated_or_download", error_type=type(exc).__name__, error=str(exc).splitlines()[0][:300])
        return rec
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    try:
        cfg = AutoConfig.from_pretrained(repo, revision=info.sha, cache_dir=CACHE, trust_remote_code=False, token=False,
                                         local_files_only=True)
        rec.update(config_class=type(cfg).__name__, model_type=cfg.model_type, config_auto_map=getattr(cfg, "auto_map", None),
                   causal_lm_class=MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)].__name__)
        tok = AutoTokenizer.from_pretrained(repo, revision=info.sha, cache_dir=CACHE, use_fast=True, trust_remote_code=False,
                                            token=False, local_files_only=True)
        rec.update(tokenizer_class=type(tok).__name__, is_fast=tok.is_fast)
        if tok.is_fast is not True:
            raise ValueError("no fast tokenizer")
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        base = model.model
        n_params = sum(p.numel() for p in model.parameters())
        rec.update(model_class=type(model).__name__, has_layers_and_norm=hasattr(base, "layers") and hasattr(base, "norm"),
                   num_hidden_layers=cfg.num_hidden_layers, hidden_size=cfg.hidden_size, n_layers_built=len(base.layers),
                   intermediate_size=getattr(cfg, "intermediate_size", None), vocab_size=getattr(cfg, "vocab_size", None),
                   num_attention_heads=getattr(cfg, "num_attention_heads", None),
                   num_key_value_heads=getattr(cfg, "num_key_value_heads", None),
                   tie_word_embeddings=getattr(cfg, "tie_word_embeddings", None),
                   config_torch_dtype=str(getattr(cfg, "torch_dtype", None)),
                   max_position_embeddings=getattr(cfg, "max_position_embeddings", None),
                   sliding_window=getattr(cfg, "sliding_window", None), use_sliding_window=getattr(cfg, "use_sliding_window", None),
                   n_parameters=int(n_params))
        if not rec["has_layers_and_norm"] or len(base.layers) != cfg.num_hidden_layers:
            raise ValueError("expected a decoder with .model.layers and .model.norm")
    except Exception as exc:
        rec.update(criterion_failed="ii_loads_without_install", error_type=type(exc).__name__,
                   error=str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "", trace=traceback.format_exc()[-800:])
        return rec
    template = getattr(tok, "chat_template", None)
    rec["chat_template_present"] = bool(template)
    if not template:
        rec["criterion_failed"] = "iii_chat_template_with_user_turn"
        return rec
    rec.update(template_sha256_canonical=canonical_hash(template), template_mentions_strftime_now="strftime_now" in template,
               template_trims_content="trim" in template, template_mentions_date="date" in template.lower())
    marker = "XONEMARKERX"
    try:
        with_gen = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True)
        without = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=False)
    except Exception as exc:
        rec.update(criterion_failed="iii_chat_template_with_user_turn", error_type=type(exc).__name__, error=str(exc)[:300])
        return rec
    rec.update(render_marker_with_generation_prompt=with_gen, render_marker_without_generation_prompt=without,
               marker_count=with_gen.count(marker), distinct_generation_prefix=with_gen.startswith(without) and with_gen != without)
    if with_gen.count(marker) != 1:
        rec["criterion_failed"] = "iii_chat_template_with_user_turn"
        return rec
    fp32_gib = rec["n_parameters"] * 4 / 2 ** 30
    rec["fit_float32"] = {"parameter_bytes_float32_gib": fp32_gib, "ceiling_gib": FP32_CEILING_GIB,
                          "a100_80gb_usable_gib": A100_80GB_USABLE_GIB, "headroom_gib": A100_80GB_USABLE_GIB - fp32_gib,
                          "fits": fp32_gib <= FP32_CEILING_GIB}
    if not rec["fit_float32"]["fits"]:
        rec["criterion_failed"] = "iv_fits_one_a100_80gb_in_float32"
        return rec
    rec["passes_login_node_checks"] = True
    rec["chat_template"] = template
    return rec


def main():
    import huggingface_hub
    import tokenizers
    import torch
    import transformers
    if os.path.exists(os.path.join(os.environ.get("HF_HOME", ""), "token")):
        raise SystemExit("HF_HOME must be an empty directory without a token file")
    if os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") != "1":
        raise SystemExit("HF_HUB_DISABLE_IMPLICIT_TOKEN=1 is required")
    out = {"label": "EXPLORATORY_POSTHOC_2026-12-01 — X6 model-choice rule, login-node checks (no weights loaded)",
           "checked_at_utc": datetime.now(timezone.utc).isoformat(), "host": os.uname().nodename,
           "software": {"transformers": transformers.__version__, "torch": torch.__version__, "tokenizers": tokenizers.__version__,
                        "huggingface_hub": huggingface_hub.__version__, "python": sys.version.split()[0]},
           "rule": "the first model in order that is not gated, loads in the existing cluster environment without any install, "
                   "has a chat template with a user turn, and fits one A100 80GB in float32",
           "fit_rule_operationalised": f"float32 parameter bytes <= {FP32_CEILING_GIB} GiB (AI assistant's operationalisation)",
           "candidates_in_order": list(CANDIDATES), "records": [], "chosen": None, "not_evaluated": []}
    for repo in CANDIDATES:
        if out["chosen"]:
            out["not_evaluated"].append(repo)
            continue
        rec = check(repo)
        out["records"].append(rec)
        if rec.get("passes_login_node_checks"):
            out["chosen"] = repo
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
