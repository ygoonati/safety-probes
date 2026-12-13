#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Login-node check of the fixed X1 model-choice rule (docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, "X1"):
take the first two candidates, in the fixed order, that (i) are not gated, (ii) load in the existing
cluster Python environment without any install, (iii) have a chat template with a user turn.

For each candidate in order, until two have passed:
  (i)   HfApi().model_info(repo, token=False). A gated repo, or one that needs a token, is skipped.
  (ii)  cheap first check: the config/tokenizer/template/index files ONLY (no weights) are fetched at
        the commit returned by model_info (pinned here), with token=False; the fast tokenizer and the config
        load with trust_remote_code=False; the installed transformers maps the config class to a
        causal-LM class; the architecture builds on the meta device (no weights) and exposes
        .model.layers and .model.norm. The real test of (ii) is the pilot job.
  (iii) the tokenizer has a chat template, and rendering one user message places the content exactly once.
No activation exists at this point. Run with HF_HOME pointing to an EMPTY directory (no token file) and
HF_HUB_DISABLE_IMPLICIT_TOKEN=1. Prints one JSON record (no prompt text: only fixed harmless strings).
"""
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone

CANDIDATES = ("microsoft/Phi-4-mini-instruct", "ibm-granite/granite-3.3-8b-instruct", "HuggingFaceH4/zephyr-7b-beta",
              "microsoft/Phi-3.5-mini-instruct", "tiiuae/Falcon3-7B-Instruct")
SLUGS = {"microsoft/Phi-4-mini-instruct": "phi4mini", "ibm-granite/granite-3.3-8b-instruct": "granite33",
         "HuggingFaceH4/zephyr-7b-beta": "zephyr7b", "microsoft/Phi-3.5-mini-instruct": "phi35mini",
         "tiiuae/Falcon3-7B-Instruct": "falcon3"}
CACHE = "/scratch/ygoonati/cs795-safety-probes/models"
PATTERNS = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
            "chat_template.jinja", "chat_template.json", "added_tokens.json", "tokenizer.model", "vocab.json", "merges.txt",
            "model.safetensors.index.json"]


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def check(repo):
    rec = {"repo": repo, "slug": SLUGS[repo]}
    from huggingface_hub import HfApi, snapshot_download
    try:
        info = HfApi().model_info(repo, token=False, files_metadata=True)
    except Exception as exc:  # 401/403/GatedRepoError: needs a token -> counts as gated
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
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    try:
        cfg = AutoConfig.from_pretrained(repo, revision=info.sha, cache_dir=CACHE, trust_remote_code=False, token=False,
                                         local_files_only=True)
        rec["config_class"] = type(cfg).__name__
        rec["model_type"] = cfg.model_type
        rec["config_auto_map"] = getattr(cfg, "auto_map", None)
        rec["causal_lm_class"] = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)].__name__
        tok = AutoTokenizer.from_pretrained(repo, revision=info.sha, cache_dir=CACHE, use_fast=True, trust_remote_code=False,
                                            token=False, local_files_only=True)
        rec.update(tokenizer_class=type(tok).__name__, is_fast=tok.is_fast)
        if tok.is_fast is not True:
            raise ValueError("no fast tokenizer")
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        base = model.model
        rec.update(model_class=type(model).__name__, has_layers_and_norm=hasattr(base, "layers") and hasattr(base, "norm"),
                   num_hidden_layers=cfg.num_hidden_layers, hidden_size=cfg.hidden_size, n_layers_built=len(base.layers),
                   config_torch_dtype=str(getattr(cfg, "torch_dtype", None)),
                   max_position_embeddings=getattr(cfg, "max_position_embeddings", None),
                   sliding_window=getattr(cfg, "sliding_window", None))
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
    rec["passes_login_node_checks"] = True
    rec["chat_template"] = template
    return rec


def main():
    import huggingface_hub
    import torch
    import transformers
    if os.path.exists(os.path.join(os.environ.get("HF_HOME", ""), "token")):
        raise SystemExit("HF_HOME must be an empty directory without a token file")
    out = {"label": "EXPLORATORY_POSTHOC_2026-11-29 — X1 model-choice rule, login-node checks",
           "checked_at_utc": datetime.now(timezone.utc).isoformat(), "host": os.uname().nodename,
           "software": {"transformers": transformers.__version__, "torch": torch.__version__,
                        "huggingface_hub": huggingface_hub.__version__, "python": sys.version.split()[0]},
           "rule": "first two in order that are not gated, load without install, have a chat template with a user turn",
           "candidates_in_order": list(CANDIDATES), "records": [], "chosen": [], "not_evaluated": []}
    for repo in CANDIDATES:
        if len(out["chosen"]) == 2:
            out["not_evaluated"].append(repo)
            continue
        rec = check(repo)
        out["records"].append(rec)
        if rec.get("passes_login_node_checks"):
            out["chosen"].append(repo)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
