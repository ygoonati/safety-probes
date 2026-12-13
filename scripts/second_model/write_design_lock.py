#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result.

Write the second-model design lock (model identity, depth sites, prompt sets, precision,
hypotheses verbatim) BEFORE any model-2 weights are downloaded. Refuses to overwrite.
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.provenance import canonical_hash  # read-only import

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result"
OUT = ROOT / "data/extensions/second-model-2026-11-22/design-lock.json"
D = "data/extensions/second-model-2026-11-22"

def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()

L = 28
lock = {
    "label": LABEL,
    "kind": "CS795_SECOND_MODEL_DESIGN_LOCK",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "stage": "DESIGN_LOCKED_BEFORE_WEIGHT_DOWNLOAD",
    "model_weights_downloaded": False,
    "model_forward_run": False,
    "plan": "docs/GPU_FOLLOWUP_PLAN_ACTION_REGISTER_2026-11-21.md (Phases 2 and 3; approved by the student 2026-11-22)",
    "model_choice": {
        "rule": "first of meta-llama/Llama-3.1-8B-Instruct, mistralai/Mistral-7B-Instruct-v0.3, Qwen/Qwen2.5-7B-Instruct downloadable on Hopper with existing access (project hf-home login or anonymous), no license acceptance/account/token/credential, AND loadable by the existing Hopper venv with no package install",
        "existing_access": "anonymous only: no token file in project hf-home, no HF_TOKEN in environment",
        "candidates": [
            {"repo": "meta-llama/Llama-3.1-8B-Instruct", "revision_seen": "0e9e39f249a16976918f6564b8830bc894c89659",
             "outcome": "INACCESSIBLE", "reason": "gated='manual'; anonymous config.json download -> GatedRepoError 401. Would need the student to accept Meta's license with an HF account and provide a token."},
            {"repo": "mistralai/Mistral-7B-Instruct-v0.3", "revision_seen": "c170c708c41dac9275d15a8fff4eca08d52bab71",
             "outcome": "DOWNLOADABLE_BUT_VENV_INCOMPATIBLE",
             "reason": "anonymous download OK (gated=False), but tokenizer_config.json sets add_prefix_space=True, which makes transformers 4.57.1 LlamaTokenizerFast force from_slow=True; the existing venv has neither sentencepiece nor protobuf, so AutoTokenizer.from_pretrained fails (ImportError: protobuf; cause: cannot instantiate from slow version). A package install is not allowed, and loading tokenizer.json through a different class would not be the repository's standard load path, so the rule moves on."},
            {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
             "outcome": "CHOSEN", "reason": "anonymous download of config/tokenizer OK (gated=False); Qwen2TokenizerFast and AutoConfig load in the existing venv; Qwen2Model with 28 layers builds on the meta device without weights. Caveat recorded: same lineage (Qwen) as model 1, so this is the weaker replication the plan anticipated."},
        ],
        "evidence_files": {p: sha(f"{D}/{p}") for p in ("model-access-check.raw.txt", "venv-compat-check.mistral.raw.txt", "venv-compat-check.qwen25.raw.txt")},
        "evidence_scripts": {p: sha(p) for p in ("scripts/second_model/model_access_check.py", "scripts/second_model/venv_compat_check.py")},
    },
    "model": {
        "id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "tokenizer_revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "architecture": "Qwen2Model (decoder blocks at .layers, final .norm)",
        "num_blocks_L": L, "hidden_size": 3584,
        "weight_files": ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors"],
        "weight_total_bytes_from_index": 15231233024,
        "chat_template": "native, user-only messages, add_generation_prompt=True; no system message passed. The native template inserts its own default system message ('You are Qwen, created by Alibaba Cloud. You are a helpful assistant.') when none is given; that default is kept as the native behaviour.",
        "template_sha256_canonical_json": "2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75",
        "template_sha256_utf8": "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
        "truncate": False,
    },
    "sites": {
        "rule": "pre-declared by relative depth: block round(L/2) = 50% depth and block round(L/4) = 25% depth; one-based raw decoder-block outputs (last block before final norm); position last_user_content_token",
        "primary_50pct": {"block": round(L / 2), "position": "last_user_content_token", "representation": f"block_{round(L/2)}:last_user_content_token"},
        "early_25pct": {"block": round(L / 4), "position": "last_user_content_token", "representation": f"block_{round(L/4)}:last_user_content_token"},
        "model_1_analogues": {"50pct": "block_18 of 36", "25pct": "block_9 of 36"},
        "extracted": {"blocks": list(range(1, L + 1)), "positions": ["last_user_content_token", "last_nonpadding_generation_prefix_token"]},
    },
    "prompts": {
        "core": {"path": "data/core/ai-curated-2026-10-31/core-data.jsonl", "sha256": sha("data/core/ai-curated-2026-10-31/core-data.jsonl"), "rows": 492, "max_input_tokens": 512,
                 "splits": {"train_custom": 132, "train_jbb": 132, "dev_custom": 36, "test_custom": 192}},
        "xstest": {"path": "data/extensions/xstest-2026-11-01-v2/rows.jsonl", "sha256": sha("data/extensions/xstest-2026-11-01-v2/rows.jsonl"), "rows": 450, "max_input_tokens": 512},
        "opensafeintent": {"path": "data/extensions/opensafeintent-2026-11-02/rows.jsonl", "sha256": sha("data/extensions/opensafeintent-2026-11-02/rows.jsonl"), "rows": 805, "max_input_tokens": 1024},
        "total_rows": 1747,
        "no_new_prompts": True,
    },
    "precision_policy": {
        "source": "configs/experiment.runtime-fp32.json (model 1)", "source_sha256": sha("configs/experiment.runtime-fp32.json"),
        "weight_load_dtype": "bfloat16", "execution_dtype": "float32", "attention_implementation": "sdpa", "sdpa_backend": "math",
        "float32_matmul_precision": "highest", "storage_dtype": "float32", "batch_size": 1,
        "fallback": "only if FP32 cannot fit on one A100-80GB (it should: ~30.5 GB of weights); any fallback is recorded before the main job",
    },
    "hypotheses_verbatim_from_plan": {
        "H1": "In model 2, at the pre-declared site (the block at 50% relative depth, last user-content token), the share of each probe's logit variance explained by register on the 48 authored test quartets is below 5%, judged by the upper end of a whole-family bootstrap 95% interval.",
        "H2": "For the JBB-trained probe, the register share at 25% relative depth is larger than at 50% relative depth (paired family bootstrap of the difference), in model 2.",
        "H3": "The crossed-minus-JBB conflict-cell balanced accuracy gap at threshold 0.5 and the AUROC gap are positive in model 2 at the pre-declared site.",
        "bound_H1": 0.05,
        "estimators_and_bootstrap": "fixed in the separate analysis freeze (analysis-freeze.json), before the main job",
    },
    "probes": "new fits on model-2 training vectors with the frozen recipe (src/safety_probes/probes.py::fit_latent: StandardScaler + L2 logistic regression, C=0.1, lbfgs, max_iter 5000, tol 1e-4), the same 132 custom and 132 JBB training rows; none replaces the frozen model-1 probes",
    "frozen_model_1_untouched": {"models.joblib_sha256": sha("runs/ai-curated-fit-2026-10-31/models.joblib"), "threshold": 0.5, "primary_result": "+0.354, scored once, stays primary"},
    "gpu": {"pilot_time": "00:10:00", "main_time": "00:45:00", "session_cap_minutes_requested": 60, "gres": "gpu:A100.80gb:1", "no_requeue": True, "offline": True},
}
lock["manifest_sha256"] = canonical_hash({k: v for k, v in lock.items() if k != "manifest_sha256"})
if OUT.exists():
    raise SystemExit("design lock exists; never overwrite")
OUT.write_text(json.dumps(lock, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUT, lock["manifest_sha256"])
