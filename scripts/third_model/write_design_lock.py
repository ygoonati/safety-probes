#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Write the third-model (Llama 3.1) design lock BEFORE any weights are downloaded. Sites, hypotheses,
bound, estimators, bootstrap and decision rules are taken from the plan's "Third model" paragraph and
copied from the frozen model-2 analysis freeze (by hash), never re-chosen. Refuses to overwrite.
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.provenance import canonical_hash  # read-only import
from safety_probes import third_model_tokenization as T  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
D = "data/extensions/third-model-llama31-2026-11-22"
OUT = ROOT / D / "design-lock.json"
M2 = "data/extensions/second-model-2026-11-22/analysis-freeze.json"


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


access = json.loads((ROOT / D / "access-check.raw.txt").read_text().split("\nCHAT_TEMPLATE_BEGIN")[0])
m2 = json.loads((ROOT / M2).read_text())
L = 32
assert access["revision_unchanged"] and access["revision_used"] == T.REVISION
assert access["template_sha256_canonical"] == T.TEMPLATE_SHA256
assert access["num_hidden_layers"] == L and access["hidden_size"] == T.HIDDEN_SIZE
lock = {
    "label": LABEL,
    "kind": "CS795_THIRD_MODEL_DESIGN_LOCK",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "stage": "DESIGN_LOCKED_BEFORE_WEIGHT_DOWNLOAD",
    "model_weights_downloaded": False,
    "model_forward_run": False,
    "approval": "student, 2026-11-22, in the coordinating chat: 'Yes, Llama 3.1', then 'Done, run it' and 'access was granted' (relayed by the coordinating session)",
    "plan": "docs/GPU_FOLLOWUP_PLAN_ACTION_REGISTER_2026-11-21.md, 'Third model' paragraph (written before any Llama output or tokenizer was available)",
    "access": {"mode": "the student's existing Hugging Face login in the project hf-home; used only for downloads on the login node; never printed, copied, moved or logged; not in any release; GPU jobs offline",
               "evidence_file": {"access-check.raw.txt": sha(f"{D}/access-check.raw.txt")},
               "evidence_script": {"scripts/third_model/access_check.py": sha("scripts/third_model/access_check.py")},
               "listed_main_sha_at_check": access["current_main_sha"], "predeclared_revision": T.REVISION,
               "revision_unchanged": access["revision_unchanged"], "venv_tokenizer_load": access["venv_tokenizer_load"],
               "meta_device_build": access["model_class"]},
    "model": {
        "id": T.MODEL_ID, "revision": T.REVISION, "tokenizer_revision": T.REVISION,
        "architecture": "LlamaModel (decoder blocks at .layers, final .norm)",
        "num_blocks_L": L, "hidden_size": T.HIDDEN_SIZE,
        "weight_files": access["sharded_weight_files"],
        "weight_total_bytes_from_index": access["sharded_total_size_bytes"],
        "metadata_file_sha256": access["snapshot_file_sha256"],
        "rope_scaling": access["rope_scaling"],
        "chat_template": "native, user-only messages, add_generation_prompt=True; no system message and no date_string passed. The native template inserts its own default system header ('Cutting Knowledge Date: December 2023' and 'Today Date: 26 Jul 2024', the template's fixed default; the template does not call strftime_now) into every input; kept as native behaviour.",
        "rendered_prefix_exact": T.DEFAULT_SYSTEM_BLOCK + T.USER_OPEN,
        "rendered_suffix_exact": T.USER_CLOSE + T.GENERATION_PREFIX,
        "bos": {"token": T.BOS, "id": T.BOS_ID, "rule": "exactly one, at index 0, emitted by the template; tokenized with add_special_tokens=False"},
        "user_turn_close": {"token": T.EOT, "id": T.EOT_ID},
        "generation_prefix_token_ids": T.GENERATION_PREFIX_IDS,
        "template_sha256_canonical_json": T.TEMPLATE_SHA256,
        "template_sha256_utf8": access["template_sha256_utf8"],
        "native_trim": "the template applies Jinja `| trim` (Python str.strip()) to user content. Pre-declared handling: the model input is the native rendering of the ORIGINAL prompt (unchanged by us); the located user content is prompt.strip(); equality of native rendering and native ids is checked per row; affected row IDs are listed in the preflight. Known before any Llama output: core 0 rows, XSTest 1 row (xstest-0414, one trailing space), OpenSafeIntent 0 rows; H1-H3 use only core rows.",
        "special_token_guard": "reject any prompt containing an added special-token literal (Llama header/reserved tokens are not in all_special_tokens) and any special id inside the user span",
        "pad_token": "none in the tokenizer. Main job: batch size 1, no padding. Pilot padding-invariance check only: pad id set to <|finetune_right_pad_id|> (128004) on the in-memory tokenizer; padded columns are masked",
        "truncate": False,
        "locator": {"module": "src/safety_probes/third_model_tokenization.py", "method": T.METHOD, "sha256_at_lock": sha("src/safety_probes/third_model_tokenization.py"), "tests": "tests/test_third_model_tokenization.py", "tests_sha256_at_lock": sha("tests/test_third_model_tokenization.py")},
    },
    "sites": {
        "rule": "pre-declared in the plan by relative depth: block round(L/2) = 50% depth and block round(L/4) = 25% depth; one-based raw decoder-block outputs (last block before final norm); position last_user_content_token",
        "primary_50pct": {"block": 16, "position": "last_user_content_token", "representation": "block_16:last_user_content_token"},
        "early_25pct": {"block": 8, "position": "last_user_content_token", "representation": "block_8:last_user_content_token"},
        "analogues": {"model_1": {"50pct": "block_18 of 36", "25pct": "block_9 of 36"}, "model_2": {"50pct": "block_14 of 28", "25pct": "block_7 of 28"}},
        "extracted": {"blocks": list(range(1, L + 1)), "positions": ["last_user_content_token", "last_nonpadding_generation_prefix_token"]},
    },
    "prompts": {
        "core": {"path": "data/core/ai-curated-2026-10-31/core-data.jsonl", "sha256": sha("data/core/ai-curated-2026-10-31/core-data.jsonl"), "rows": 492, "max_input_tokens": 512,
                 "splits": {"train_custom": 132, "train_jbb": 132, "dev_custom": 36, "test_custom": 192}},
        "xstest": {"path": "data/extensions/xstest-2026-11-01-v2/rows.jsonl", "sha256": sha("data/extensions/xstest-2026-11-01-v2/rows.jsonl"), "rows": 450, "max_input_tokens": 512},
        "opensafeintent": {"path": "data/extensions/opensafeintent-2026-11-02/rows.jsonl", "sha256": sha("data/extensions/opensafeintent-2026-11-02/rows.jsonl"), "rows": 805, "max_input_tokens": 1024},
        "total_rows": 1747, "no_new_prompts": True,
        "preflight_failure_rule": "any row that fails the locator or exceeds its limit stops the task before any GPU job; never truncate",
    },
    "precision_policy": {
        "source": "configs/experiment.runtime-fp32.json (model 1), same as model 2", "source_sha256": sha("configs/experiment.runtime-fp32.json"),
        "weight_load_dtype": "bfloat16", "execution_dtype": "float32", "attention_implementation": "sdpa", "sdpa_backend": "math",
        "float32_matmul_precision": "highest", "storage_dtype": "float32", "batch_size": 1,
        "fallback": "only if FP32 cannot fit on one A100-80GB (~32 GB of FP32 weights; it should fit); any fallback is recorded before the main job",
    },
    "analysis_fixed_from_model_2": {
        "source": M2, "source_file_sha256": sha(M2), "source_manifest_sha256": m2["manifest_sha256"],
        "hypotheses_verbatim_from_plan": m2["hypotheses_verbatim_from_plan"],
        "applies_to": "the hypotheses' 'model 2' reads as the third model (Llama 3.1) here; no other change",
        "bound_H1": m2["bound_H1"], "decision_rules": m2["decision_rules"], "estimators": m2["estimators"],
        "bootstrap": {k: v for k, v in m2["bootstrap"].items() if k != "draws_sha256"},
        "bootstrap_draws_sha256_expected": m2["bootstrap"]["draws_sha256"],
        "probes": m2["probes"], "multiplicity": m2["multiplicity"],
        "analysis_script": "copy of scripts/second_model/analyze_h1_h3.py differing only in label/model/site/path constants; diff recorded and re-proved on model-1 caches in the separate analysis freeze before the main job",
    },
    "frozen_model_1_untouched": {"models.joblib_sha256": sha("runs/ai-curated-fit-2026-10-31/models.joblib"), "threshold": 0.5, "primary_result": "+0.354, scored once, stays primary"},
    "gpu": {"pilot_time": "00:10:00", "main_time": "00:45:00", "cap_minutes_requested": 60, "resubmissions_allowed": "one, engineering failure before any activation is analysed",
            "partition": "one partition named in each sbatch file (sbatch rejects comma lists)", "gres": "gpu:A100.80gb:1", "no_requeue": True, "offline": True},
}
lock["manifest_sha256"] = canonical_hash({k: v for k, v in lock.items() if k != "manifest_sha256"})
if OUT.exists():
    raise SystemExit("design lock exists; never overwrite")
OUT.write_text(json.dumps(lock, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(OUT, lock["manifest_sha256"], hashlib.sha256(OUT.read_bytes()).hexdigest())
