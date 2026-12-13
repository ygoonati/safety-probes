"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result.

Shared constants and helpers for scripts/conference_x6 (standard library only at module level; no torch import).
Plan: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X6: one model above 8B parameters" (choice rule, run, gate,
analysis, predictions PU1-PU6, GPU limit). Pattern: scripts/conference_x5 (job, release, lock) and scripts/conference_x1
(new-model choice, anonymous download, fixed-framing locator). Prompt text is never printed or logged.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; "
         "does not replace any frozen result")
D = os.environ.get("CS795_X6_DRYRUN_DIR") or "data/extensions/conference-x6-2026-12-01"  # env: engineering tests only
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
P2_REQUESTS = "data/extensions/conference-p2x2-2026-11-29/requests.jsonl"
X4_REQUESTS = "data/extensions/conference-x4-2026-11-30/requests.jsonl"
X5_REQUESTS = "data/extensions/conference-x5-2026-12-01/requests.jsonl"
KEPT_PAIRS = "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl"
KEPT_REWRITES = "data/extensions/independent-rewrites-2026-12-01/kept-rewrites.jsonl"
PREFLIGHTS_EARLIER = {"authored": "data/extensions/conference-p2x2-2026-11-29/tokenizer-preflight.json",
                      "independent": "data/extensions/conference-x4-2026-11-30/tokenizer-preflight.json",
                      "rewrites": "data/extensions/conference-x5-2026-12-01/tokenizer-preflight.json"}
ANALYSIS_SCRIPT = "scripts/exploratory_1129/x6_larger_model.py"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"

SETS = ("authored", "independent", "rewrites")
N_SET = {"authored": 324, "independent": 132, "rewrites": 64}
N_ROWS = 520
N_REPEAT = 8  # the first 8 rows are computed again at the end of the job (gate: bit-identical)
MAX_TOKENS = 512
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")

# Chosen by the fixed rule (scripts/conference_x6/choose_model.py; record model-choice-login-node.json), before any
# activation of this model existed. Identity values below are copied from that record and the download record.
QWEN_SYSTEM = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
MODEL_KEY = "qwen25_14b"
MODELS = {
    "qwen25_14b": {
        "id": "Qwen/Qwen2.5-14B-Instruct", "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "num_blocks": 48, "hidden_size": 5120, "model_type": "qwen2", "causal_lm_class": "Qwen2ForCausalLM",
        "template_sha256": "2e2d2512cfe46af53dc1eed45368ecaab26ac4461c480e6b69fe571cf0ceaa75",
        "prefix": QWEN_SYSTEM + "<|im_start|>user\n", "suffix": "<|im_end|>\n<|im_start|>assistant\n",
        "close_token": "<|im_end|>", "generation_prefix": "<|im_start|>assistant\n", "fixed_date": None,
        "same_tokenizer_and_template_as": "qwen25",
    },
}
BLOCKS = {k: (m["num_blocks"] // 4, m["num_blocks"] // 2) for k, m in MODELS.items()}  # X1 rule: (quarter, middle)
RUNTIME_PROTOCOL = {"model": {"dtype": "float32", "runtime": {
    "weight_load_dtype": "bfloat16", "attention_implementation": "sdpa",
    "sdpa_backend": "math", "float32_matmul_precision": "highest"}}}  # = closeout_g123_forward / conference_x1 RUNTIME_PROTOCOL

GATE = {"rule": ["release manifest and design-lock digests verify, and every code and input file equals its locked hash",
                 "every row's token boundaries (and input-id hash) equal the committed tokenizer preflight (login node and again in the job)",
                 f"the first {N_REPEAT} rows, computed first, are computed a second time at the end of the job and must be "
                 "BIT-IDENTICAL (max_abs == 0) to their first pass",
                 "all saved values finite"],
        "no_earlier_features": "there are no earlier features of this model to compare with",
        "on_failure": "write gate.json with status FAIL and the comparison, save no features, exit 3; nothing is tuned to make it pass; "
                      "the model is NOT_RUN and no second job is submitted without a decision by the student"}
LIMITS = {"jobs": 1, "time_limit_minutes": 25, "gpu_elapsed_cap_seconds_total": 1500, "gpu": "one A100.80gb",
          "partition": "contrib-gpuq (passed on the sbatch command line)", "qos": "gpu", "account": "ateniese",
          "job_name": "cs795-x6-main-qwen25-14b", "pilot": "none (recorded deviation)",
          "on_timeout_or_gate_failure": "NOT_RUN; no second job without a decision by the student"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_sha256(text):
    if not isinstance(text, str):
        raise TypeError("a prompt must be a string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_hash(value):
    from safety_probes.provenance import canonical_hash as ch
    return ch(value)


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_new_json(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.rename(path)


def with_digest(obj):
    obj = dict(obj)
    obj["manifest_sha256"] = canonical_hash({k: v for k, v in obj.items() if k != "manifest_sha256"})
    return obj


def check_digest(obj, stage):
    if obj.get("stage") != stage or obj.get("manifest_sha256") != canonical_hash({k: v for k, v in obj.items() if k != "manifest_sha256"}):
        raise ValueError(f"stage or digest differs: {stage}")
    return obj


def x6_section(doc_text):
    start = doc_text.index("## X6: one model above 8B parameters")
    end = doc_text.index("## Not planned")
    return doc_text[start:end].rstrip("\n")


def out_set(row):
    """'authored' (core-*), 'independent' (ind-*), 'rewrites' (rw-*), by row id."""
    rid = row["row_id"]
    if rid.startswith("core-"):
        return "authored"
    if rid.startswith("ind-"):
        return "independent"
    if rid.startswith("rw-"):
        return "rewrites"
    raise ValueError(f"unexpected row id prefix: {rid}")
