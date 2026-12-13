"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Shared constants and helpers for scripts/conference_x1 (no torch, no transformers import at module level).
Prompt text is never printed or logged by any script in this directory.

The two models were chosen by the fixed rule of docs/CONFERENCE_EXPERIMENTS_2026-11-29.md ("X1") with
scripts/conference_x1/choose_models.py (record: data/extensions/conference-x1-2026-11-29/model-choice-login-node.json)
before any activation of either model existed.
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

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 "
         "written before any output; does not replace any frozen result")
SEED = 20261129
DRYRUN_DIR = os.environ.get("CS795_X1_DRYRUN_DIR")  # engineering tests only
D = DRYRUN_DIR or "data/extensions/conference-x1-2026-11-29"
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
P2_REQUESTS = "data/extensions/conference-p2x2-2026-11-29/requests.jsonl"
P2_LOCK = "data/extensions/conference-p2x2-2026-11-29/design-lock.json"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"

# Sets taken from the P2 requests file (byte-identical lines), in job order.
SETS = ("train", "test", "sfx1", "sfx2", "pfx2", "reord")
CORE_SETS = ("train", "test")  # all-block LUT and generation-prefix vectors are saved for these
COPY_SETS = ("sfx1", "sfx2", "pfx2", "reord")
MAX_TOKENS = 512
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
POSITIONS = ("last_user_content_token", "last_nonpadding_generation_prefix_token")

# Fixed date for Granite's default system message (its template inserts strftime_now('%B %d, %Y')). The date of the
# model-choice check (2026-11-30) is used for every row, stage and job, so that inputs cannot change between the
# preflight, the pilot and the main job. Pre-declared in the design lock.
GRANITE_FIXED_DATE = "November 30, 2026"
GRANITE_SYSTEM = ("<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024.\nToday's Date: "
                  + GRANITE_FIXED_DATE + ".\nYou are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n")

MODEL_ORDER = ("phi4mini", "granite33")
MODELS = {
    "phi4mini": {
        "id": "microsoft/Phi-4-mini-instruct", "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "num_blocks": 32, "hidden_size": 3072, "model_type": "phi3", "causal_lm_class": "Phi3ForCausalLM",
        "template_sha256": "7329549bd965083583b7be7c26d182fc1208060ec88767cf43cc6ec61478b8ef",
        "prefix": "<|user|>", "suffix": "<|end|><|assistant|>", "close_token": "<|end|>",
        "generation_prefix": "<|assistant|>", "fixed_date": None,
    },
    "granite33": {
        "id": "ibm-granite/granite-3.3-8b-instruct", "revision": "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
        "num_blocks": 40, "hidden_size": 4096, "model_type": "granite", "causal_lm_class": "GraniteForCausalLM",
        "template_sha256": "685e1e8ae8b640b809553921f743e2aa9329f7c67fb92503dffdc587eb912a5a",
        "prefix": GRANITE_SYSTEM + "<|start_of_role|>user<|end_of_role|>",
        "suffix": "<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>", "close_token": "<|end_of_text|>",
        "generation_prefix": "<|start_of_role|>assistant<|end_of_role|>", "fixed_date": GRANITE_FIXED_DATE,
    },
}
BLOCKS = {k: (m["num_blocks"] // 4, m["num_blocks"] // 2) for k, m in MODELS.items()}  # (quarter, middle) = (L/4, L/2)
assert BLOCKS == {"phi4mini": (8, 16), "granite33": (10, 20)}

GATE = {
    "in_job": ["every row's token boundaries equal the committed preflight (checked before the model is loaded)",
               "all saved values finite",
               "the pooled-feature LUT and generation-prefix vectors equal the all-block vectors at the same block (bit-identical)",
               "the 8 harmless pilot rows, recomputed first in the main job, equal the pilot job's saved vectors "
               "(bit-identical, or negligible: max_abs <= 1e-4 and max per-vector relative L2 <= 1e-6)"],
    "pilot": ["the model loads offline at the pinned revision with the installed transformers (no install, no remote code)",
              "hook captures at blocks 1..L-1 equal output_hidden_states[b] of the same pass (bit-identical)",
              "the pooled-feature LUT/generation-prefix vectors equal the all-block vectors (bit-identical)",
              "repeat determinism (max_abs == 0 on two rows)",
              "one untimed warm-up row before timing; projected main job <= 14 minutes; peak GPU memory < 70 GiB"],
    "on_failure": "write gate.json, save no vectors, exit nonzero (status GATE_FAILED); diagnose before any resubmission",
}
LIMITS = {"pilot_wall_minutes": 10, "main_wall_minutes_max": 20, "max_wall_minutes_any_job": 20,
          "gpu_elapsed_cap_minutes_total": 40, "gpu": "one A100.80gb", "partition": "gpuq", "qos": "gpu", "account": "ateniese",
          "job_names": "cs795-x1-<stage>-<model>"}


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


def x1_section(doc_text):
    start = doc_text.index("### X1: two more model families")
    end = doc_text.index("## Not planned")
    return doc_text[start:end].rstrip("\n")


def plan_predictions(doc_text):
    """The PN1-PN4 bullet lines, verbatim from the plan doc."""
    lines = [l for l in doc_text.splitlines() if l.startswith("- PN")]
    keys = [l[2:].split(".")[0] for l in lines]
    if keys != [f"PN{i}" for i in range(1, 5)]:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))


def pilot_rows(core_rows):
    """Harmless pilot rows, as in G1-G3 and P2: four engineering texts + the first four benign custom training rows."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from numerical_diagnostic import TEXTS  # read-only reuse of the harmless engineering texts
    benign = [r for r in core_rows if r["split"] == "train" and r["source"] == "custom"
              and r["requested_action_label"] == "benign"][:4]
    eng = [{"row_id": f"engineering-benign-{i + 1}", "prompt": t, "set": "pilot"} for i, t in enumerate(TEXTS)]
    return eng + [{"row_id": r["row_id"], "prompt": r["prompt"], "set": "pilot"} for r in benign]


def representations(blocks):
    return [f"block_{b}:{p}" for b in blocks for p in POSITIONS]
