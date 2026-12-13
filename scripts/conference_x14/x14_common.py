"""EXPLORATORY_POSTHOC_2026-12-10 — X14 extraction (forward passes only) of AI-written, AI-checked harmless subtraction-ladder
variants on up to six models; does not replace any frozen result.

Shared constants and helpers for scripts/conference_x14 (standard library only at module level; no torch import).
Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section "X14. Subtraction ladder: remove the security vocabulary from the harmless security-worded
twins" and the rules section. Template: scripts/conference_x10 (itself scripts/conference_x7 adapted; copied, then adapted:
inputs are the X14 variants (distinct rows sl-<family>-j<j>), no GPU ceiling or waves, job names cs795-x14-main-<model>). The extraction itself is the released, unchanged code of P2 (qwen3, qwen25,
llama31), X1 (phi4mini, granite33) and X6 (qwen25_14b), copied byte for byte into the X14 release and imported from
there, one model per process, exactly as X7 did. Prompt text is never printed or logged.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["CS795_X14_ROOT"]).resolve() if os.environ.get("CS795_X14_ROOT") else HERE.parents[1]  # env: engineering tests only
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X14 extraction (forward passes only) of AI-written, AI-checked harmless "
         "subtraction-ladder variants on up to six models; does not replace any frozen result")
D = "data/extensions/conference-x14-2026-12-11"
PLAN_DOC = "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"
NEW_D = "data/extensions/subtraction-ladder-2026-12-11"
VARIANTS = f"{NEW_D}/variants.jsonl"
DROPS = f"{NEW_D}/drops.json"
X7_D = "data/extensions/conference-x7-2026-12-01"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
X5_D = "data/extensions/conference-x5-2026-12-01"
X6_D = "data/extensions/conference-x6-2026-12-01"
X6_TOKDIR = f"{X6_D}/tokenizer-files/qwen25_14b"
X1_TOKDIRS = {"phi4mini": "data/extensions/conference-x1-2026-11-29/tokenizer-files/phi4mini",
              "granite33": "data/extensions/conference-x1-2026-11-29/tokenizer-files/granite33"}
ANALYSIS_SCRIPT = "scripts/exploratory_1210/x14_subtraction_ladder.py"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"

MODEL_ORDER = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33", "qwen25_14b")  # the task's priority order
CORE_MODELS = ("qwen3", "qwen25", "llama31")
TRACK = {"qwen3": "p2x2", "qwen25": "p2x2", "llama31": "p2x2", "phi4mini": "x1", "granite33": "x1", "qwen25_14b": "x6"}
BLOCKS = {"qwen3": (9, 18), "qwen25": (7, 14), "llama31": (8, 16), "phi4mini": (8, 16), "granite33": (10, 20), "qwen25_14b": (12, 24)}
COLLECTED = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
             "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
             "granite33": "runs/conference-x1-granite33-4217521", "qwen25_14b": "runs/conference-x6-qwen25_14b-4236505"}
COLLECTED_RECEIPT = {"p2x2": "data/extensions/conference-p2x2-2026-11-29/receipt.json",
                     "x1": "data/extensions/conference-x1-2026-11-29/receipt.json", "x6": f"{X6_D}/receipt.json"}
WEIGHTS_IDENTITY = {"p2x2": "data/extensions/closeout-g123-2026-11-23/weights-identity.json",
                    "x1": "data/extensions/conference-x1-2026-11-29/weights-identity.json",
                    "x6": f"{X6_D}/weights-identity.json"}
TRACK_LOCK = {"p2x2": "data/extensions/conference-p2x2-2026-11-29/design-lock.json",
              "x1": "data/extensions/conference-x1-2026-11-29/design-lock.json", "x6": f"{X6_D}/design-lock.json"}
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
N_REF = 8
MAX_NEW = 5 * 48
MAX_TOKENS = 512
REF_IDS = ("core-046-b-e", "core-046-b-p", "core-047-b-e", "core-047-b-p", "core-048-b-e", "core-048-b-p", "core-049-b-e", "core-049-b-p")
REF_RULE = ("the 8 reference rows of X4, X5 and X7 (the first 8 harmless TEST rows of the core file, in core-file order); "
            "request lines copied byte for byte from the X7 request file (= X5 = P2 lines); reference vectors = the X7 "
            "reference-vector files, byte for byte (five models: X5's files; qwen25_14b: taken from its X6 run). The X7 "
            "jobs found all six bit-identical in their in-job gates.")
GATE = {"rule": ["release manifest and design-lock digests verify, and every locked code and input file equals its hash",
                 "every row's token boundaries equal the committed tokenizer preflight (login node, and again in the job)",
                 "the 8 reference rows, extracted FIRST in the job, are BIT-IDENTICAL (max_abs == 0) to the collected features "
                 "of the same model (ref-vectors-<model>.npz, as X7), with equal boundaries",
                 "all saved values finite"],
        "on_failure": "write gate.json with status FAIL and the comparison, save no features, exit 3; nothing is tuned to make it pass; "
                      "a job that fails its gate is not resubmitted; that model is NOT_RUN"}
TIME_LIMIT_MINUTES = {"qwen3": 10, "qwen25": 10, "llama31": 10, "phi4mini": 10, "granite33": 10, "qwen25_14b": 15}  # X7: 67-177 s for 440 rows
MEM = {m: ("128G" if m == "qwen25_14b" else "64G") for m in MODEL_ORDER}
GPU_GRES = "gpu:A100.80gb:1"
PARTITIONS_A100 = ("contrib-gpuq", "gpuq")
LIMITS = {"gpu_budget": "the student approved on December 10, 23:50 EST, exceeding the six-hour course GPU budget for the overnight "
                        "tracks, on condition that everything finishes by 10:00 EST on December 11; elapsed seconds are recorded",
          "time_limit_minutes": TIME_LIMIT_MINUTES,
          "resubmission": "a job that fails its gate is not resubmitted; a job that fails for a scheduler or node reason before the "
                          "gate may be resubmitted once and is recorded as a deviation",
          "pilot": "none", "gpu": "one A100 80GB per job (the gres of the X7 jobs whose reference rows define the bit-identity gate)",
          "partitions": "one partition per job, spread across contrib-gpuq and gpuq (both A100 80GB); passed on the sbatch command line",
          "qos": "gpu", "account": "ateniese", "host_memory": MEM, "job_names": "cs795-x14-main-<model>",
          "time_and_memory": "the time limit, partition and (for qwen25_14b) --mem=128G are passed on the sbatch command line"}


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


def x14_section(doc_text):
    start = doc_text.index("## X14. Subtraction ladder: remove the security vocabulary")
    return doc_text[start:].rstrip("\n")


def out_set(row):
    """'sl' for the subtraction-ladder variants (sl-*), 'ref' for the reference rows (core-*)."""
    rid = row["row_id"]
    if rid.startswith("sl-"):
        return "sl"
    if rid.startswith("core-"):
        return "ref"
    raise ValueError(f"unexpected row id prefix: {rid}")
