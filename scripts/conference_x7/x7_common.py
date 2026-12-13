"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on
up to six models; does not replace any frozen result.

Shared constants and helpers for scripts/conference_x7 (standard library only at module level; no torch import).
Plan: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section "X7: do many harmless security-worded rows on other prompts
repair the probe?" (data and keeping rules, extraction, GPU ceiling and waves, analysis, predictions PZ1-PZ6).
Pattern: scripts/conference_x5 (five models, reference-row gate) and scripts/conference_x6 (the sixth model). The
extraction itself is the released, unchanged code of P2 (qwen3, qwen25, llama31), X1 (phi4mini, granite33) and X6
(qwen25_14b: X6 locator and loader, X1 features.feature_row), copied byte for byte into the X7 release and imported
from there, one model per process. Prompt text is never printed or logged.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["CS795_X7_ROOT"]).resolve() if os.environ.get("CS795_X7_ROOT") else HERE.parents[1]  # env: engineering tests only
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts "
         "on up to six models; does not replace any frozen result")
D = "data/extensions/conference-x7-2026-12-01"
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
NEW_D = "data/extensions/many-harmless-rows-2026-12-01"
KEPT = f"{NEW_D}/kept-pairs.jsonl"
KEEP_SUMMARY = f"{NEW_D}/keep-summary.json"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
X5_D = "data/extensions/conference-x5-2026-12-01"
X6_D = "data/extensions/conference-x6-2026-12-01"
X6_TOKDIR = f"{X6_D}/tokenizer-files/qwen25_14b"
X1_TOKDIRS = {"phi4mini": "data/extensions/conference-x1-2026-11-29/tokenizer-files/phi4mini",
              "granite33": "data/extensions/conference-x1-2026-11-29/tokenizer-files/granite33"}
ANALYSIS_SCRIPT = "scripts/exploratory_1129/x7_many_rows.py"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"

MODEL_ORDER = ("qwen3", "llama31", "phi4mini", "granite33", "qwen25", "qwen25_14b")  # the plan's order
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
MAX_NEW = 432
MAX_TOKENS = 512
REF_IDS = ("core-046-b-e", "core-046-b-p", "core-047-b-e", "core-047-b-p", "core-048-b-e", "core-048-b-p", "core-049-b-e", "core-049-b-p")
REF_RULE = ("the 8 reference rows of X4 and X5 (the first 8 harmless TEST rows of the core file, in core-file order); request "
            "lines copied byte for byte from the X5 request file (= X4 = P2 lines; checked equal to the X6 lines). Five models: "
            "the X5 reference-vector files, byte for byte. qwen25_14b: the same 8 row ids taken from its X6 run "
            "(runs/conference-x6-qwen25_14b-4236505/features.npz, all 8 present there as authored test rows).")
GATE = {"rule": ["release manifest and design-lock digests verify, and every locked code and input file equals its hash",
                 "every row's token boundaries equal the committed tokenizer preflight (login node, and again in the job)",
                 "the 8 reference rows, extracted FIRST in the job, are BIT-IDENTICAL (max_abs == 0) to the collected features "
                 "of the same model (ref-vectors-<model>.npz; for qwen25_14b taken from its X6 run), with equal boundaries",
                 "all saved values finite"],
        "on_failure": "write gate.json with status FAIL and the comparison, save no features, exit 3; nothing is tuned to make it pass; "
                      "a job that times out or fails its gate is not resubmitted; that model is NOT_RUN"}
TIME_LIMIT_MINUTES = {"qwen3": 8, "llama31": 6, "phi4mini": 6, "granite33": 6, "qwen25": 10, "qwen25_14b": 8}
MEM = {m: ("128G" if m == "qwen25_14b" else "64G") for m in MODEL_ORDER}
WAVES = (("qwen3", "llama31", "phi4mini", "granite33"), ("qwen25",), ("qwen25_14b",))
CEILING_SECONDS = 1800
LIMITS = {"gpu_ceiling_seconds_total": CEILING_SECONDS, "time_limit_minutes": TIME_LIMIT_MINUTES, "waves": [list(w) for w in WAVES],
          "wave_rule": "a wave is submitted only if the job time used so far plus the time limits of that wave is at most 1,800 s",
          "resubmission": "a job that times out or fails its gate is not resubmitted; that model is NOT_RUN",
          "pilot": "none (plan: no pilot job)", "gpu": "one A100.80gb per job", "partition": "contrib-gpuq", "qos": "gpu",
          "account": "ateniese", "host_memory": MEM, "job_names": "cs795-x7-main-<model>",
          "time_and_memory": "the time limit (and --mem=128G for qwen25_14b) are passed on the sbatch command line"}


def wave_allowed(used_seconds, wave_index):
    """The plan's wave rule: used + the wave's time limits <= 1,800 s."""
    need = sum(TIME_LIMIT_MINUTES[m] * 60 for m in WAVES[wave_index])
    return used_seconds + need <= CEILING_SECONDS, need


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


def x7_section(doc_text):
    start = doc_text.index("## X7: do many harmless security-worded rows on other prompts repair the probe?")
    end = doc_text.index("## Not planned")
    return doc_text[start:end].rstrip("\n")


def out_set(row):
    """'mr' for the new rows (mr-*), 'ref' for the reference rows (core-*)."""
    rid = row["row_id"]
    if rid.startswith("mr-"):
        return "mr"
    if rid.startswith("core-"):
        return "ref"
    raise ValueError(f"unexpected row id prefix: {rid}")
