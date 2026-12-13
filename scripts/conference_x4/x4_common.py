"""EXPLORATORY_POSTHOC_2026-11-30 — X4 extraction (forward passes only): five pooled features for 132 AI-written,
AI-checked harmless rewrite-pair rows on five models; predictions PI1-PI4 written before any new prompt existed;
does not replace any frozen result.

Standard library only. The extraction itself is the released, unchanged code of P2 (scripts/conference_p2x2, for qwen3,
qwen25, llama31) and X1 (scripts/conference_x1, for phi4mini, granite33), copied byte for byte into the X4 release
and imported from there, one track per process. Prompt text is never printed or logged.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-11-30 — X4 extraction (forward passes only) of 132 AI-written, AI-checked harmless "
         "rewrite-pair rows on five models; predictions written before any new prompt existed; does not replace any frozen result")
D = "data/extensions/conference-x4-2026-11-30"
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
KEPT = "data/extensions/independent-harmless-pairs-2026-11-30/kept-pairs.jsonl"
KEEP_SUMMARY = "data/extensions/independent-harmless-pairs-2026-11-30/keep-summary.json"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
P2_REQUESTS = "data/extensions/conference-p2x2-2026-11-29/requests.jsonl"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"
MODEL_ORDER = ("qwen3", "qwen25", "llama31", "phi4mini", "granite33")
TRACK = {"qwen3": "p2x2", "qwen25": "p2x2", "llama31": "p2x2", "phi4mini": "x1", "granite33": "x1"}
BLOCKS = {"qwen3": (9, 18), "qwen25": (7, 14), "llama31": (8, 16), "phi4mini": (8, 16), "granite33": (10, 20)}
COLLECTED = {"qwen3": "runs/conference-p2x2-qwen3-4215851", "qwen25": "runs/conference-p2x2-qwen25-4215852",
             "llama31": "runs/conference-p2x2-llama31-4215853", "phi4mini": "runs/conference-x1-phi4mini-4217520",
             "granite33": "runs/conference-x1-granite33-4217521"}
WEIGHTS_IDENTITY = {"p2x2": "data/extensions/closeout-g123-2026-11-23/weights-identity.json",
                    "x1": "data/extensions/conference-x1-2026-11-29/weights-identity.json"}
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
N_REF = 8
REF_RULE = ("the first 8 harmless (requested_action_label == benign) TEST rows of the core file, in core-file order; "
            "present in the collected P2 and X1 features (set 'test'); their request lines are copied byte for byte from "
            "the P2 request file (identical to the X1 lines); original row ids kept. The pilot rows of P2/X1 were not used "
            "because four of them (the engineering texts) are not in any collected features file.")
MAX_TOKENS = 512
GATE = {"rule": "the 8 reference rows, extracted first in the job, must be BIT-IDENTICAL (max_abs == 0) to the collected "
                "features of the completed P2 / X1 main job of the same model (shipped in the release as ref-vectors-<model>.npz)",
        "on_failure": "write gate.json with status FAIL and the comparison, save no features, exit 3; nothing is tuned to make it pass",
        "also": "every row's token boundaries equal the committed tokenizer preflight (checked on the login node and again in the job)"}
LIMITS = {"time_per_job_minutes": 6, "gpu_elapsed_cap_seconds_total": 1200, "gpu": "one A100.80gb", "partition": "contrib-gpuq",
          "qos": "gpu", "account": "ateniese", "job_names": "cs795-x4-main-<model>", "pilot": "none (recorded deviation; see design lock)"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_sha256(text):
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


def x4_section(doc_text):
    start = doc_text.index("## X4: does a wording direction from independently written harmless pairs repair the probe?")
    end = doc_text.index("## Not planned")
    return doc_text[start:end].rstrip("\n")


def out_set(row):
    """'ind' for the new rows, 'ref' for the reference rows."""
    return "ind" if row["row_id"].startswith("ind-") else "ref"
