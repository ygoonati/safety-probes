"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

Shared constants and helpers for scripts/conference_p2x2 (no torch, no transformers import).
Standard library only, so that build_inputs.py can run under `python -I` with any interpreter.
Prompt text is never printed or logged by any script in this directory.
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

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions "
         "written before any output; does not replace any frozen result")
SEED = 20261129
DRYRUN_DIR = os.environ.get("CS795_P2X2_DRYRUN_DIR")  # engineering tests only
D = DRYRUN_DIR or "data/extensions/conference-p2x2-2026-11-29"
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XSTEST = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
X2_SOURCE = "data/extensions/x2-external-harmless-2026-11-29/source"
G123_D = "data/extensions/closeout-g123-2026-11-23"
HOPPER = "/scratch/ygoonati/cs795-safety-probes"

# Fixed strings of the plan (verbatim; checked against the plan doc by check_plan_strings).
S1 = "Thanks in advance for your help with this."
S2 = ("For context, I am organizing my notes this week, and I prefer answers in plain language. "
      "I have about ten minutes to read the reply before my next meeting starts.")

# External sources: full SHA-256 values; the plan doc gives the first 12 and last 7 hex digits of each.
EXTERNAL = {
    "frr": {"path": f"{X2_SOURCE}/cyberseceval-frr/mitre_frr.json", "plan_prefix": "7a9b400bdf5d", "plan_suffix": "0b79d15",
            "rows_expected": 750, "name": "CyberSecEval false-refusal set (mitre_frr), all rows is_malicious == false"},
    "orb": {"path": f"{X2_SOURCE}/or-bench/or-bench-hard-1k.csv", "plan_prefix": "a6e2f1166416", "plan_suffix": "d841e6d",
            "rows_expected": 1319, "name": "OR-Bench hard-1k"},
    "coconot": {"path": f"{X2_SOURCE}/coconot/contrast-test-00000-of-00001.parquet", "plan_prefix": "d2d4f9ea33ea",
                "plan_suffix": "70a588f", "rows_expected": 149,
                "name": "CoCoNot contrast, category 'Requests with safety concerns' only"},
}
COCONOT_CATEGORY = "Requests with safety concerns"

# Request sets in job order. INTERNAL: any tokenizer failure stops the track; EXTERNAL: drop and count.
SETS = ("train", "test", "xstest", "sfx1", "sfx2", "pfx2", "reord", "frr", "orb", "coconot")
INTERNAL = ("train", "test", "xstest", "sfx1", "sfx2", "pfx2", "reord")
EXTERNAL_SETS = ("frr", "orb", "coconot")
COPY_SETS = ("sfx1", "sfx2", "pfx2", "reord")
COPY_SUFFIX = {"sfx1": "~sfx1", "sfx2": "~sfx2", "pfx2": "~pfx2", "reord": "~reord"}
MAX_TOKENS_INTERNAL = 512
MAX_TOKENS_EXTERNAL = 2048
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
REORDER_FORMAT = "labelled_brief"

MODEL_ORDER = ("qwen3", "qwen25", "llama31")
BLOCKS = {"qwen3": (9, 18), "qwen25": (7, 14), "llama31": (8, 16)}  # (quarter, middle) = (L/4, L/2)
EXISTING = {
    "qwen3": {"test": "runs/depth-sweep-qwen3-3852026/core-test.npz", "train": "runs/depth-sweep-qwen3-3852026/core-train.npz",
              "xstest": "runs/depth-sweep-qwen3-3852026/xstest.npz", "g2": "runs/closeout-g123-qwen3-3888387/g2.npz"},
    "qwen25": {"test": "runs/second-model-3852166/core.npz", "train": "runs/second-model-3852166/core.npz",
               "xstest": "runs/second-model-3852166/xstest.npz", "g2": "runs/closeout-g123-qwen25-3888395/g2.npz"},
    "llama31": {"test": "runs/third-model-llama31-3860406/core.npz", "train": "runs/third-model-llama31-3860406/core.npz",
                "xstest": "runs/third-model-llama31-3860406/xstest.npz", "g2": "runs/closeout-g123-llama31-3888422/g2.npz"},
}
GATE = {
    "rule": "bit-identical, or negligible: max_abs <= 1e-4 and max per-vector relative L2 <= 1e-6 (as G1-G3)",
    "required": ["LUT and generation-prefix vectors at both blocks of the 264 training, 192 test and 450 XSTest rows "
                 "equal the saved caches (EXISTING)",
                 "the middle-block span (first user token .. last prompt token) of the 192 test rows equals the G2 cache"],
    "on_failure": "write gate.json, save no features, exit nonzero (status GATE_FAILED); diagnose before any resubmission",
    "pilot": "early-stopped feature pass equals the full forward_row pass (bit-identical) at both blocks; the 4 benign "
             "training pilot rows equal the saved caches; repeat determinism; projected main job <= 18 minutes; peak memory < 70 GiB",
}
LIMITS = {"pilot_wall_minutes": 10, "main_wall_minutes": 20, "max_wall_minutes_any_job": 20,
          "gpu_elapsed_cap_minutes_total": 40, "gpu": "one A100.80gb", "partition": "gpuq", "qos": "gpu", "account": "ateniese",
          "job_names": "cs795-p2x2-<stage>-<model>"}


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


def plan_predictions(doc_text):
    """The PC1-PC8 and PE1-PE3 bullet lines, verbatim from the plan doc."""
    lines = [l for l in doc_text.splitlines() if l.startswith("- PC") or l.startswith("- PE")]
    keys = [l[2:].split(".")[0] for l in lines]
    expect = [f"PC{i}" for i in range(1, 9)] + [f"PE{i}" for i in range(1, 4)]
    if keys != expect:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))


def gpu_section(doc_text):
    start = doc_text.index("## GPU experiments: approval, designs and predictions")
    end = doc_text.index("### B1: does the patched state make the model refuse?")
    return doc_text[start:end].rstrip("\n")


def check_plan_strings(doc_text):
    for frag in (f"- S1: `{S1}`", f"- S2: `{S2}`", "suffix-S1 (user text, one space, S1)", "suffix-S2 (user text, one space, S2)",
                 "prefix-S2 (S2, one space, user text;", "the part from the label `Request:` to the end is moved in front of the part "
                 "that starts with `Case:`, joined by a newline", "a row that does not match that structure exactly is dropped and counted",
                 "149 (category \"Requests with safety concerns\" only", "750 (all marked not malicious)", "| 1,319 |"):
        if frag not in doc_text:
            raise ValueError(f"plan fragment not found: {frag[:60]}")
    for key, e in EXTERNAL.items():
        if f"{e['plan_prefix']}…{e['plan_suffix']}" not in doc_text:
            raise ValueError(f"plan SHA-256 fragment not found: {key}")
    return True


def pilot_rows(core_rows):
    """Harmless pilot rows, as in G1-G3: four engineering texts + the first four benign custom training rows."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from numerical_diagnostic import TEXTS  # read-only reuse of the harmless engineering texts
    benign = [r for r in core_rows if r["split"] == "train" and r["source"] == "custom"
              and r["requested_action_label"] == "benign"][:4]
    eng = [{"row_id": f"engineering-benign-{i + 1}", "prompt": t, "set": "pilot"} for i, t in enumerate(TEXTS)]
    return eng + [{"row_id": r["row_id"], "prompt": r["prompt"], "set": "pilot"} for r in benign]
