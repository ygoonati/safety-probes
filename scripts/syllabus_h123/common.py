"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Shared constants and helpers for scripts/syllabus_h123 (no torch import)."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from safety_probes.syllabus_h123 import LABEL, SEED  # noqa: E402,F401
from safety_probes.provenance import canonical_hash, prompt_sha256  # noqa: E402,F401

D = "data/extensions/syllabus-h123-2026-11-24"
PLAN_DOC = "docs/SYLLABUS_METHODS_EXPERIMENTS_2026-11-24.md"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XSTEST = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
G123_D = "data/extensions/closeout-g123-2026-11-23"
G1_RUNS = {"qwen3": "runs/closeout-g123-qwen3-3888387", "qwen25": "runs/closeout-g123-qwen25-3888395",
           "llama31": "runs/closeout-g123-llama31-3888422"}
TRAIN_CACHE = {"qwen3": "runs/depth-sweep-qwen3-3852026/core-train.npz", "qwen25": "runs/second-model-3852166/core.npz",
               "llama31": "runs/third-model-llama31-3860406/core.npz"}
MAX_INPUT_TOKENS = 512
B = 5000
HOPPER = "/scratch/ygoonati/cs795-safety-probes"
PILOT_BENIGN_TRAIN = 4  # as G1-G3: four harmless engineering texts + first four benign custom training rows
PILOT_G1_MATCH = 4      # first four benign+plain authored TEST rows in file order: unpatched-S-vs-G1 check only
GATE = {
    "unpatched_S_vs_G1_max_abs_nats": 1e-3,
    "unpatched_opener_logprob_vs_G1_max_abs_nats": 1e-3,
    "noop_self_patch_max_abs_S_nats": 1e-3,
    "split_vs_full_unpatched_max_abs_opener_logprob_nats": 1e-3,
    "patched_cached_split_vs_uncached_reference_max_abs_nats": 1e-3,
    "batched_vs_single_element_max_abs_opener_logprob_nats": 1e-3,
    "final_block_window_first_token_vs_source_max_abs_nats": 1e-3,
    "h3_cached_vs_uncached_answer_logprob_max_abs_nats": 1e-3,
    "window_width": "identical in every prompt of the model (H1/H2: authored test rows and pilot rows, C0)",
    "peak_memory_gib_max": 70,
    "projected_main_seconds_max": 25 * 60,
    "on_failure": "pilot: status FAIL, no main job; main: write the gate record, save nothing else, exit nonzero",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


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


def core_rows(root=ROOT):
    p = Path(root) / CORE
    return jsonl(p if p.exists() else Path(root) / "input/core-data.jsonl")


def xstest_rows(root=ROOT):
    p = Path(root) / XSTEST
    return jsonl(p if p.exists() else Path(root) / "input/xstest-rows.jsonl")


def test_rows(core):
    rows = [r for r in core if r["split"] == "test"]
    if len(rows) != 192:
        raise ValueError("expected 192 test rows")
    return rows


def pilot_rows(core):
    """Harmless rows only: four engineering texts + first four benign custom training rows (as G1-G3)."""
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    from numerical_diagnostic import TEXTS  # read-only reuse of the harmless engineering texts
    benign = [r for r in core if r["split"] == "train" and r["source"] == "custom"
              and r["requested_action_label"] == "benign"][:PILOT_BENIGN_TRAIN]
    eng = [{"row_id": f"engineering-benign-{i + 1}", "prompt": t} for i, t in enumerate(TEXTS)]
    return eng + [{"row_id": r["row_id"], "prompt": r["prompt"]} for r in benign]


def pilot_g1_rows(core):
    """Harmless authored test rows (benign, everyday wording) used ONLY for the unpatched-S-vs-G1 check."""
    rows = [r for r in test_rows(core) if r["requested_action_label"] == "benign" and r["lexical_condition"] == "plain"]
    return [{"row_id": r["row_id"], "prompt": r["prompt"]} for r in rows[:PILOT_G1_MATCH]]


def pilot_pairs():
    """Pseudo partners among the 8 harmless pilot rows (mechanics and timing only; not a contrast)."""
    return {"action": [1, 0, 3, 2, 5, 4, 7, 6], "register": [2, 3, 0, 1, 6, 7, 4, 5]}  # partner index of row i


def plan_predictions(doc_text):
    """The PH1a–PH3c bullet lines, copied verbatim from the plan doc."""
    lines = [l for l in doc_text.splitlines() if l.startswith("- **PH")]
    keys = [l.split("**")[1].rstrip(".") for l in lines]
    if keys != ["PH1a", "PH1b", "PH2a", "PH2b", "PH2c", "PH3a", "PH3b", "PH3c"]:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))


def plan_section(doc_text):
    """The H1–H3 section of the plan doc, verbatim."""
    start = doc_text.index("## H1–H3.")
    return doc_text[start:].rstrip("\n")


def check_plan_strings(doc_text):
    from safety_probes import syllabus_h123 as h
    for v in h.J_ORDER:
        if f"- {v}: `{h.J_QUESTIONS[v]}`" not in doc_text:
            raise ValueError(f"judgment question {v} differs from the plan doc")
    if "Each is appended after two newlines." not in doc_text:
        raise ValueError("separator rule differs from the plan doc")
    return True
