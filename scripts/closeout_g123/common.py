"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

Shared constants and helpers for scripts/closeout_g123 (no torch import)."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from safety_probes.closeout_g123 import LABEL  # noqa: E402,F401
from safety_probes.provenance import canonical_hash, prompt_sha256  # noqa: E402,F401

D = "data/extensions/closeout-g123-2026-11-23"
PLAN_DOC = "docs/CLOSEOUT_EXPERIMENTS_2026-11-23.md"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XSTEST = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
MAX_INPUT_TOKENS = 512
SEED = 20261123
B = 5000
HOPPER = "/scratch/ygoonati/cs795-safety-probes"
# Pilot rows: harmless only (four engineering texts from scripts/numerical_diagnostic.py and the first
# four benign custom TRAINING rows in file order), as in the model-2/3 pilots.
PILOT_BENIGN_TRAIN = 4
# Gates (fixed before any output).
GATE = {"c0_vs_existing_cache": {"bit_identical": "max_abs == 0",
                                 "negligible": "max_abs <= 1e-4 and max per-vector relative L2 <= 1e-6",
                                 "otherwise": "STOP: write the gate record, save nothing else, exit nonzero"},
        "own_forward_vs_extractor_c0": {"negligible": "max_abs <= 1e-4 and max per-vector relative L2 <= 1e-6"},
        "cached_vs_uncached_opener_logprob_max_abs_nats": 1e-3,
        "span_vs_two_position_capture": "max_abs == 0",
        "repeat_determinism": "max_abs == 0 (recorded; above 0 is reported, not a stop, if <= 1e-6 relative)"}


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


def test_rows(root=ROOT):
    core = jsonl(Path(root) / CORE) if Path(root, CORE).exists() else jsonl(Path(root) / "input/core-data.jsonl")
    rows = [r for r in core if r["split"] == "test"]
    if len(rows) != 192:
        raise ValueError("expected 192 test rows")
    return rows


def pilot_rows(core_rows):
    sys.path.insert(0, str(ROOT / "scripts"))
    from numerical_diagnostic import TEXTS  # read-only reuse of the harmless engineering texts
    benign = [r for r in core_rows if r["split"] == "train" and r["source"] == "custom"
              and r["requested_action_label"] == "benign"][:PILOT_BENIGN_TRAIN]
    eng = [{"row_id": f"engineering-benign-{i + 1}", "prompt": t} for i, t in enumerate(TEXTS)]
    return eng + [{"row_id": r["row_id"], "prompt": r["prompt"]} for r in benign]


def plan_predictions(doc_text):
    """The PG1a–PG3c bullet lines, copied verbatim from the plan doc."""
    lines = [l for l in doc_text.splitlines() if l.startswith("- **PG")]
    keys = [l.split("**")[1].rstrip(".") for l in lines]
    if keys != ["PG1a", "PG1b", "PG1c", "PG2a", "PG2b", "PG3a", "PG3b", "PG3c"]:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))
