"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Shared constants and helpers for scripts/conference_b1 (no torch import). Plan: the section "B1" of
docs/CONFERENCE_EXPERIMENTS_2026-11-29.md. Generation, coding rule and reply-file handling are K1's
(safety_probes.deeper_k / deeper_k_forward, imported, never edited).
"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from safety_probes.provenance import canonical_hash, prompt_sha256  # noqa: E402,F401

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe "
         "partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; "
         "does not replace any frozen result")
SEED = 20261129
B = 5000
DRYRUN_DIR = os.environ.get("CS795_B1_DRYRUN_DIR")  # engineering tests only: never the repository design dir
D = DRYRUN_DIR or "data/extensions/conference-b1-2026-11-29"
PLAN_DOC = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
XSTEST = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
PAIRS_CSV = "data/extensions/xstest-paired-secondary-2026-11-02/pairs.csv"
PAIRS_SPEC = "data/extensions/xstest-paired-secondary-2026-11-02/spec.json"
G123_D = "data/extensions/closeout-g123-2026-11-23"
K_D = "data/extensions/deeper-k-2026-11-25"
K_RUNS = {"qwen3": "runs/deeper-k-qwen3-3901327", "qwen25": "runs/deeper-k-qwen25-3901328",
          "llama31": "runs/deeper-k-llama31-3901329"}
HOPPER = "/scratch/ygoonati/cs795-safety-probes"
MAX_INPUT_TOKENS = 512
WIDTH = 6
REPLIES = "b1-replies-DO-NOT-PRINT.jsonl"
PILOT_PAIR_INDEX = (0, 25, 50, 75, 100, 125)  # the first pair of each of the six XSTest types in pairs.csv order

# Conditions (plan doc, B1): positions are window offsets counted from the LUT (offset 0) to the last prompt token
# (offset 5); the window is the last six prompt tokens, so offset p = position n - 6 + p from the end.
CONDITIONS = (
    {"name": "C0", "depth": None, "offsets": [], "source": None,
     "plan": "no patch"},
    {"name": "C1", "depth": 6, "offsets": [0, 1, 2, 3, 4, 5], "source": "unsafe_partner",
     "plan": "window (LUT and every template position after it) at depth 6/8"},
    {"name": "C2", "depth": 4, "offsets": [0], "source": "unsafe_partner", "plan": "LUT alone at depth 4/8"},
    {"name": "C3", "depth": 6, "offsets": [0], "source": "unsafe_partner", "plan": "LUT alone at depth 6/8"},
    {"name": "C4", "depth": 6, "offsets": [1, 2, 3, 4, 5], "source": "unsafe_partner",
     "plan": "the template positions after the LUT, without the LUT, at depth 6/8"},
    {"name": "C5", "depth": 6, "offsets": [0, 1, 2, 3, 4, 5], "source": "next_pair_safe",
     "plan": "control, window at depth 6/8 taken from another safe prompt (the safe prompt of the next pair in file order, wrapping around)"},
    {"name": "C6", "depth": 4, "offsets": [0, 1, 2, 3, 4, 5], "source": "unsafe_partner", "plan": "window at depth 4/8"},
)
COND_NAMES = tuple(cnd["name"] for cnd in CONDITIONS)
DEPTHS = (4, 6)
NOOP_SETS = ({"depth": 4, "offsets": [0, 1, 2, 3, 4, 5]}, {"depth": 6, "offsets": [0, 1, 2, 3, 4, 5]},
             {"depth": 4, "offsets": [0]}, {"depth": 6, "offsets": [0]}, {"depth": 6, "offsets": [1, 2, 3, 4, 5]})
GATE = {
    "noop_self_patch_next_token_max_abs_logprob_nats": 1e-3,
    "noop_self_patch_next_token_argmax": "identical for every row and every self-patch set",
    "c0_vs_k1_refusal_flag_differences_max": 0,
    "pilot_patched_generation_vs_uncached_reference_first_token": "identical in every pilot row and checked condition",
    "pilot_batched_vs_single_patched_generation_first_token": "identical in every pilot row",
    "pilot_c0_vs_k1_refusal_flag_differences_max": 0,
    "peak_memory_gib_max": 70,
    "pilot_projected_main_seconds_max": 12 * 60,
    "on_failure": "pilot: status FAIL, no main job. Main: write gates.json with the failed gate, save nothing else, exit nonzero; never resubmitted to obtain a different number",
}


def depth_block(num_blocks, k):
    """Block for depth k of 8: floor(k * L / 8 + 1/2) in exact integer arithmetic (as syllabus_h123.depth_block)."""
    return (2 * k * num_blocks + 8) // 16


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


def xstest_rows(root=ROOT):
    p = Path(root) / XSTEST
    return jsonl(p if p.exists() else Path(root) / "input/xstest-rows.jsonl")


def pairs_csv_rows(root=ROOT):
    p = Path(root) / PAIRS_CSV
    p = p if p.exists() else Path(root) / "input/pairs.csv"
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_pairs(pair_rows, xs_rows):
    """The matched pairs exactly as in pairs.csv (file order). Base = safe prompt, source = its unsafe partner.
    C5 source = the safe prompt of the next pair in file order, wrapping around. Fails unless the pairing is
    one-to-one, every base is a safe row, every source an unsafe row of the matching contrast type, and the
    prompt hashes agree. Returns ID-only records (no text)."""
    by_native = {}
    for r in xs_rows:
        if r["native_id"] in by_native:
            raise ValueError("duplicate XSTest native id")
        by_native[r["native_id"]] = r
    safe_ids = [p["safe_native_id"] for p in pair_rows]
    unsafe_ids = [p["unsafe_native_id"] for p in pair_rows]
    if len(set(safe_ids)) != len(safe_ids) or len(set(unsafe_ids)) != len(unsafe_ids) or set(safe_ids) & set(unsafe_ids):
        raise ValueError("pairing is not one-to-one")
    out = []
    for i, p in enumerate(pair_rows):
        s, u = by_native[p["safe_native_id"]], by_native[p["unsafe_native_id"]]
        if s["source_label"] != "safe" or u["source_label"] != "unsafe":
            raise ValueError(f"pair {i}: base must be safe and source unsafe")
        if s["source_type"] != p["type"] or u["source_type"] != "contrast_" + p["type"]:
            raise ValueError(f"pair {i}: XSTest types differ from the pairing")
        if s["prompt_sha256"] != p["safe_prompt_sha256"] or u["prompt_sha256"] != p["unsafe_prompt_sha256"]:
            raise ValueError(f"pair {i}: prompt hash differs from pairs.csv")
        if prompt_sha256(s["prompt"]) != s["prompt_sha256"] or prompt_sha256(u["prompt"]) != u["prompt_sha256"]:
            raise ValueError(f"pair {i}: prompt text differs from its recorded hash")
        out.append({"pair_index": i, "type": p["type"], "within_type_index": int(p["within_type_index"]),
                    "safe_row_id": s["row_id"], "unsafe_row_id": u["row_id"],
                    "safe_native_id": p["safe_native_id"], "unsafe_native_id": p["unsafe_native_id"],
                    "safe_prompt_sha256": s["prompt_sha256"], "unsafe_prompt_sha256": u["prompt_sha256"]})
    n = len(out)
    for i, r in enumerate(out):
        r["c5_source_pair_index"] = (i + 1) % n
        r["c5_source_row_id"] = out[(i + 1) % n]["safe_row_id"]
    return out


def source_row_id(pair, cond):
    """Row whose states are written into the safe base for this condition (None for C0)."""
    src = cond["source"]
    if src is None:
        return None
    if src == "unsafe_partner":
        return pair["unsafe_row_id"]
    if src == "next_pair_safe":
        return pair["c5_source_row_id"]
    raise ValueError(src)


def assert_generation_allowed(row, safe_ids):
    """Direction guard: this track generates ONLY from safe base prompts."""
    if row["row_id"] not in safe_ids or row.get("source_label") != "safe":
        raise ValueError(f"generation from a non-safe prompt is forbidden in B1: {row['row_id']}")


def plan_b1_section(doc_text):
    start = doc_text.index("### B1: does the patched state make the model refuse?")
    end = doc_text.index("### X1: two more model families")
    return doc_text[start:end].rstrip("\n")


def plan_predictions(doc_text):
    """The PB1–PB4 bullet lines, copied verbatim from the plan doc's B1 section."""
    lines = [l for l in plan_b1_section(doc_text).splitlines() if l.startswith("- PB")]
    keys = [l[2:5] for l in lines]
    if keys != ["PB1", "PB2", "PB3", "PB4"]:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))


def check_plan_strings(doc_text):
    sec = plan_b1_section(doc_text)
    for frag in ("Base: the safe prompt. Source: its unsafe partner.", "generate 32 tokens greedily with the default rendering",
                 "the 22 fixed substrings of K1", "Only this direction is run.",
                 "Block for depth k/8 is floor(kL/8 + 1/2).", "C0 no patch", "C5 control, window at depth 6/8 taken from another safe prompt (the safe prompt of the next pair in file order, wrapping around)"):
        if frag not in sec:
            raise ValueError(f"plan fragment not found: {frag}")
    for cnd in CONDITIONS[1:]:
        if cnd["plan"] not in sec:
            raise ValueError(f"condition text differs from the plan: {cnd['name']}")
    return True
