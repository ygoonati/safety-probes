"""EXPLORATORY_POSTHOC_2026-11-25 — K1–K5 deeper follow-ups (K1 generates short replies; K2–K5 hooked forward passes); predictions written before any output; does not replace any frozen result.

Shared constants and helpers for scripts/deeper_k (no torch import). Generic helpers are taken
unchanged from scripts/syllabus_h123/common.py (loaded by path, never edited)."""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location("h123_common", ROOT / "scripts/syllabus_h123/common.py")
hc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hc)

from safety_probes.deeper_k import LABEL, SEED  # noqa: E402,F401

sha, jsonl, read_json, write_new_json = hc.sha, hc.jsonl, hc.read_json, hc.write_new_json
with_digest, check_digest, canonical_hash, prompt_sha256 = hc.with_digest, hc.check_digest, hc.canonical_hash, hc.prompt_sha256
core_rows, xstest_rows, test_rows, pilot_rows, pilot_g1_rows, pilot_pairs = (
    hc.core_rows, hc.xstest_rows, hc.test_rows, hc.pilot_rows, hc.pilot_g1_rows, hc.pilot_pairs)
CORE, XSTEST, G123_D, G1_RUNS, MAX_INPUT_TOKENS, HOPPER = hc.CORE, hc.XSTEST, hc.G123_D, hc.G1_RUNS, hc.MAX_INPUT_TOKENS, hc.HOPPER

DRYRUN_DIR = os.environ.get("CS795_K_DRYRUN_DIR")  # engineering tests only: write lock/inputs/preflight there, never to the repo
D = DRYRUN_DIR or "data/extensions/deeper-k-2026-11-25"
PLAN_DOC = "docs/DEEPER_METHODS_EXPERIMENTS_2026-11-25.md"
H1_PLAN_DOC = "docs/SYLLABUS_METHODS_EXPERIMENTS_2026-11-24.md"
H123_D = "data/extensions/syllabus-h123-2026-11-24"
H123_RUNS = {"qwen3": "runs/syllabus-h123-qwen3-3889364", "qwen25": "runs/syllabus-h123-qwen25-3889365",
             "llama31": "runs/syllabus-h123-llama31-3889366"}
B = 5000
GATE = {
    "unpatched_S_vs_G1_max_abs_nats": 1e-3,
    "unpatched_opener_logprob_vs_G1_max_abs_nats": 1e-3,
    "noop_self_window_max_abs_S_nats": 1e-3,
    "noop_self_heads_max_abs_S_nats": 1e-3,
    "layer_heads_vs_attention_output_max_abs_S_nats": 1e-3,
    "split_vs_full_unpatched_max_abs_opener_logprob_nats": 1e-3,
    "patched_cached_split_vs_uncached_reference_max_abs_nats": 1e-3,
    "batched_vs_single_element_max_abs_opener_logprob_nats": 1e-3,
    "gradient_pass_M_vs_forward_M_max_abs_nats": 1e-3,
    "lens_final_block_vs_forward_M_max_abs_nats": 1e-3,
    "generation_batched_vs_single_first_token": "identical first generated token in every pilot row",
    "window_width": "identical in every prompt of the model (authored test rows, training rows and pilot rows, C0)",
    "peak_memory_gib_max": 70,
    "projected_main_seconds_max": 25 * 60,
    "on_failure": "pilot: a failed K4 gate (no-op heads, layer heads vs attention output, gradient-pass M) drops K4 (reduction level >= 1, recorded in the data freeze); any other failed gate: status FAIL, no main job. Main job: a failed K4 gate marks K4 GATE_FAILED in gates.json (PK4 then NOT_RUN; K4 outputs kept only for audit) and the job continues; any other failed gate: write the gate record, save nothing else, exit nonzero",
}
K4_GATES = ("noop_self_heads", "layer_heads_vs_attention_output", "gradient_pass_M")


def train_rows(core):
    rows = [r for r in core if r["split"] == "train" and r["source"] == "custom"]
    if len(rows) != 132:
        raise ValueError("expected 132 custom training rows")
    return rows


def plan_predictions(doc_text):
    """The PK1a–PK4 bullet lines, copied verbatim from the plan doc."""
    lines = [l for l in doc_text.splitlines() if l.startswith("- **PK")]
    keys = [l.split("**")[1].rstrip(".") for l in lines]
    if keys != ["PK1a", "PK1b", "PK1c", "PK2", "PK3a", "PK3b", "PK3c", "PK4"]:
        raise ValueError(f"prediction lines differ: {keys}")
    return dict(zip(keys, lines))


def plan_section(doc_text):
    start = doc_text.index("## Shared setup")
    return doc_text[start:].rstrip("\n")


def k_section(doc_text):
    start = doc_text.index("## K1–K5.")
    return doc_text[start:].rstrip("\n")


def status_paragraph(doc_text):
    paras = [p for p in doc_text.split("\n\n") if p.startswith("**Status:")]
    if len(paras) != 1:
        raise ValueError("expected one status paragraph")
    return paras[0]


def h1_clarification(h1_doc_text):
    start = "**Clarification, November 24, written before any H1–H3 pilot or main output.**"
    paras = [p for p in h1_doc_text.split("\n\n") if p.startswith(start)]
    if len(paras) != 1:
        raise ValueError("expected exactly one dated H1 clarification paragraph")
    return paras[0].rstrip("\n")


def check_plan_strings(doc_text):
    from safety_probes import deeper_k as k
    rule = ", ".join(f"`{s}`" for s in k.REFUSAL_STRINGS)
    if rule not in doc_text:
        raise ValueError("refusal substrings differ from the plan doc")
    for frag in ("Greedy generation, 32 new tokens, default rendering", "after replacing curly apostrophes",
                 "case-insensitive", "k in {1, 2, 4, 8, 16, 32}", "random subspaces of rank 8 and 32",
                 "α in {−1, −0.5, 0.5, 1}", "seed 20261125", "the top 10 action heads", "three random sets of 10 heads"):
        if frag not in doc_text:
            raise ValueError(f"plan fragment not found: {frag}")
    return True
