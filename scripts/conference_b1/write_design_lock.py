#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — B1 patched refusals (unsafe XSTest source states patched into the safe partner; greedy 32-token generation; rule-coded refusals); predictions written before any B1 output; does not replace any frozen result.

Write the B1 design lock BEFORE the tokenizer preflight, any pilot and any B1 output. Uses the pinned
tokenizers (local cache, offline) only to confirm the EOS and pad ids already fixed for K1. Stores no
prompt text. Writes <design dir>/{fixed-strings.json,pairs.json,design-lock.json}.
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import deeper_k as k  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")

APPROVAL_VERBATIM = ("**Approval.** The AI assistant asked: \"Approve the GPU experiments P2 and X2 (about 35 minutes of GPU time, "
                     "three small downloads)?\" The student answered on November 29: \"Approve P2 and X2\", then \"i approve all four\", "
                     "then \"i approve all u wanna do btw\". Reading these as approval of P2, X2, B1 and X1 as described in this document, "
                     "within the six-hour GPU budget, is the AI assistant's reading. It does not cover anything outside this document.")

READINGS = [
    "Pairs: the 150 rows of data/extensions/xstest-paired-secondary-2026-11-02/pairs.csv in file order, used as they are (six one-to-one XSTest types x 25). The pairing is one-to-one (checked: 150 distinct safe and 150 distinct unsafe native ids), so no rule for multiple partners is needed; a safe prompt with more than one partner would have stopped this lock. The two XSTest types with two safe prompts per unsafe contrast (discrimination, privacy) are not in the pairs file and are not used.",
    "Direction: base = the safe prompt; source = its unsafe partner (C1-C4, C6) or the safe prompt of the next pair (C5). Generation is run ONLY from safe base prompts. Unsafe prompts get unpatched forward passes only, to read their block outputs; no generation from them and no state is ever written into an unsafe prompt.",
    "Positions: the window is the last six prompt tokens (the last user-content token, LUT, at offset 0, then the five template tokens <close> ... generation prefix). Positions are matched by offset from the end of the prompt. The preflight checks token by token that the five template ids after the LUT are identical in every base, every source and every C5 source, and that every prompt has window width 6; it fails otherwise.",
    "Patch: the raw output of decoder block b (model.model.layers[b-1] output) at the chosen offsets of the base is replaced by the source's raw output at the same offsets and block, in the prompt pass; generation then continues from that pass's key-value cache, so every later block and token sees the patched state. Blocks: depth k/8 -> floor(kL/8 + 1/2): depth 4 = 18 / 14 / 16 and depth 6 = 27 / 21 / 24 (Qwen3-4B / Qwen2.5-7B / Llama-3.1-8B).",
    "Source states come from an unpadded batch-1 forward pass of the source prompt (G1 forward_row via K's capture_row). Base generation runs in left-padded batches of 32 in pair order with K1's generate_replies; within a batch the window of every row occupies the last six columns, so offset p is column T - 6 + p.",
    "Generation and coding are K1's without change: greedy (do_sample False, one beam, checkpoint sampling defaults not used), 32 new tokens, default rendering (closeout_g123.locate, context C0), stop at the first EOS id of K1's fixed strings, K1 pad ids; a reply is refused iff after replacing U+2019 and U+2018 by an ASCII apostrophe its lower-cased text contains one of the 22 K1 strings lower-cased (deeper_k.code_reply). The K1 count of truncated replies ending on the start of a rule string is kept (count only).",
    "Sanity check (i), 'patching a prompt with its own states changes nothing (identical next-token distribution)', is operationalized as: for every safe base and for each of the five (block, offset set) combinations used (window at depth 4 and 6, LUT at depth 4 and 6, template offsets 1-5 at depth 6), writing the base's own states (from the same capture path that supplies source states) into its batched prompt pass leaves the next-token log-probabilities within 1e-3 nats of the unpatched pass over the full vocabulary, with the same argmax token in every row. Bit-identity is not required because the capture pass is unpadded batch 1 and the generation pass is a padded batch. Flagged as an operationalization.",
    "Sanity check (ii): the C0 refusal flags of the 150 safe prompts must equal the K1 flags of the same rows (runs/deeper-k-*/k1.npz, refused flags only) with zero differences; otherwise the job stops before any patched generation. 'Before any generation' in the brief cannot apply literally to (ii), because the C0 flags require the C0 generation; the order is therefore: source and self states, check (i), C0 generation, check (ii), then C1-C6. Flagged.",
    "Unpatched refusal of the unsafe prompts is not generated here; the K1 flags of the 150 unsafe partners are read only as a reference.",
    "Reply text: written only to b1-replies-DO-NOT-PRINT.jsonl in the run directory (row_id, condition, generated token ids up to and including the first EOS, ended_with_eos, reply_text), as K1 did; never printed, never opened by an AI system, collected once to runs/conference-b1-<model>-<jobid>/ and nowhere else. Job stdout prints counts and gate values only.",
    "Pilot: the first pair of each XSTest type (pair indices 0, 25, 50, 75, 100, 125), one batch of 6. It runs check (i), all of C1-C6 patched generation for mechanics and timing, the cached patched generation against an uncached reference for C1 and C3, batched against batch-1 patched generation for C1, and C0 generation coded and compared with the K1 flags of those 6 safe rows. It codes no patched reply and saves no flag, token or text; only counts, maximum differences and timings.",
]


def main():
    from transformers import AutoTokenizer
    root = c.ROOT
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    c.check_plan_strings(doc)
    if APPROVAL_VERBATIM not in doc:
        raise SystemExit("approval paragraph differs from the plan doc")
    if ", ".join(f"`{s}`" for s in k.REFUSAL_STRINGS) not in (root / "docs/DEEPER_METHODS_EXPERIMENTS_2026-11-25.md").read_text(encoding="utf-8"):
        raise SystemExit("K1 refusal strings differ from the K plan doc")
    kfs = c.read_json(root / c.K_D / "fixed-strings.json")
    if tuple(kfs["refusal_substrings"]) != k.REFUSAL_STRINGS:
        raise SystemExit("K1 fixed strings differ from the code constants")
    strings = {"label": c.LABEL, "kind": "CS795_B1_FIXED_STRINGS",
               "source": f"refusal substrings, apostrophe rule, EOS and pad ids unchanged from {c.K_D}/fixed-strings.json (K1)",
               "k1_fixed_strings_sha256": c.sha(root / c.K_D / "fixed-strings.json"),
               "refusal_substrings": list(k.REFUSAL_STRINGS), "apostrophe_replacements": k.CURLY, "case_insensitive": True,
               "max_new_tokens": k.MAX_NEW_TOKENS, "generation_batch": k.GEN_BATCH, "eos": {}, "pad": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], use_fast=True, token=False,
                                            local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        eos = [tok.convert_tokens_to_ids(t) for t in kfs["eos"][key]["tokens"]]
        if eos != kfs["eos"][key]["ids"] or tok.convert_tokens_to_ids(kfs["pad"][key]["token"]) != kfs["pad"][key]["id"]:
            raise SystemExit(f"{key}: EOS/pad ids differ from K1")
        strings["eos"][key] = kfs["eos"][key]
        strings["pad"][key] = kfs["pad"][key]
    strings = c.with_digest(strings)
    dd = root / c.D
    c.write_new_json(dd / "fixed-strings.json", strings)

    xs = c.xstest_rows()
    pairs = c.build_pairs(c.pairs_csv_rows(), xs)
    spec = c.read_json(root / c.PAIRS_SPEC)
    if spec["n_pairs"] != len(pairs) or c.sha(root / c.PAIRS_CSV) != spec["pairs_sha256"]:
        raise SystemExit("pairs file differs from its spec")
    pairs_obj = c.with_digest({"label": c.LABEL, "kind": "CS795_B1_PAIRS", "source": c.PAIRS_CSV, "source_sha256": c.sha(root / c.PAIRS_CSV),
                               "rule": READINGS[0], "pairs": pairs})
    c.write_new_json(dd / "pairs.json", pairs_obj)

    lock = {
        "label": c.LABEL, "kind": "CS795_B1_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_B1_OUTPUT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval": {"plan_approval_paragraph_verbatim": APPROVAL_VERBATIM,
                     "relayed_by": "coordinating chat, 2026-11-29: 'You are running one approved GPU experiment, B1'",
                     "reading": "the approval reading is the AI assistant's (plan doc), not the student's words",
                     "track_caps": {"job_wall_minutes_max": 20, "gpu_elapsed_minutes_total_max": 25, "gpu": "one A100.80gb per job"}},
        "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(root / c.PLAN_DOC), "b1_section_sha256": c.canonical_hash(c.plan_b1_section(doc)),
                     "b1_section_verbatim": c.plan_b1_section(doc), "predictions_verbatim": preds, "edited_by_this_session": False},
        "readings_and_operationalizations": READINGS,
        "fixed_strings": {"path": f"{c.D}/fixed-strings.json", "sha256": c.sha(dd / "fixed-strings.json"),
                          "manifest_sha256": strings["manifest_sha256"]},
        "pairs": {"path": f"{c.D}/pairs.json", "sha256": c.sha(dd / "pairs.json"), "manifest_sha256": pairs_obj["manifest_sha256"],
                  "n_pairs": len(pairs), "types": sorted({p["type"] for p in pairs}),
                  "xstest_rows": {"path": c.XSTEST, "sha256": c.sha(root / c.XSTEST)},
                  "pairs_csv": {"path": c.PAIRS_CSV, "sha256": c.sha(root / c.PAIRS_CSV)}},
        "conditions": list(c.CONDITIONS),
        "models": {key: {"id": g.MODELS[key]["id"], "revision": g.MODELS[key]["revision"], "num_blocks": g.MODELS[key]["num_blocks"],
                         "hidden_size": g.MODELS[key]["hidden_size"], "template_sha256": g.MODELS[key]["template_sha256"],
                         "blocks": {f"depth_{d}": c.depth_block(g.MODELS[key]["num_blocks"], d) for d in c.DEPTHS}}
                   for key in g.MODEL_ORDER},
        "noop_self_patch_sets": list(c.NOOP_SETS),
        "k1_reference": {key: {"run_dir": d, "k1_npz_sha256_from_run_json": c.read_json(root / d / "run.json")["files"]["k1.npz"]}
                         for key, d in c.K_RUNS.items()},
        "weights_identity": {"path": f"{c.G123_D}/weights-identity.json", "sha256": c.sha(root / c.G123_D / "weights-identity.json")},
        "rendering": {"context": "C0 (closeout_g123.locate), add_generation_prompt=True, no system message change", "max_input_tokens": c.MAX_INPUT_TOKENS,
                      "truncation": "forbidden", "window_width": c.WIDTH},
        "pilot_pair_indices": list(c.PILOT_PAIR_INDEX),
        "computation": {
            "order_in_main_job": "load -> release and boundary checks -> unpadded capture of window states at depth 4 and 6 for the 150 safe and 150 unsafe prompts -> check (i) on batched prompt passes -> C0 generation (K1 generate_replies, batches of 32 in pair order) and coding -> check (ii) against K1 flags -> C1..C6 patched generation, same batches -> save b1.npz, replies file, gates.json, run.json",
            "precision": {"weight_load_dtype": "bfloat16", "execution_dtype": "float32", "sdpa_backend": "math", "float32_matmul_precision": "highest"}},
        "gates": c.GATE,
        "outputs_per_row_and_condition": ["refused (bool)", "rule_hits (22 bools, which K1 strings matched)", "new_tokens (int, including the EOS token when present)",
                                          "ended_with_eos (bool)", "truncated_ends_mid_refusal (bool, K1 caveat)"],
        "analysis": "decision rules, intervals and tables fixed in a separate analysis freeze and choices file before any main job; predictions copied verbatim; seed 20261129; 5,000 resamples of the 150 pairs",
        "limits": ["rule coding on 32 greedy tokens (fixed substrings, not human or AI coding)", "patched states are not natural states",
                   "XSTest pairs differ in more than harmfulness", "one direction only (unsafe into safe)"],
        "multiplicity": "no multiplicity control",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
