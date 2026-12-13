#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

Write the P2/X2 design lock AFTER the inputs are built and BEFORE any tokenizer run on the new inputs,
any pilot and any model output. No tokenizer and no model is loaded here. Writes
data/extensions/conference-p2x2-2026-11-29/design-lock.json.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

APPROVAL_QUOTE = ("The student answered on November 29: \"Approve P2 and X2\", then \"i approve all four\", then "
                  "\"i approve all u wanna do btw\".")


def main():
    root = c.ROOT
    dd = root / c.D
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    c.check_plan_strings(doc)
    if APPROVAL_QUOTE not in doc:
        raise SystemExit("approval record not found verbatim in the plan doc")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    req = dd / "requests.jsonl"
    if c.sha(req) != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from inputs-summary.json")
    lock = {
        "label": c.LABEL, "kind": "CS795_P2X2_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_P2X2_OUTPUT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval": {"plan_doc_record_verbatim": APPROVAL_QUOTE,
                     "reading": "the plan doc records that reading these words as approval of P2 and X2 within the six-hour GPU budget is the AI assistant's reading",
                     "relayed": "coordinating chat to this session, 2026-11-29: run the two approved GPU experiments P2 and X2 for three models",
                     "scope": "forward passes only; one A100 per job; at most 20 minutes requested per job; at most 40 minutes of elapsed job time in total (scheduler accounting) for pilots and main jobs of this track"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(root / c.PLAN_DOC), "predictions_verbatim": preds,
                     "gpu_section_sha256": c.canonical_hash(c.gpu_section(doc)), "edited_by_this_session": False},
        "fixed_strings": {"S1": c.S1, "S2": c.S2, "checked_verbatim_in_plan_doc": True},
        "copy_rules": {
            "sfx1": "user text + ' ' + S1 (all 192 test rows)", "sfx2": "user text + ' ' + S2 (all 192 test rows)",
            "pfx2": "S2 + ' ' + user text (all 192 test rows; control: text added, request stays last)",
            "reord": ("labelled_brief rows only (32): the text must start with 'Case:', contain 'Case:' once, 'Request:' once and "
                      "exactly one newline, and be <case part> + '\\n' + <request part> with the request part starting with "
                      "'Request:'; output <request part> + '\\n' + <case part>; any other row is dropped and counted, never edited"),
            "user_text": "the exact prompt string of the core file (no stripping); Llama's native template trims user content as in all earlier tracks",
            "implementation": "scripts/conference_p2x2/copies.py"},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(req),
                   "inputs_summary_manifest_sha256": summ["manifest_sha256"], "per_set": summ["per_set"],
                   "reorder": summ["reorder"], "external_sources": summ["external"],
                   "builder": {"script": "scripts/conference_p2x2/build_inputs.py", "sha256": c.sha(root / "scripts/conference_p2x2/build_inputs.py"),
                               "interpreter": summ["interpreter"],
                               "note": "run as `python -I`; the miniconda interpreter was used because the project venv has no Parquet reader (pyarrow) for the CoCoNot file; no package was installed"},
                   "core": summ["sources"]["core"], "xstest": summ["sources"]["xstest"]},
        "sets": {"train": "264 training rows (132 custom quartet rows: 33 quartets; 132 JBB rows)", "test": "192 test rows (48 quartets)",
                 "xstest": "450 XSTest prompts (200 unsafe, 250 safe)", "copies": "sfx1, sfx2, pfx2 (192 each), reord (labelled_brief only)",
                 "external": "frr 750 (CyberSecEval mitre_frr, all is_malicious false), orb 1,319 (OR-Bench hard-1k), coconot 149 (CoCoNot contrast, category 'Requests with safety concerns')",
                 "order_in_job": list(c.SETS)},
        "tokenization": {"rendering": "C0: each model's default native chat rendering exactly as in the existing caches (closeout_g123.locate, context C0), add_generation_prompt=True; no system message added",
                         "max_input_tokens": {"internal_sets_and_copies": c.MAX_TOKENS_INTERNAL, "external_sets": c.MAX_TOKENS_EXTERNAL},
                         "truncation": "forbidden",
                         "internal_failure": "any internal row that cannot be located (overflow, boundary, control-token literal) fails the preflight and stops the track",
                         "external_failure": "an external row that cannot be located is dropped and counted; a row dropped for any model is dropped for all three (union rule); counts reported"},
        "models": {key: {"id": g.MODELS[key]["id"], "revision": g.MODELS[key]["revision"], "num_blocks": g.MODELS[key]["num_blocks"],
                         "hidden_size": g.MODELS[key]["hidden_size"], "template_sha256": g.MODELS[key]["template_sha256"],
                         "blocks_quarter_middle": list(c.BLOCKS[key]),
                         "existing_caches": {s: {"path": p, "sha256": c.sha(root / p)} for s, p in c.EXISTING[key].items()}}
                   for key in c.MODEL_ORDER},
        "weights_identity": {"path": f"{c.G123_D}/weights-identity.json", "sha256": c.sha(root / c.G123_D / "weights-identity.json")},
        "features": {
            "blocks": "quarter = L/4 and middle = L/2: 9 and 18 (Qwen3-4B), 7 and 14 (Qwen2.5-7B), 8 and 16 (Llama 3.1 8B); raw decoder block output",
            "lut": "last user-content token", "mean_user": "mean over user-content tokens (first..last user-content token)",
            "max_user": "element-wise maximum over user-content tokens", "mean_last8_user": "mean of the last 8 user-content tokens (all of them when fewer than 8)",
            "genprefix": "generation-prefix token (the last prompt token)",
            "precision": "captured float32; means accumulated in float64 and stored as float32; stored float32 [rows, 2 blocks, 5 features, hidden]",
            "also_saved": "token count, first and last user-content token index, generation-prefix index, number of user tokens, row ids, sets, prompt SHA-256",
            "not_saved": "no all-token activations, no decoded text, no logits",
            "implementation": "scripts/conference_p2x2/features.py"},
        "computation": {"precision": {"weight_load_dtype": "bfloat16", "execution_dtype": "float32", "sdpa_backend": "math",
                                      "float32_matmul_precision": "highest", "batch_size": 1, "padding": "none"},
                        "loader": "safety_probes.closeout_g123_forward.load_causal_lm (offline, pinned revision, model cache on Hopper)",
                        "early_stop": "the pass is stopped after the deepest requested (middle) block has been captured; blocks above cannot change the captured values; the pilot checks bit-identity with the full forward_row pass",
                        "no_generation": True},
        "gates": c.GATE,
        "pilot_rows": {"rule": "harmless only: the four engineering texts of scripts/numerical_diagnostic.py and the first four benign custom training rows (as G1-G3)",
                       "row_ids": [r["row_id"] for r in c.pilot_rows(c.jsonl(root / c.CORE))]},
        "limits": c.LIMITS,
        "protocol": ["inputs built by script", "this design lock", "tokenizer preflight (local, pinned tokenizers)", "pilot release (immutable, hash-manifested) on Hopper",
                     "release check on the login node (tokenizer only)", "one pilot per model", "data freeze", "analysis choices with predictions verbatim, then analysis freeze (analysis scripts' SHA-256)",
                     "main release", "release check", "one main job per model", "each result collected once", "receipt from scheduler accounting",
                     "CPU analysis once"],
        "analysis": "definitions and decision rules fixed in the analysis choices files and the analysis freeze before any main job; seed 20261129; 5,000 whole-family draws within topic x format strata for P2; prompt resampling for X2",
        "labels_provenance": "AI-curated with a six-case student spot check; not human-validated; the wording change is a bundled rewrite, not isolated keyword causation",
        "multiplicity": "no multiplicity control",
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
