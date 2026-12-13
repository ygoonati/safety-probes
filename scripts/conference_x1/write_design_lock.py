#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Write the X1 design lock AFTER the model choice and the inputs, and BEFORE the tokenizer preflight on the inputs,
any pilot and any model output. Also writes weights-identity.json from the anonymous download record.
No model is loaded here. Writes data/extensions/conference-x1-2026-11-29/{weights-identity.json,design-lock.json}.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402

APPROVAL_QUOTE = ("The student answered on November 29: \"Approve P2 and X2\", then \"i approve all four\", then "
                  "\"i approve all u wanna do btw\".")
SCRIPTS = ("choose_models.py", "download_weights.py", "common.py", "locate.py", "build_inputs.py", "write_design_lock.py",
           "preflight.py", "features.py", "run_job.py", "make_release.py", "write_freezes.py", "write_receipt.py",
           "hopper_pilot.sbatch", "hopper_main.sbatch")


def model_choice_summary(choice):
    recs = {r["repo"]: r for r in choice["records"]}
    out = []
    for repo in choice["candidates_in_order"]:
        r = recs.get(repo)
        if r is None:
            out.append({"repo": repo, "outcome": "not evaluated: two models had already passed"})
        elif r.get("passes_login_node_checks"):
            out.append({"repo": repo, "outcome": "CHOSEN (login-node checks passed; the pilot is the real test of criterion ii)",
                        "revision": r["revision"], "gated": r["gated"], "config_class": r["config_class"],
                        "causal_lm_class": r["causal_lm_class"], "num_hidden_layers": r["num_hidden_layers"],
                        "hidden_size": r["hidden_size"], "template_sha256_canonical": r["template_sha256_canonical"],
                        "custom_code_files_in_repo_not_used": r["has_custom_code_files"]})
        else:
            out.append({"repo": repo, "outcome": f"SKIPPED: {r.get('criterion_failed')}", "error": r.get("error")})
    return out


def main():
    root = c.ROOT
    dd = root / c.D
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    if APPROVAL_QUOTE not in doc:
        raise SystemExit("approval record not found verbatim in the plan doc")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    req = dd / "requests.jsonl"
    if c.sha(req) != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from inputs-summary.json")
    choice = c.read_json(dd / "model-choice-login-node.json")
    if [r for r in choice["chosen"]] != [c.MODELS[k]["id"] for k in c.MODEL_ORDER]:
        raise SystemExit("chosen models differ from common.MODELS")
    recs = {r["repo"]: r for r in choice["records"]}
    for k in c.MODEL_ORDER:
        m, r = c.MODELS[k], recs[c.MODELS[k]["id"]]
        if (r["revision"], r["num_hidden_layers"], r["hidden_size"], r["template_sha256_canonical"], r["model_type"]) != (
                m["revision"], m["num_blocks"], m["hidden_size"], m["template_sha256"], m["model_type"]):
            raise SystemExit(f"{k}: model record differs from common.MODELS")
    dl = c.read_json(dd / "weights-download.json")
    wid = {"label": c.LABEL, "kind": "CS795_X1_WEIGHTS_IDENTITY", "source": f"{c.D}/weights-download.json",
           "models": {}}
    for k in c.MODEL_ORDER:
        d = dl["models"][c.MODELS[k]["id"]]
        if d["revision"] != c.MODELS[k]["revision"]:
            raise SystemExit(f"{k}: downloaded revision differs")
        wid["models"][k] = {"id": c.MODELS[k]["id"], "revision": d["revision"],
                            "files": {n: f["blob"] for n, f in sorted(d["files"].items())},
                            "lfs_files_sha256_verified_at_download": d["lfs_files_verified"]}
    if not (dd / "weights-identity.json").exists():
        c.write_new_json(dd / "weights-identity.json", wid)
    elif c.read_json(dd / "weights-identity.json") != wid:
        raise SystemExit("weights-identity.json differs")
    lock = {
        "label": c.LABEL, "kind": "CS795_X1_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_X1_OUTPUT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "EXPLORATORY_POSTHOC",
        "approval": {"plan_doc_record_verbatim": APPROVAL_QUOTE,
                     "reading": "the plan doc records that reading these words as approval of P2, X2, B1 and X1 within the six-hour GPU budget is the AI assistant's reading",
                     "relayed": "coordinating chat to this session, 2026-11-29/30: carry out X1 as designed in the plan doc",
                     "scope": "forward passes only (no generation); one A100 80GB per job; at most 20 minutes requested per job; at most 40 minutes of elapsed job time in total for X1 (pilots and failed jobs included)"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(root / c.PLAN_DOC), "predictions_verbatim": preds,
                     "x1_section_sha256": c.canonical_hash(c.x1_section(doc)), "edited_by_this_session": False},
        "model_choice": {
            "rule": "first two, in the fixed order, that (i) are not gated, (ii) load in the existing cluster Python environment without any install, (iii) have a chat template with a user turn",
            "order": choice["candidates_in_order"],
            "procedure": "scripts/conference_x1/choose_models.py on the Hopper login node, anonymous (token=False, empty HF_HOME without a token file), config/tokenizer/template files only; no activation of any model existed",
            "record": {"path": f"{c.D}/model-choice-login-node.json", "sha256": c.sha(dd / "model-choice-login-node.json"),
                       "checked_at_utc": choice["checked_at_utc"], "software": choice["software"]},
            "outcome": model_choice_summary(choice),
            "real_test_of_ii": "the pilot job; if a pilot fails to load a model for a reason that is the model's or the environment's (not this code), that is recorded and the next candidate in order is taken (new design lock)"},
        "models": {k: {"id": c.MODELS[k]["id"], "revision": c.MODELS[k]["revision"], "num_blocks": c.MODELS[k]["num_blocks"],
                       "hidden_size": c.MODELS[k]["hidden_size"], "model_type": c.MODELS[k]["model_type"],
                       "causal_lm_class": c.MODELS[k]["causal_lm_class"], "template_sha256": c.MODELS[k]["template_sha256"],
                       "blocks_quarter_middle": list(c.BLOCKS[k]), "framing": {"prefix": c.MODELS[k]["prefix"], "suffix": c.MODELS[k]["suffix"],
                                                                               "close_token": c.MODELS[k]["close_token"],
                                                                               "generation_prefix": c.MODELS[k]["generation_prefix"]},
                       "fixed_date": c.MODELS[k]["fixed_date"]} for k in c.MODEL_ORDER},
        "weights_identity": {"path": f"{c.D}/weights-identity.json", "sha256": c.sha(dd / "weights-identity.json"),
                             "download_record_sha256": c.sha(dd / "weights-download.json")},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(req),
                   "inputs_summary_manifest_sha256": summ["manifest_sha256"], "per_set": summ["per_set"], "source": summ["source"],
                   "core": summ["core"]},
        "sets": {"train": "264 training rows: 132 custom training-quartet rows (33 quartets) + 132 JBB training rows (the JBB probe's training rows)",
                 "test": "192 test rows (48 quartets)", "copies": "sfx1, sfx2, pfx2 (192 each), reord (32 labelled_brief rows), byte-identical to P2's inputs",
                 "not_used": "xstest, frr, orb, coconot", "order_in_job": ["pilot (8 harmless rows, gate)"] + list(c.SETS)},
        "tokenization": {
            "rendering": "each model's native chat template, one user message, add_generation_prompt=True, no system message added (default rendering), as in the second- and third-model tracks",
            "granite_date": f"Granite 3.3's template inserts today's date (strftime_now) into its default system message; to keep every input identical across preflight, pilot and main job, strftime_now is bound to the fixed string '{c.GRANITE_FIXED_DATE}' (the date of the model-choice check) for every row. Pre-declared here; the rest of the default system message is the template's own.",
            "phi4_note": "Phi-4-mini's template appends EOS when add_generation_prompt is False, so the generic locator's prefix check cannot be used; the fixed framing is checked exactly instead (scripts/conference_x1/locate.py)",
            "max_input_tokens": c.MAX_TOKENS, "truncation": "forbidden",
            "failure": "any row that cannot be located fails the preflight and stops the track; no row is dropped"},
        "features": {
            "all_block": "raw output of every decoder block 1..L at the last user-content token (LUT) and at the generation-prefix token (the last prompt token); saved for the 264 training and 192 test rows (allblock.npz, second-model layout)",
            "pooled_blocks": "quarter = L/4 and middle = L/2: 8 and 16 (Phi-4-mini, 32 blocks), 10 and 20 (Granite 3.3 8B, 40 blocks)",
            "pooled": {"lut": "last user-content token", "mean_user": "mean over user-content tokens", "max_user": "element-wise maximum over user-content tokens",
                       "mean_last8_user": "mean of the last 8 user-content tokens (all when fewer)", "genprefix": "generation-prefix token"},
            "pooled_rows": "all 1,064 rows (train, test and the four copies); features.npz [rows, 2 blocks, 5 features, hidden] float32",
            "precision": "captured float32; means accumulated in float64 and stored as float32",
            "not_saved": "no all-token activations, no decoded text, no logits",
            "implementation": "scripts/conference_x1/features.py (compute_features copied unchanged from scripts/conference_p2x2/features.py)"},
        "computation": {"precision": {"weight_load_dtype": "bfloat16", "execution_dtype": "float32", "sdpa_backend": "math",
                                      "float32_matmul_precision": "highest", "batch_size": 1, "padding": "none"},
                        "loader": "transformers AutoModelForCausalLM, offline, pinned revision, trust_remote_code=False, token=False (scripts/conference_x1/run_job.load_causal_lm, same policy as closeout_g123_forward.load_causal_lm)",
                        "no_generation": True, "one_forward_pass_per_row": True},
        "gates": c.GATE,
        "pilot_rows": {"rule": "harmless only: the four engineering texts of scripts/numerical_diagnostic.py and the first four benign custom training rows (as G1-G3 and P2)",
                       "row_ids": [r["row_id"] for r in c.pilot_rows(c.jsonl(root / c.CORE))]},
        "limits": c.LIMITS,
        "protocol": ["model choice (login node, no weights)", "anonymous weight download at the pinned revisions", "inputs built by script",
                     "this design lock", "tokenizer preflight", "pilot release (immutable, hash-manifested) on Hopper",
                     "release check on the login node (tokenizer only)", "one pilot per model", "data freeze",
                     "analysis choices with predictions verbatim, then analysis freeze (analysis scripts' SHA-256), before any main job",
                     "main release", "release check", "one main job per model", "each result collected once", "receipt from sacct",
                     "CPU analysis once, after its gate on saved data from existing models"],
        "analysis": "definitions and decision rules fixed in runs/exploratory-2026-11-29/x1-new-models/analysis-choices.json and the analysis freeze before any main job; seed 20261129",
        "labels_provenance": "AI-curated with a six-case student spot check; not human-validated; the wording change is a bundled rewrite, not isolated keyword causation",
        "multiplicity": "no multiplicity control",
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
        "scripts_sha256": {f"scripts/conference_x1/{s}": c.sha(c.HERE / s) for s in SCRIPTS},
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
