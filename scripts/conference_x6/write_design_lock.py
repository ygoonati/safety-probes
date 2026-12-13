#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not
replace any frozen result.

Write the design lock after the inputs, the model choice, the weight download and the analysis dry run, and before the
tokenizer preflight, the release and any job. Records the plan's X6 section hash and predictions verbatim, the approval
reading, input hashes, code hashes, the model id/revision/blocks, the weight identity, features, the gate, the GPU limits,
the deviations, the memory and time expectations, and the analysis script's SHA-256.
Writes data/extensions/conference-x6-2026-12-01/design-lock.json.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_common as c  # noqa: E402
from make_release import code_files  # noqa: E402

APPROVAL = "\"u have all approval. keep working till ur satisfied and get max results.\""


def main():
    root = c.ROOT
    dd = root / c.D
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    sec = c.x6_section(doc)
    if APPROVAL not in doc or "The same reading of \"u have all approval" not in sec:
        raise SystemExit("approval record not found verbatim in the plan")
    preds = {l[2:].split(".")[0]: l for l in sec.splitlines() if l.startswith("- PU")}
    if list(preds) != [f"PU{i}" for i in range(1, 7)]:
        raise SystemExit("X6 prediction lines differ")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    if c.sha(dd / "requests.jsonl") != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from the inputs summary")
    choice = c.read_json(dd / "model-choice-login-node.json")
    key, m = c.MODEL_KEY, c.MODELS[c.MODEL_KEY]
    rec = choice["records"][0]
    if (choice["chosen"] != m["id"] or rec["revision"] != m["revision"] or rec["num_hidden_layers"] != m["num_blocks"]
            or rec["hidden_size"] != m["hidden_size"] or rec["template_sha256_canonical"] != m["template_sha256"]):
        raise SystemExit("model registry differs from the choice record")
    ident = c.read_json(dd / "weights-identity.json")
    if ident["models"][key]["revision"] != m["revision"]:
        raise SystemExit("weights identity revision differs")
    from safety_probes.closeout_g123 import MODELS as G
    if G["qwen25"]["template_sha256"] != m["template_sha256"]:
        raise SystemExit("template is not the qwen25 template")
    ana = (dd / "analysis-script-sha256.txt").read_text().split()[0]
    if ana != c.sha(root / c.ANALYSIS_SCRIPT):
        raise SystemExit("analysis script differs from its recorded SHA-256")
    n = rec["n_parameters"]
    lock = {
        "label": c.LABEL, "kind": "CS795_X6_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_ANY_X6_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "EXPLORATORY_POSTHOC",
        "approval": {"plan_record_verbatim": APPROVAL,
                     "reading": "this ran on the AI assistant's reading of the student's general approval of December 1 (recorded "
                                "under X5b and referred to by X6), NOT on an approval of X6 by name; the student did not name X6",
                     "relayed": "coordinating chat to this session, 2026-12-01: build and verify X6 up to, not including, job submission; "
                                "the coordinator decides about submission"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256_now": c.sha(root / c.PLAN_DOC), "x6_section_sha256": c.canonical_hash(sec),
                     "x6_predictions_verbatim": preds, "edited_by_this_session": False},
        "model_choice": {"record": f"{c.D}/model-choice-login-node.json", "sha256": c.sha(dd / "model-choice-login-node.json"),
                         "candidates_in_order": choice["candidates_in_order"], "chosen": choice["chosen"],
                         "not_evaluated": choice["not_evaluated"], "fit_rule_operationalised": choice["fit_rule_operationalised"],
                         "cluster_software_at_choice": choice["software"]},
        "model": {"key": key, "id": m["id"], "revision": m["revision"], "model_type": m["model_type"], "causal_lm_class": m["causal_lm_class"],
                  "n_parameters": n, "num_blocks": m["num_blocks"], "hidden_size": m["hidden_size"],
                  "blocks_quarter_middle": list(c.BLOCKS[key]), "block_rule": "X1 rule: quarter = L // 4, middle = L // 2 (L = 48)",
                  "template_sha256": m["template_sha256"], "same_tokenizer_and_template_as": "qwen25 (Qwen/Qwen2.5-7B-Instruct of P2/X4/X5)",
                  "framing": {"prefix": m["prefix"], "suffix": m["suffix"], "close_token": m["close_token"],
                              "generation_prefix": m["generation_prefix"]}},
        "weights_identity": {"path": f"{c.D}/weights-identity.json", "sha256": c.sha(dd / "weights-identity.json"),
                             "download_record": f"{c.D}/weights-download.json", "download_record_sha256": c.sha(dd / "weights-download.json"),
                             "total_bytes": ident["models"][key]["total_bytes"]},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_ROWS,
                   "sets": dict(c.N_SET), "inputs_summary_manifest_sha256": summ["manifest_sha256"],
                   "provenance": "authored rows: AI-curated quartets with a six-case student spot check; independent (X4) and rewrite (X5) rows: "
                                 "AI-written and AI-checked; nothing human-written or human-validated; no prompt edited"},
        "extraction": {
            "code": "scripts/conference_x6/x6_job.py orders rows, checks the gate and saves; per-row extraction is the released "
                    "scripts/conference_x1/features.feature_row (byte-for-byte copy, imported unchanged); locator scripts/conference_x6/locate.py "
                    "(copy of the X1 locator with the X6 model registry); loader x6_job.load_causal_lm (same policy and order as X1/P2)",
            "precision": c.RUNTIME_PROTOCOL, "precision_note": "as every earlier track: BF16 load, move to GPU, upcast to FP32, math SDPA, highest matmul precision",
            "features": list(c.FEATURES), "blocks": list(c.BLOCKS[key]),
            "output": "features.npz: features float32 [520, 2, 5, 5120], row_ids, sets ('authored', 'independent', 'rewrites'), prompt_sha256, "
                      "token_count, first_user_token_index, user_token_index, generation_token_index, n_user_tokens, blocks, feature_names; gate.json; run.json",
            "row_order": "request-file order; then the first 8 rows again", "max_input_tokens": c.MAX_TOKENS, "truncation": "forbidden",
            "no_generation": True, "not_run_for_this_model": "moved copies, all-block sweeps, behaviour"},
        "gate": c.GATE,
        "limits": c.LIMITS,
        "expectations_before_job": {
            "gpu_memory": f"float32 parameters {n * 4 / 2 ** 30:.1f} GiB; forward activations for <= 512 tokens with logits_to_keep=1 are < 1 GiB; "
                          "expected peak allocated about 56-59 GiB of 79.2 GiB (the BF16 -> FP32 upcast happens tensor by tensor on the GPU)",
            "host_memory": "BF16 checkpoint 29.5 GB loaded on the host before the move to the GPU; --mem=128G requested (X5 used 64G for <= 8B)",
            "time": "load: 29.5 GB at 15 GB / 287 s (X5 Qwen2.5-7B, December 1) = about 565 s worst case; at the 15.2 GB / 86 s read test "
                    "= about 170 s; forward passes for 528 rows roughly 2x the 7-8B models; expected total about 10-15 min of the 25 min limit"},
        "deviations": [
            "No pilot job (plan: recorded as a deviation from the earlier pilot-then-main pattern, as in X4 and X5).",
            "Gate differs from X5 by design (plan): no earlier features of this model exist, so the first 8 rows are repeated at the end instead of compared with collected vectors.",
            "Model-choice criterion (iv) 'fits one A100 80GB in float32' operationalised by the AI assistant as float32 parameter bytes <= 70 GiB.",
            "Locator: a copy of the X1 locator (fixed framing) for a Qwen2.5 model, not the P2 locator used for Qwen2.5-7B; boundaries are compared with the qwen25 preflights in the tokenizer preflight.",
            "--mem=128G instead of X5's 64G (host memory for a 29.5 GB BF16 checkpoint without accelerate installed).",
            "--time=00:25:00 and one job (plan's X6 limit), instead of X5's 6 minutes per job.",
            "features.npz 'sets' values are 'authored', 'independent', 'rewrites' (X5: 'ref', 'rw').",
            "The batch file names partition contrib-gpuq; the submit line also passes --partition=contrib-gpuq (plan's queue note)."],
        "analysis": {"script": c.ANALYSIS_SCRIPT, "sha256": ana, "dry_run": "stand-in rows in a scratch fake root with a planted positive control, "
                     "and a reproduction of x5_rewrite_direction.py's stored Qwen3-4B values from Qwen3-4B's stored features; before any X6 feature existed",
                     "output": "runs/exploratory-2026-11-29/x6-larger-model/results.json", "must_not_change_after_real_features": True},
        "code_sha256": {dst: c.sha(root / src) for dst, src in sorted(code_files().items())},
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
