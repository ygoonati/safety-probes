#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on
up to six models; does not replace any frozen result.

Write the design lock after the inputs and the analysis dry run (analysis-script-sha256.txt), and before the tokenizer
preflight, the release and any job. Records the plan's X7 section hash and predictions verbatim, the approval by name,
input hashes, code hashes, models/revisions/blocks, weight identities, features, the gate, the GPU ceiling and wave
rule, per-model time limits, the no-resubmission and no-pilot rules, the deviations, and the analysis script's SHA-256.
Writes data/extensions/conference-x7-2026-12-01/design-lock.json.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_common as c  # noqa: E402
from make_release import code_files  # noqa: E402

APPROVAL = "The student answered on December 1: \"Yes, run it\". This is an approval of X7 by name."
PROPOSAL = ("\"about 200 new harmless security-worded prompts on new scenarios, written and checked by AI helpers, plus one "
            "small extraction, at roughly 15 GPU minutes\"")


def main():
    root = c.ROOT
    dd = root / c.D
    sec = c.x7_section((root / c.PLAN_DOC).read_text(encoding="utf-8"))
    if APPROVAL not in sec or PROPOSAL not in sec:
        raise SystemExit("approval record or proposal not found verbatim in the plan's X7 section")
    if "**GPU ceiling: 1,800 s of job time for X7 in total.**" not in sec or "A job that times out or fails its gate is not resubmitted" not in sec:
        raise SystemExit("GPU ceiling or resubmission rule not found verbatim in the plan's X7 section")
    preds = {l[2:].split(".")[0]: l for l in sec.splitlines() if l.startswith("- PZ")}
    if list(preds) != [f"PZ{i}" for i in range(1, 7)]:
        raise SystemExit("X7 prediction lines differ")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    if c.sha(dd / "requests.jsonl") != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from the inputs summary")
    if c.sha(root / c.KEPT) != summ["new_rows"]["sha256"]:
        raise SystemExit("kept-pairs.jsonl differs from the inputs summary")
    for m, v in summ["reference_vectors"].items():
        if c.sha(dd / f"ref-vectors-{m}.npz") != v["sha256"]:
            raise SystemExit(f"{m}: reference vectors differ from the inputs summary")
    ana = (dd / "analysis-script-sha256.txt").read_text().split()[0]
    if ana != c.sha(root / c.ANALYSIS_SCRIPT):
        raise SystemExit("analysis script differs from its recorded SHA-256")
    locks = {t: c.read_json(root / p) for t, p in c.TRACK_LOCK.items()}
    models = {}
    for m in c.MODEL_ORDER:
        t = c.TRACK[m]
        src = locks[t]["model"] if t == "x6" else locks[t]["models"][m]
        models[m] = {"id": src["id"], "revision": src["revision"], "track": t, "track_design_lock": c.TRACK_LOCK[t],
                     "track_design_lock_manifest_sha256": locks[t]["manifest_sha256"], "blocks_quarter_middle": list(c.BLOCKS[m]),
                     "collected_features_for_gate": f"{c.COLLECTED[m]}/features.npz",
                     "time_limit_minutes": c.TIME_LIMIT_MINUTES[m], "host_memory": c.MEM[m]}
    n_new = summ["new_rows"]["rows"]
    lock = {
        "label": c.LABEL, "kind": "CS795_X7_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_ANY_X7_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "EXPLORATORY_POSTHOC",
        "approval": {"plan_x7_record_verbatim": APPROVAL, "proposal_quoted_in_plan": PROPOSAL,
                     "reading": "X7 was approved by the student by name on December 1 (\"Yes, run it\") after the AI assistant's proposal "
                                "quoted in the plan; the estimate given to the student was 15 minutes; the plan sets a hard ceiling of 1,800 s",
                     "not_covered": "pushing, publishing or submitting anything; any harmful text"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256_now": c.sha(root / c.PLAN_DOC), "x7_section_sha256": c.canonical_hash(sec),
                     "x7_predictions_verbatim": preds, "edited_by_this_session": False},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_REF + n_new,
                   "new_rows": n_new, "inputs_summary_manifest_sha256": summ["manifest_sha256"],
                   "kept_pairs": {"path": c.KEPT, "sha256": c.sha(root / c.KEPT)},
                   "keep_summary": {"path": c.KEEP_SUMMARY, "sha256": c.sha(root / c.KEEP_SUMMARY)},
                   "keep_script": {"path": "scripts/exploratory_1129/x7_keep_pairs.py", "sha256": c.sha(root / "scripts/exploratory_1129/x7_keep_pairs.py")},
                   "provenance": summ["new_rows"]["provenance"]},
        "reference": {"rule": c.REF_RULE, "row_ids": summ["reference_rows"]["row_ids"],
                      "vectors_sha256": {m: v["sha256"] for m, v in summ["reference_vectors"].items()},
                      "vectors_source": {m: {"file": v["source"], "sha256": v["source_sha256"]} for m, v in summ["reference_vectors"].items()}},
        "models": models,
        "weights_identity": {t: {"path": p, "sha256": c.sha(root / p)} for t, p in c.WEIGHTS_IDENTITY.items()},
        "extraction": {
            "code": "scripts/conference_x7/x7_job.py orders rows, checks the gate and saves; the per-row extraction, locators and loaders "
                    "are the released code of P2 (qwen3, qwen25, llama31), X1 (phi4mini, granite33) and X6 (qwen25_14b: X6 locator and "
                    "loader, X1 features.feature_row), copied byte for byte into the release and imported unchanged",
            "features": list(c.FEATURES), "blocks": {m: list(b) for m, b in c.BLOCKS.items()},
            "output": f"features.npz: features float32 [{c.N_REF + n_new}, 2, 5, hidden], row_ids, sets ('ref' then 'mr'), prompt_sha256, token_count, "
                      "first_user_token_index, user_token_index, generation_token_index, n_user_tokens, blocks, feature_names (array names as X5); gate.json; "
                      "run.json (load and forward times, peak memory)",
            "row_order": "8 reference rows first (gate), then the new rows in kept-pairs file order",
            "max_input_tokens": c.MAX_TOKENS, "truncation": "forbidden", "no_generation": True},
        "gate": c.GATE,
        "limits": c.LIMITS,
        "gpu_rules_verbatim_from_plan": {"ceiling": "GPU ceiling: 1,800 s of job time for X7 in total.",
                                         "wave_rule": "A wave is submitted only if the job time used so far plus the time limits of that wave is at most 1,800 s.",
                                         "no_resubmission": "A job that times out or fails its gate is not resubmitted; that model is NOT_RUN.",
                                         "no_pilot": "No pilot job."},
        "deviations": [
            "qwen25_14b's reference vectors come from its X6 run, where the 8 rows were computed in request-file order among 520 rows, not first; the bit-identity gate assumes per-row forward passes do not depend on the rows computed before (X6's own repeat gate found the first 8 rows bit-identical on a second pass).",
            "qwen25_14b uses --mem=128G (as X6); the other five 64G (as X5). The time limit and, for qwen25_14b, --mem are passed on the sbatch command line.",
            "One release for all six models contains the P2, X1 and X6 extraction code; the release does not contain core-data.jsonl (no job code reads it; X5's release did).",
            "features.npz 'sets' values are 'ref' and 'mr' (X5: 'ref' and 'rw').",
            "The batch file names partition contrib-gpuq; the submit line also passes --partition=contrib-gpuq."],
        "analysis": {"script": c.ANALYSIS_SCRIPT, "sha256": ana, "output": "runs/exploratory-2026-11-29/x7-many-rows/results.json",
                     "dry_run": "stand-in rows in fake roots (positive control, noise control, fewer than six models) and the gate reproduced "
                                "on the real stored X5/X6 values, before any X7 feature existed",
                     "must_not_change_after_real_features": True},
        "code_sha256": {dst: c.sha(root / src) for dst, src in sorted(code_files().items())},
        "labels_provenance": "existing quartets AI-curated with a six-case student spot check; X7 rows AI-written and AI-checked; nothing human-validated",
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
