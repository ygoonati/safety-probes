#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X12 extraction (forward passes only) of AI-written, AI-checked harmless style-ladder (register-only)
variants on up to six models; does not replace any frozen result. Adapted from scripts/conference_x7/write_design_lock.py.

Write the design lock after the inputs, and before the tokenizer preflight, the release and any job. Records the plan's
X12 section hash and predictions PS1-PS3 verbatim, the GPU-budget approval verbatim, input hashes (variants, drops,
requests, reference vectors), code hashes, models/revisions/blocks, weight identities, features, the gate, the limits,
the deviations; the analysis script's SHA-256 is recorded separately after this lock (X12 deviation, see 'analysis').
Writes data/extensions/conference-x12-2026-12-11/design-lock.json.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x12_common as c  # noqa: E402
from make_release import code_files  # noqa: E402

APPROVAL = ("**GPU budget.** The student explicitly approved, on December 10 at 23:50 EST, exceeding the six-hour course GPU "
            "budget for these tracks, on the condition that everything finishes by 10:00 EST.")


def main():
    root = c.ROOT
    dd = root / c.D
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    sec = c.x12_section(doc)
    if APPROVAL not in doc:
        raise SystemExit("GPU-budget approval not found verbatim in the plan")
    preds = {l[2:].split(":")[0]: l for l in sec.splitlines() if l.startswith("- PS")}
    if list(preds) != [f"PS{i}" for i in range(1, 4)]:
        raise SystemExit(f"X12 prediction lines differ: {list(preds)}")
    rules = doc[doc.index("## Rules that bind every track"):doc.index("## Shared setup")].rstrip("\n")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    if c.sha(dd / "requests.jsonl") != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from the inputs summary")
    if c.sha(root / c.VARIANTS) != summ["new_rows"]["sha256"] or c.sha(root / c.DROPS) != summ["new_rows"]["drops_sha256"]:
        raise SystemExit("variants.jsonl or drops.json differs from the inputs summary")
    for m, v in summ["reference_vectors"].items():
        if c.sha(dd / f"ref-vectors-{m}.npz") != v["sha256"]:
            raise SystemExit(f"{m}: reference vectors differ from the inputs summary")
    ana = None  # X12 deviation: the analysis script is written while the jobs wait (see "analysis" below)
    locks = {t: c.read_json(root / p) for t, p in c.TRACK_LOCK.items()}
    models = {}
    for m in c.MODEL_ORDER:
        t = c.TRACK[m]
        src = locks[t]["model"] if t == "x6" else locks[t]["models"][m]
        models[m] = {"id": src["id"], "revision": src["revision"], "track": t, "track_design_lock": c.TRACK_LOCK[t],
                     "track_design_lock_manifest_sha256": locks[t]["manifest_sha256"], "blocks_quarter_middle": list(c.BLOCKS[m]),
                     "collected_features_for_gate": f"{c.COLLECTED[m]}/features.npz",
                     "time_limit_minutes": c.TIME_LIMIT_MINUTES[m], "host_memory": c.MEM[m]}
    nd = root / c.NEW_D
    n_new = summ["new_rows"]["rows"]
    lock = {
        "label": c.LABEL, "kind": "CS795_X12_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_ANY_X12_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "EXPLORATORY_POSTHOC_2026-12-10",
        "approval": {"plan_record_verbatim": APPROVAL,
                     "reading": "the student approved exceeding the six-hour course GPU budget for the overnight tracks X8-X12, on condition "
                                "that everything finishes by 10:00 EST on December 11; elapsed GPU seconds are recorded and reported",
                     "not_covered": "pushing, publishing or submitting anything; any harmful text; touching any job not named cs795-x12-*"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256_now": c.sha(root / c.PLAN_DOC), "x12_section_sha256": c.canonical_hash(sec),
                     "rules_section_sha256": c.canonical_hash(rules), "x12_predictions_verbatim": preds, "edited_by_this_session": False},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_REF + n_new,
                   "new_rows": n_new, "rows_by_k": summ["new_rows"]["rows_by_k"], "families": summ["new_rows"]["families"],
                   "inputs_summary_manifest_sha256": summ["manifest_sha256"],
                   "variants": {"path": c.VARIANTS, "sha256": c.sha(root / c.VARIANTS)},
                   "drops": {"path": c.DROPS, "sha256": c.sha(root / c.DROPS)},
                   "families_file": {"path": f"{c.NEW_D}/families.jsonl", "sha256": c.sha(nd / "families.jsonl")},
                   "readme": {"path": f"{c.NEW_D}/README.md", "sha256": c.sha(nd / "README.md")},
                   "build_script": {"path": "scripts/exploratory_1210/x12_build_variants.py",
                                    "sha256": c.sha(root / "scripts/exploratory_1210/x12_build_variants.py")},
                   "provenance": summ["new_rows"]["provenance"]},
        "reference": {"rule": c.REF_RULE, "row_ids": summ["reference_rows"]["row_ids"],
                      "vectors_sha256": {m: v["sha256"] for m, v in summ["reference_vectors"].items()},
                      "vectors_source": {m: {"file": v["source"], "sha256": v["source_sha256"]} for m, v in summ["reference_vectors"].items()}},
        "models": models,
        "weights_identity": {t: {"path": p, "sha256": c.sha(root / p)} for t, p in c.WEIGHTS_IDENTITY.items()},
        "extraction": {
            "code": "scripts/conference_x12/x12_job.py (= x7_job.py with names, labels and the row set changed) orders rows, checks the gate "
                    "and saves; the per-row extraction, locators and loaders are the released code of P2 (qwen3, qwen25, llama31), X1 "
                    "(phi4mini, granite33) and X6 (qwen25_14b), copied byte for byte into the release and imported unchanged, as in X7",
            "features": list(c.FEATURES), "blocks": {m: list(b) for m, b in c.BLOCKS.items()},
            "used_by_the_analysis": "middle block: mean_user (pooled; primary) and lut (secondary)",
            "output": f"features.npz: features float32 [{c.N_REF + n_new}, 2, 5, hidden], row_ids, sets ('ref' then 'sl'), prompt_sha256, token_count, "
                      "first_user_token_index, user_token_index, generation_token_index, n_user_tokens, blocks, feature_names (array names as X7); "
                      "gate.json; run.json (load and forward times, peak memory)",
            "row_order": "8 reference rows first (gate), then the X12 variants in variants.jsonl file order",
            "max_input_tokens": c.MAX_TOKENS, "truncation": "forbidden", "no_generation": True},
        "gate": c.GATE,
        "analysis_gate": "before scoring: the stored pooled (middle|mean_user) hard-case AUROCs of arms A and D of every model (X5 results for "
                         "five models, X6 for qwen25_14b; the X4-X7 reference values) are reproduced from the stored features",
        "limits": c.LIMITS,
        "deviations": [
            "Jobs run on A100 80GB only (contrib-gpuq and gpuq), not on contrib-H100 or contrib-B200 that the plan also lists: the in-job "
            "gate requires features bit-identical to reference rows extracted on A100 80GB, which a different GPU architecture is not "
            "expected to reproduce.",
            "No GPU ceiling or wave rule (X7 had 1,800 s): the plan records the student's approval to exceed the course budget by the "
            "deadline; time limits are 10 minutes per job (15 for qwen25_14b, 128 GB host memory as X6/X7); X7 jobs took 67-177 s for 440 rows.",
            "features.npz 'sets' values are 'ref' and 'sl' (X7: 'ref' and 'mr'; X10: 'dr').",
            "Pipeline copied from scripts/conference_x10 (X10's copy of X7) with names, paths, row prefix (sl-) and k-set (1, 3, 5) changed; the analysis script is fixed after the lock (see analysis.timing).",
            "The batch file names partition contrib-gpuq; each submit line passes its own --partition."],
        "analysis": {"script": c.ANALYSIS_SCRIPT, "sha256": None, "output": "runs/exploratory-2026-12-10/x12-style-ladder/results.json",
                     "timing": "X12 deviation from X10: to submit early, the analysis script is written and dry-run AFTER this lock and while the "
                               "jobs wait; its SHA-256 is recorded in data/extensions/conference-x12-2026-12-11/analysis-script-sha256.txt and its "
                               "dry-run in analysis-dry-run.json BEFORE any X12 feature file is copied to the laptop or read",
                     "must_not_change_after_real_features": True},
        "code_sha256": {dst: c.sha(root / src) for dst, src in sorted(code_files().items())},
        "labels_provenance": "existing quartets AI-curated with a six-case student spot check; X12 variants AI-written and AI-checked; nothing human-validated",
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
