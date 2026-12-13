#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-30 — X4: write the design lock after the inputs and before the tokenizer preflight and
any job. Records the plan's X4 section hash, input hashes, code hashes, models and revisions, blocks and features, the
gate, the no-pilot deviation, the partition and the GPU cap. Writes data/extensions/conference-x4-2026-11-30/design-lock.json.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x4_common as c  # noqa: E402
from make_release import code_files  # noqa: E402

APPROVAL = "\"you .fnish all of it urself or with a different helper chat. u have approval for all\""


def main():
    root = c.ROOT
    dd = root / c.D
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    sec = c.x4_section(doc)
    if APPROVAL not in sec:
        raise SystemExit("approval record not found verbatim in the plan's X4 section")
    preds = {l[2:].split(".")[0]: l for l in sec.splitlines() if l.startswith("- PI")}
    if list(preds) != ["PI1", "PI2", "PI3", "PI4"]:
        raise SystemExit("X4 prediction lines differ")
    summ = c.check_digest(c.read_json(dd / "inputs-summary.json"), "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN")
    if c.sha(dd / "requests.jsonl") != summ["requests_file"]["sha256"]:
        raise SystemExit("requests.jsonl differs from the inputs summary")
    import json
    p2 = json.loads((root / "data/extensions/conference-p2x2-2026-11-29/design-lock.json").read_text())
    x1 = json.loads((root / "data/extensions/conference-x1-2026-11-29/design-lock.json").read_text())
    models = {}
    for m in c.MODEL_ORDER:
        src = p2 if c.TRACK[m] == "p2x2" else x1
        models[m] = {"id": src["models"][m]["id"], "revision": src["models"][m]["revision"], "track": c.TRACK[m],
                     "track_design_lock_manifest_sha256": src["manifest_sha256"], "blocks_quarter_middle": list(c.BLOCKS[m]),
                     "collected_features_for_gate": f"{c.COLLECTED[m]}/features.npz"}
    lock = {
        "label": c.LABEL, "kind": "CS795_X4_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_ANY_X4_JOB",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "EXPLORATORY_POSTHOC",
        "approval": {"plan_x4_record_verbatim": APPROVAL,
                     "reading": "the plan doc records that reading this as approval of X4 and its extraction inside the six-hour GPU budget is the AI assistant's reading",
                     "relayed": "coordinating chat to this session, 2026-11-30: X4 extraction only; the coordinator runs the analysis"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256_now": c.sha(root / c.PLAN_DOC), "x4_section_sha256": c.canonical_hash(sec),
                     "x4_predictions_verbatim": preds, "edited_by_this_session": False},
        "inputs": {"requests_path": f"{c.D}/requests.jsonl", "requests_sha256": c.sha(dd / "requests.jsonl"),
                   "inputs_summary_manifest_sha256": summ["manifest_sha256"],
                   "kept_pairs": {"path": c.KEPT, "sha256": c.sha(root / c.KEPT)},
                   "keep_summary": {"path": c.KEEP_SUMMARY, "sha256": c.sha(root / c.KEEP_SUMMARY)},
                   "provenance": "132 AI-written, AI-checked harmless rewrite-pair rows (66 pairs: 33 from set s1, 33 from s2); not human-written, not human-reviewed; no prompt edited"},
        "reference": {"rule": c.REF_RULE, "row_ids": summ["reference_rows"]["row_ids"],
                      "vectors_sha256": {m: v["sha256"] for m, v in summ["reference_vectors"].items()},
                      "vectors_source": {m: {"file": v["source"], "sha256": v["source_sha256"]} for m, v in summ["reference_vectors"].items()}},
        "models": models,
        "weights_identity": {t: {"path": p, "sha256": c.sha(root / p)} for t, p in c.WEIGHTS_IDENTITY.items()},
        "extraction": {
            "code": "the released extraction code of P2 (scripts/conference_p2x2/features.py; safety_probes.closeout_g123.locate C0; closeout_g123_forward.load_causal_lm and RUNTIME_PROTOCOL) for qwen3, qwen25, llama31, and of X1 (scripts/conference_x1/features.py, locate.py, run_job.load_causal_lm and RUNTIME_PROTOCOL) for phi4mini, granite33, copied byte for byte into the release and imported unchanged; scripts/conference_x4/x4_job.py only orders rows, checks the gate and saves",
            "rendering": "as in P2 (default native rendering, C0) and X1 (default native rendering; Granite's strftime_now bound to 'November 30, 2026'; Phi-4-mini's fixed framing locator)",
            "features": list(c.FEATURES), "blocks": {m: list(b) for m, b in c.BLOCKS.items()},
            "output": "features.npz: features float32 [140, 2, 5, hidden], row_ids, sets ('ref' then 'ind'), prompt_sha256, token_count, first_user_token_index, user_token_index, generation_token_index, n_user_tokens, blocks, feature_names; gate.json; run.json",
            "row_order": "8 reference rows first (gate), then the 132 new rows in kept-pairs file order",
            "max_input_tokens": c.MAX_TOKENS, "truncation": "forbidden", "no_generation": True},
        "gate": c.GATE,
        "deviations": ["No separate pilot (recorded in the plan's X4 section): the code and environment are those of the completed P2 and X1 main jobs; the reference-row gate replaces the pilot.",
                       "Reference rows are 8 harmless test rows (rule above), not the earlier pilot rows, because four pilot rows (engineering texts) are in no collected features file.",
                       "The batch file names partition contrib-gpuq directly (the plan's queue note of November 30)."],
        "limits": c.LIMITS,
        "code_sha256": {dst: c.sha(root / src) for dst, src in sorted(code_files().items())},
        "labels_provenance": "existing quartets AI-curated with a six-case student spot check; new pairs AI-written and AI-checked; nothing human-validated",
        "frozen_probes": "runs/ai-curated-fit-2026-10-31/ is never refitted, replaced or rescored",
    }
    lock = c.with_digest(lock)
    c.write_new_json(dd / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
