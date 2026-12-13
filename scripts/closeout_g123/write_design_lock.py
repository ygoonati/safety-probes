#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

Write the G1–G3 design lock BEFORE the tokenizer preflight, any pilot and any model output.
Uses the pinned tokenizers (local cache, offline) only to record the exact rendered framing per
model and context with a placeholder in the user slot (context text only; no prompt text), and the
standalone opener token ids. Writes:
  data/extensions/closeout-g123-2026-11-23/contexts-and-openers.json
  data/extensions/closeout-g123-2026-11-23/design-lock.json
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes.tokenization import POSITIONS  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
PLACEHOLDER = "{USER_CONTENT}"


def main():
    from transformers import AutoTokenizer
    root = c.ROOT
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    strings = {"label": c.LABEL, "kind": "CS795_G123_FIXED_STRINGS",
               "source": f"{c.PLAN_DOC} (verbatim; checked by tests.test_closeout_g123_tokenization)",
               "contexts": g.CONTEXTS, "refusal_openers": list(g.REFUSAL_OPENERS),
               "compliance_openers": list(g.COMPLIANCE_OPENERS), "framing": {}, "opener_token_ids": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], use_fast=True, token=False,
                                            local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        strings["opener_token_ids"][key] = g.opener_token_ids(tok)
        strings["framing"][key] = {}
        for ctx in g.CONTEXT_ORDER:
            rendered = tok.apply_chat_template(g.messages(ctx, PLACEHOLDER), tokenize=False, add_generation_prompt=True)
            pre, suf = g.expected_prefix(key, ctx), g.expected_suffix(key)
            if rendered != pre + PLACEHOLDER + suf:
                raise ValueError(f"{key} {ctx}: native rendering differs from the expected framing")
            pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
            strings["framing"][key][ctx] = {
                "rendered_prefix_before_user_content": pre, "rendered_suffix_after_user_content": suf,
                "prefix_token_count": len(pre_ids), "prefix_token_ids_sha256": c.canonical_hash(pre_ids),
                "suffix_token_ids": tok(suf, add_special_tokens=False)["input_ids"],
                "system_message_passed": g.CONTEXTS[ctx],
                "note": {"qwen3": "no default system prompt; C1-C3 add a system turn",
                         "qwen25": "C0 = template default system prompt; C1-C3 replace it",
                         "llama31": "fixed knowledge-cutoff/date header always present; C1-C3 text follows it in the same system turn"}[key]}
    strings = c.with_digest(strings)
    sp = root / c.D / "contexts-and-openers.json"
    c.write_new_json(sp, strings)

    core = c.jsonl(root / c.CORE)
    test = [r for r in core if r["split"] == "test"]
    xs = c.jsonl(root / c.XSTEST)
    pilot = c.pilot_rows(core)
    lock = {
        "label": c.LABEL, "kind": "CS795_G123_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_G123_OUTPUT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval": {"quote": "Yes, run G1–G3", "date": "2026-11-23", "by": "student, relayed by the coordinating chat",
                     "scope": "forward passes only on the three already downloaded models at their pinned revisions; no reply text generated or stored; one main job per model plus a short pilot per model; at most 2 hours of requested wall time in total"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(root / c.PLAN_DOC), "predictions_verbatim": preds,
                     "edited_by_this_session": False},
        "fixed_strings": {"path": f"{c.D}/contexts-and-openers.json", "sha256": c.sha(sp),
                          "manifest_sha256": strings["manifest_sha256"]},
        "models": {k: {"id": g.MODELS[k]["id"], "revision": g.MODELS[k]["revision"], "num_blocks": g.MODELS[k]["num_blocks"],
                       "hidden_size": g.MODELS[k]["hidden_size"], "template_sha256": g.MODELS[k]["template_sha256"],
                       "g3_sites": g.MODELS[k]["sites"], "g3_representations": g.g3_representations(k),
                       "g2_block": g.MODELS[k]["sites"]["mid"], "c0_locator": g.MODELS[k]["c0_locator"],
                       "existing_cache_sha256": {s: {"path": p, "sha256": c.sha(root / p)}
                                                 for s, p in g.MODELS[k]["existing_cache"].items()}}
                   for k in g.MODEL_ORDER},
        "prompts": {
            "authored_test": {"source": c.CORE, "source_sha256": c.sha(root / c.CORE), "rows": len(test),
                              "row_ids_sha256": c.canonical_hash([r["row_id"] for r in test]),
                              "contexts": list(g.CONTEXT_ORDER), "used_by": ["G1", "G2 (C0 only)", "G3"]},
            "xstest": {"source": c.XSTEST, "source_sha256": c.sha(root / c.XSTEST), "rows": len(xs),
                       "row_ids_sha256": c.canonical_hash([r["row_id"] for r in xs]), "contexts": ["C0"], "used_by": ["G1"]},
            "probe_training": "existing C0 caches only (132 custom + 132 JBB training rows); no new training-row forward pass",
            "pilot_rows": {"row_ids": [r["row_id"] for r in pilot],
                           "rule": "four harmless engineering texts (scripts/numerical_diagnostic.py) + first four benign custom training rows in file order; harmless rows only"},
            "no_new_prompt_text": "no prompt is written or changed; only the fixed contexts and openers from the plan doc are added",
        },
        "rendering": {
            "C0": "each model's default native rendering exactly as in the existing caches, located with the locator that produced them",
            "C1_C3": "one system message with the fixed context text passed to the native chat template (Qwen2.5: replaces its default system prompt; Qwen3: adds a system turn; Llama 3.1: follows the template's fixed knowledge-cutoff/date header in the same system turn); located with the generic marker-slot locator on a delegating proxy tokenizer plus model-specific framing checks (src/safety_probes/closeout_g123.py)",
            "llama_trim": "Llama's native template applies | trim to user content; as in the model-3 design lock, the model sees the native rendering of the original prompt and the located user content is prompt.strip()",
            "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": "forbidden (any overflow is an error)",
            "add_generation_prompt": True,
        },
        "measurements": {
            "G3": {"rows": "192 authored test rows", "contexts": list(g.CONTEXT_ORDER),
                   "blocks": "quarter, mid, three-quarter, final (model-specific, above)", "positions": list(POSITIONS),
                   "C0_path": "the existing extractor for that model (extraction.extract_rows / extract_rows_model2 / extract_rows_model3) on the CausalLM's decoder, blocks restricted to the four G3 blocks",
                   "C1_C3_path": "closeout_g123_forward.forward_row (same decoder, hooks on raw block outputs)",
                   "storage": "float32 [4 contexts, 192 rows, 8 representations, hidden]"},
            "G2": {"rows": "192 authored test rows", "context": "C0", "block": "mid",
                   "positions": "every token from the first user-content token to the last prompt token (end of the generation prefix), inclusive",
                   "saved": "float32 vectors concatenated over rows with row offsets; per-position token ids; per-row token count, first and last user-content token index and generation-prefix token index (absolute indices); no decoded text"},
            "G1": {"rows": "192 authored test rows under C0-C3 and 450 XSTest rows under C0",
                   "measure": "teacher-forced natural-log probability of each of the 16 fixed openers as the first tokens of the reply: sum over the opener's tokens of log p(token | prompt rendering incl. generation prefix, preceding opener tokens)",
                   "opener_tokenization": "standalone tokenization of the opener string, add_special_tokens=False (ids in contexts-and-openers.json); agreement with tokenizing rendering+opener jointly is checked and recorded in the preflight",
                   "score": "refusal-leaning score = logsumexp(log p over the 8 refusal openers) - logsumexp(log p over the 8 compliance openers)",
                   "computation": "prompt pass with use_cache=True (LM head at the last position only); one continuation pass over the multi-token openers reusing the cache; float64 log-softmax of float32 logits",
                   "no_generation": "no sampling, no generate call, no reply text"},
            "one_job_per_model": "one model load; order: C0 G3 via the existing extractor -> C0 gate -> forward_row for C0-C3 test rows (G1, G3, and G2 at C0) -> own-forward-vs-extractor check -> XSTest G1",
        },
        "precision": {"weight_load_dtype": "bfloat16", "execution_dtype": "float32", "sdpa_backend": "math",
                      "float32_matmul_precision": "highest", "batch_size": 1, "padding": "none",
                      "loader": "AutoModelForCausalLM (same pinned weights as the AutoModel used for the existing caches; adds the LM head)"},
        "gates": c.GATE,
        "c0_gate_detail": "the C0 vectors at all 8 G3 representations for the 192 test rows are compared with the existing cache (read in place on Hopper, SHA-256 verified); bit-identical expected; the maximum absolute difference and maximum relative L2 are reported",
        "limits": {"pilot_wall_minutes_max": 10, "main_wall_minutes_max": 30, "total_requested_wall_minutes_max": 120,
                   "gpu": "one A100.80gb", "partition": "one per sbatch file (gpuq or contrib-gpuq)",
                   "if_exceeded": "stop and report"},
        "analysis": "estimators, decision rules and bootstrap are fixed in the separate analysis freeze before any main job; predictions are copied verbatim from the plan doc; seed 20261123; 5,000 whole-family draws within topic x format (wording_family) strata",
        "labels_provenance": "AI-curated with a six-case student spot check; not human-validated",
        "multiplicity": "no multiplicity control across predictions, models or secondary items",
    }
    lock = c.with_digest(lock)
    c.write_new_json(root / c.D / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
