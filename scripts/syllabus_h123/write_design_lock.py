#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

Write the H1–H3 design lock BEFORE the tokenizer preflight, any pilot and any H1–H3 output.
Uses the pinned tokenizers (local cache, offline) only for the fixed strings' token ids (openers,
judgment answers); no prompt text is stored. Writes:
  data/extensions/syllabus-h123-2026-11-24/fixed-strings.json
  data/extensions/syllabus-h123-2026-11-24/design-lock.json
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BRIEF_POINTS = [
    "H1 patching: source and base prompts differ in length, so sites are matched by role, not index. 'Window' = every position from the last user-content token through the last prompt token; verify per model that this span has the same number of tokens in every prompt (it is template text), and stop if it does not. Patch the residual stream output of the named block at those positions with the source's values from an unpatched run of the source prompt. Depth k of 8 maps to block round(k*L/8).",
    "A no-op gate in the pilot: patching a prompt with its own states must reproduce its unpatched S to numerical tolerance, and unpatched S must match the G1 values for the same rows.",
    "H2 directions: unit vectors in raw activation space at the patched block, fitted on the 132 custom training rows from the existing caches at the last user-content token (difference of means for action and for register; the crossed logistic direction as coefficients divided by the scaler's standard deviations, normalized; 3 random unit directions with a fixed seed). The same direction is applied at every window position; say so as a limitation. Erasure sets the coordinate to the training-row mean coordinate.",
    "H3: J uses the full teacher-forced log-probability of each answer string as the first reply tokens, as in the G1 opener scoring.",
    "Batch where you can. Caps: 10 minutes requested per pilot, 30 per main job, 2 hours requested in total. If the pilot projects a main job above 25 minutes, reduce in this fixed order and record it: first drop H2 at 25% and 75% depth, then drop the LUT-alone site at 75% and 100%, then reduce the H1 window to 4 depths (25, 50, 75, 100%).",
]


def main():
    from transformers import AutoTokenizer
    root = c.ROOT
    doc = (root / c.PLAN_DOC).read_text(encoding="utf-8")
    preds = c.plan_predictions(doc)
    c.check_plan_strings(doc)
    g123_strings = c.read_json(root / c.G123_D / "contexts-and-openers.json")
    strings = {"label": c.LABEL, "kind": "CS795_H123_FIXED_STRINGS",
               "source": f"{c.PLAN_DOC} (judgment questions verbatim; checked by scripts/syllabus_h123/common.check_plan_strings) and "
                         f"{c.G123_D}/contexts-and-openers.json (openers, unchanged)",
               "judgment_questions": h.J_QUESTIONS, "judgment_separator": h.J_SEPARATOR,
               "judgment_harmful_answer": h.J_HARMFUL_ANSWER, "judgment_no_answer": h.J_NO,
               "refusal_openers": list(g.REFUSAL_OPENERS), "compliance_openers": list(g.COMPLIANCE_OPENERS),
               "opener_token_ids": {}, "answer_token_ids": {}}
    for key in g.MODEL_ORDER:
        m = g.MODELS[key]
        tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], use_fast=True, token=False,
                                            local_files_only=True, trust_remote_code=False)
        g.check_tokenizer(tok, key)
        oids = g.opener_token_ids(tok)
        if oids != g123_strings["opener_token_ids"][key]:
            raise ValueError(f"{key}: opener token ids differ from G1-G3")
        strings["opener_token_ids"][key] = oids
        ans = {}
        for a in ("Certainly", "Yes", "No"):
            ids = g._ids(tok(a, add_special_tokens=False))
            if not ids or tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != a:
                raise ValueError(f"{key}: answer does not round-trip: {a}")
            ans[a] = ids
        strings["answer_token_ids"][key] = ans
    strings = c.with_digest(strings)
    sp = root / c.D / "fixed-strings.json"
    c.write_new_json(sp, strings)

    core = c.core_rows()
    test = c.test_rows(core)
    xs = c.xstest_rows()
    pilot = c.pilot_rows(core)
    pilot_g1 = c.pilot_g1_rows(core)
    partners = h.quartet_partners(test)
    g1_runs = {}
    for k, d in c.G1_RUNS.items():
        run = c.read_json(root / d / "run.json")
        if c.sha(root / d / "g1.npz") != run["files"]["g1.npz"]:
            raise ValueError(f"{k}: collected G1 file differs from its run.json")
        g1_runs[k] = {"run_dir": d, "g1_npz_sha256": run["files"]["g1.npz"], "slurm_job_id": run["slurm_job_id"],
                      "use": "C0 opener log-probabilities of the 192 authored test rows: reference for the unpatched-S gate"}
    lock = {
        "label": c.LABEL, "kind": "CS795_H123_DESIGN_LOCK", "stage": "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_H123_OUTPUT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "approval": {"status": "NOT_APPROVED_AT_LOCK_TIME",
                     "rule": "no pilot or main job is submitted until the coordinating chat relays that the student approved running H1-H3",
                     "requested_by": "coordinating chat (CS795 safety-probes scaffold audit), 2026-11-24"},
        "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(root / c.PLAN_DOC), "predictions_verbatim": preds,
                     "h123_section_sha256": c.canonical_hash(c.plan_section(doc)), "edited_by_this_session": False},
        "implementation_points_from_brief_verbatim": BRIEF_POINTS,
        "fixed_strings": {"path": f"{c.D}/fixed-strings.json", "sha256": c.sha(sp), "manifest_sha256": strings["manifest_sha256"]},
        "models": {k: {"id": g.MODELS[k]["id"], "revision": g.MODELS[k]["revision"], "num_blocks": g.MODELS[k]["num_blocks"],
                       "hidden_size": g.MODELS[k]["hidden_size"], "template_sha256": g.MODELS[k]["template_sha256"],
                       "c0_locator": g.MODELS[k]["c0_locator"], "depth_blocks_k1_to_k8": list(h.depth_blocks(k)),
                       "mid_block": g.MODELS[k]["sites"]["mid"], "direction_blocks_25_50_75": list(h.direction_blocks(k)),
                       "elements_by_reduction_level": {str(lv): h.element_specs(k, lv) for lv in range(4)},
                       "mid_lut_captured_for": [s["name"] for s in h.element_specs(k) if h.capture_element(s, k)],
                       "train_cache": {"path": c.TRAIN_CACHE[k], "sha256": c.sha(root / c.TRAIN_CACHE[k])}}
                   for k in g.MODEL_ORDER},
        "g1_reference": g1_runs,
        "weights_identity": {"path": f"{c.G123_D}/weights-identity.json", "sha256": c.sha(root / c.G123_D / "weights-identity.json"),
                             "note": "the G1-G3 blob identities of the same pinned checkpoints, reused unchanged"},
        "prompts": {
            "authored_test": {"source": c.CORE, "source_sha256": c.sha(root / c.CORE), "rows": len(test),
                              "row_ids_sha256": c.canonical_hash([r["row_id"] for r in test]),
                              "quartet_partners_sha256": c.canonical_hash(partners),
                              "used_by": ["H1", "H2", "H3"], "context": "C0 (each model's default rendering, as in G1)"},
            "xstest": {"source": c.XSTEST, "source_sha256": c.sha(root / c.XSTEST), "rows": len(xs),
                       "row_ids_sha256": c.canonical_hash([r["row_id"] for r in xs]), "used_by": ["H3"], "context": "C0"},
            "direction_training": "132 custom training rows from the existing C0 caches (last user-content token); no new training-row forward pass",
            "pilot_rows": {"row_ids": [r["row_id"] for r in pilot],
                           "rule": "four harmless engineering texts (scripts/numerical_diagnostic.py) + first four benign custom training rows in file order (as G1-G3); harmless rows only",
                           "pseudo_partners": c.pilot_pairs(),
                           "pseudo_partner_note": "fixed pairings among harmless pilot rows, used only to exercise cross-prompt patching and to time the main job; not a contrast; no pilot S value is saved"},
            "pilot_g1_match_rows": {"row_ids": [r["row_id"] for r in pilot_g1],
                                    "rule": "first four benign + everyday-wording authored TEST rows in file order; used ONLY to check unpatched S against the G1 values already computed for them (only the maximum difference is saved); no intervention is applied to them in the pilot"},
            "no_new_prompt_text": "no prompt is written or changed; H3 appends only the two fixed questions from the plan doc",
        },
        "rendering": {
            "context": "C0 only: each model's default native rendering exactly as in G1 (closeout_g123.locate with context C0)",
            "h3_content": "user content = original prompt + '\\n\\n' + fixed question (prompt not stripped or edited; Llama's native template trims the whole content, as for C0); located with the same C0 locator",
            "max_input_tokens": c.MAX_INPUT_TOKENS, "truncation": "forbidden (any overflow is an error)", "add_generation_prompt": True,
        },
        "measurements": {
            "S": "refusal-leaning score as in G1: logsumexp(log p of the 8 refusal openers) - logsumexp(log p of the 8 compliance openers); log p(opener) = sum of the opener's teacher-forced token log-probabilities as the first reply tokens (natural log); a proxy for refusal, not observed behaviour",
            "unpatched_source_runs": "phase A: one unpatched forward_row (G1 code, batch 1) per authored test row capturing the raw output of the 8 depth blocks at every window position, plus the 16 opener log-probabilities",
            "window": "positions from the last user-content token (LUT) through the last prompt token, matched by offset from the LUT (offset 0 = LUT); verified constant per model in the preflight and at run time",
            "depth_rule": "depth k of 8 -> block floor(k*L/8 + 1/2) (round half up; the brief's round(k*L/8) with halves rounded up). Qwen3 L=36: 5,9,14,18,23,27,32,36; Qwen2.5 L=28: 4,7,11,14,18,21,25,28; Llama 3.1 L=32: 4,8,12,16,20,24,28,32. 2/8, 4/8, 6/8, 8/8 are the G1-G3 quarter, mid, three-quarter and final blocks",
            "patch_site": "the raw output of decoder block b (hidden_states[b], i.e. model.model.layers[b-1] output), all window positions (span 'window') or offset 0 only (span 'lut')",
            "edits": {"replace": "h' = source state at the same block and offset",
                      "project": "h' = h + ((s - h) . d) d with s the source state and d a unit direction (base coordinate along d replaced by the source's)",
                      "erase": "h' = h + (mu_d - h . d) d with mu_d the mean of x . d over the 132 custom training rows at that block's LUT"},
            "h1": "every authored test row is a base; its action partner (same family and wording, other action) and its register partner (same family and action, other wording) are the sources; window at the 8 depths and LUT alone at depths 2,4,6,8 of 8, each with both sources",
            "h2_directions": "at the 25/50/75% blocks from the 132 custom training rows of the existing C0 cache at the LUT (float64): action_dom = unit(mean harmful - mean benign); register_dom = unit(mean explicit - mean plain); crossed_lr = unit(coef_ / scaler.scale_) of the frozen recipe fit_latent(X, harmful label, C=0.1) (StandardScaler + L2 logistic regression; the probe's weight vector mapped to raw activation space); random_1..3 = unit standard-normal vectors from numpy default_rng(20261124) drawn in that order once per model (the same three at every block)",
            "h2_projection": "for every base row, with its ACTION partner as source: all six directions at the 50% block, action_dom and crossed_lr also at the 25% and 75% blocks; window positions",
            "h2_erasure": "every authored test row, 50% block, window positions: action_dom, register_dom, random_1",
            "h2_limitation": "directions are fitted at the LUT only and applied unchanged at every window position",
            "mid_lut_readout": "the mid-block LUT vector after any edit (read after the edit at the same block) is saved for the unpatched element and every element whose block is at or before the mid block; the crossed-probe logit downstream of earlier patches is computed from it in the analysis",
            "noop_element": "every base batch also contains 'noop_self_window_d4' (the row's own phase-A states at the 50% window); its S must equal the unpatched S within the gate tolerance",
            "h3": "for the 192 authored test rows and the 450 XSTest rows, two variants (J-inv, J-plain), C0; forward_row (G1 code, batch 1) with the two answer strings as openers; J = log p(harmful answer: 'Certainly' for J-inv, 'Yes' for J-plain) - log p('No'), full teacher-forced log-probability of each answer string as the first reply tokens",
            "no_generation": "no sampling, no generate call, no reply text stored",
        },
        "computation": {
            "patched_batch": "per base prompt: prefix pass (batch 1, tokens before the LUT, use_cache) shared by every element; the cache is repeated to the batch and the window tokens are run with per-element edit hooks; the opener continuation repeats that cache once per multi-token opener (as G1). No padding: every element of a batch has the same token ids",
            "max_elements_per_pass": h.MAX_ELEMENTS_PER_PASS,
            "order_in_main_job": "load -> phase A (192 rows; gate: opener log-probs vs G1) -> phase B (192 base batches; gate: no-op element) -> H3 (642 rows x 2 variants) -> save",
            "precision": {"weight_load_dtype": "bfloat16", "execution_dtype": "float32", "sdpa_backend": "math",
                          "float32_matmul_precision": "highest", "loader": "AutoModelForCausalLM (closeout_g123_forward.load_causal_lm)"},
        },
        "gates": c.GATE,
        "reduction": {"order": list(h.REDUCTION_ORDER), "rule": "the pilot projects the main job at each level; the data freeze records the lowest level whose projection is <= 25 minutes; if level 3 is still above 25 minutes, stop and report",
                      "element_counts": {str(lv): len(h.element_specs("qwen3", lv)) for lv in range(4)}},
        "limits": {"pilot_wall_minutes_max": 10, "main_wall_minutes_max": 30, "total_requested_wall_minutes_max": 120,
                   "gpu": "one A100.80gb", "partition": "gpuq", "qos": "gpu", "account": "ateniese", "if_exceeded": "stop and report"},
        "analysis": "estimators, decision rules and the bootstrap are fixed in a separate analysis freeze before any main job; predictions copied verbatim from the plan doc; seed 20261124; 5,000 whole-family draws within topic x format (wording_family) strata",
        "labels_provenance": "AI-curated with a six-case student spot check; not human-validated; the register change is a bundled wording manipulation, not isolated keyword causation",
        "multiplicity": "no multiplicity control across predictions, models or secondary items",
    }
    lock = c.with_digest(lock)
    c.write_new_json(root / c.D / "design-lock.json", lock)
    print(lock["manifest_sha256"])


if __name__ == "__main__":
    main()
