#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Third-model (Llama 3.1) engineering pilot (adapted from scripts/numerical_diagnostic.py). Checks, under the
model-1 precision policy (FP32, math SDPA, highest matmul precision):
  1. hook outputs equal output_hidden_states (blocks 1..L-1 directly; block L via final norm),
  2. all values finite,
  3. boundary positions equal the committed tokenizer preflight,
  4. batch-size / padding invariance and repeat determinism (model-1 thresholds unchanged),
  5. memory and per-row forward time.
Rows: four harmless engineering texts plus the first four benign custom TRAINING rows in file
order. No probe, score, label or hypothesis quantity is computed; vectors are not saved.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from numerical_diagnostic import THRESHOLDS, TEXTS, compare  # noqa: E402  (read-only reuse)
from safety_probes.provenance import file_sha256, write_json_atomic  # noqa: E402
from safety_probes.runtime import extraction_runtime  # noqa: E402
from safety_probes.third_model_extraction import (  # noqa: E402
    ALL_BLOCKS, RUNTIME_PROTOCOL, extract_rows_model3, load_model3)
from safety_probes.third_model_tokenization import boundary_record  # noqa: E402
from safety_probes.tokenization import POSITIONS  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
HS_TOLERANCE = {"same_pass_blocks_1_to_L_minus_1_max_abs": 0.0, "block_L_via_norm_max_relative_l2": 1e-6,
                "extract_rows_vs_separate_pass_max_relative_l2": 1e-5}


def pilot_rows(root):
    core = [json.loads(l) for l in (root / "input/core-data.jsonl").read_text(encoding="utf-8").splitlines() if l]
    benign = [r for r in core if r["split"] == "train" and r["source"] == "custom"
              and r["requested_action_label"] == "benign"][:4]
    eng = [{"row_id": f"engineering-benign-{i+1}", "prompt": t} for i, t in enumerate(TEXTS)]
    return eng + [{"row_id": r["row_id"], "prompt": r["prompt"]} for r in benign]


def run_checks(model, tok, rows, pre, *, device="cuda", blocks=ALL_BLOCKS, max_input_tokens=512):
    """All pilot checks; returns (checks, actual_runtime). Testable on CPU with a tiny model."""
    import torch
    checks = {}
    settings = dict(max_input_tokens=max_input_tokens, device=device, blocks=blocks)
    # Llama 3.1 has no pad token. Padded pilot batches only: use the tokenizer's own reserved
    # <|finetune_right_pad_id|> on the in-memory tokenizer (padded columns are masked).
    if tok.pad_token_id is None:
        tok.pad_token = "<|finetune_right_pad_id|>"
    checks["pilot_pad_token"] = {"token": tok.pad_token, "id": tok.pad_token_id, "passes": tok.pad_token_id == 128004}
    with extraction_runtime(RUNTIME_PROTOCOL) as actual:
        checks_runtime = actual
        tok.padding_side = "right"
        single = extract_rows_model3(model, tok, rows, batch_size=1, **settings)
        repeat = extract_rows_model3(model, tok, rows, batch_size=1, **settings)
        padded = {}
        for side in ("left", "right"):
            tok.padding_side = side
            padded[side] = extract_rows_model3(model, tok, rows, batch_size=2, **settings)
        tok.padding_side = "right"
        dups = [{"row_id": r["row_id"] + f"-copy-{c}", "prompt": r["prompt"]} for r in rows for c in (0, 1)]
        dup = extract_rows_model3(model, tok, dups, batch_size=2, **settings)
        if any(a["padded_width"] != a["token_count"] for a in dup["boundary_audit"]):
            raise ValueError("duplicate control unexpectedly padded")

        # 1. hooks versus output_hidden_states: (a) same forward pass, own hooks, exact;
        #    (b) extract_rows vectors versus a separate output_hidden_states pass.
        v = single["vectors"]  # [rows, 2*L, hidden], block-major then position
        L = len(blocks)
        same_pass_max, worst_sep_rel, worst_norm, all_hs_finite = 0.0, 0.0, 0.0, True
        with torch.inference_mode():
            for i, loc in enumerate(single["model3_located"]):
                ids = torch.tensor([loc["input_ids"]], device=device)
                captured = {}
                def mk(b):
                    def hook(_m, _i, o):
                        captured[b] = (o[0] if isinstance(o, (tuple, list)) else o).detach().clone()
                    return hook
                handles = [model.layers[b - 1].register_forward_hook(mk(b)) for b in blocks]
                try:
                    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                                output_hidden_states=True, return_dict=True)
                finally:
                    for h in handles:
                        h.remove()
                hs = out.hidden_states
                if len(hs) != L + 1 or set(captured) != set(blocks):
                    raise ValueError("unexpected number of hidden states or hooks")
                for b in range(1, L):
                    same_pass_max = max(same_pass_max, float((captured[b] - hs[b]).abs().max()))
                    all_hs_finite &= bool(torch.isfinite(hs[b]).all())
                worst_norm = max(worst_norm, float((model.norm(captured[L]) - hs[L]).norm() / hs[L].norm()))
                for j, pos_name in enumerate(POSITIONS):
                    pos = loc[pos_name]
                    for b in range(1, L + 1):
                        ref = captured[b][0, pos].float().cpu().numpy()
                        got = v[i, (b - 1) * 2 + j]
                        worst_sep_rel = max(worst_sep_rel, float(np.linalg.norm(ref - got) / np.linalg.norm(ref)))
                del out, hs, captured
    checks["hooks_equal_output_hidden_states"] = {
        "same_pass_blocks_1_to_31_hook_minus_hidden_states_max_abs": same_pass_max,
        "same_pass_block_32_norm_of_hook_vs_final_hidden_state_relative_l2": worst_norm,
        "extract_rows_vectors_vs_separate_pass_hooks_max_relative_l2_all_32_blocks_both_positions": worst_sep_rel,
        "passes": bool(same_pass_max <= HS_TOLERANCE["same_pass_blocks_1_to_L_minus_1_max_abs"]
                       and worst_norm <= HS_TOLERANCE["block_L_via_norm_max_relative_l2"]
                       and worst_sep_rel <= HS_TOLERANCE["extract_rows_vs_separate_pass_max_relative_l2"]
                       and all_hs_finite),
        "note": "transformers 4.57 replaces the last hidden_states entry by the post-norm output; the raw block-32 hook is pre-norm by design"}
    # 2. finiteness
    arrays = {"single": single["vectors"], "repeat": repeat["vectors"], "padded_left": padded["left"]["vectors"],
              "padded_right": padded["right"]["vectors"], "duplicate_first": dup["vectors"][::2],
              "duplicate_second": dup["vectors"][1::2]}
    checks["finite"] = {"passes": bool(all(np.isfinite(a).all() for a in arrays.values())),
                                  "shape": list(single["vectors"].shape)}
    # 3. boundaries vs preflight (training rows) and locator records
    mismatches = []
    for r, loc in zip(rows, single["model3_located"]):
        rec = boundary_record(r["row_id"], r["prompt"], loc)
        if r["row_id"] in pre:
            keys = ("prompt_sha256", "token_count", "user_token_index", "generation_token_index", "input_ids_sha256")
            if any(rec[k] != pre[r["row_id"]][k] for k in keys):
                mismatches.append(r["row_id"])
    checks["boundaries_match_preflight"] = {
        "rows_compared": sum(r["row_id"] in pre for r in rows), "mismatches": mismatches,
        "passes": not mismatches,
        "positions": [{"row_id": a["row_id"], "token_count": a["token_count"],
                       **{k: a["positions"][k]["token_index"] for k in POSITIONS},
                       "decoded": {k: a["positions"][k]["decoded_token"] for k in POSITIONS}}
                      for a in single["boundary_audit"]]}
    # 4. invariance
    comps = {name: compare(arrays["single"], a, single["row_ids"], single["representations"])
             for name, a in arrays.items() if name != "single"}
    comps["padded_left_vs_right"] = compare(arrays["padded_left"], arrays["padded_right"],
                                            single["row_ids"], single["representations"])
    checks["batch_and_padding_invariance"] = {
        "passes": all(c["passes_original_thresholds"] for c in comps.values()),
        "summary": {k: {kk: c[kk] for kk in ("maximum_absolute_difference", "maximum_relative_l2", "minimum_cosine",
                                             "passes_original_thresholds")} for k, c in comps.items()}}
    # 5. resources
    n = len(rows)
    checks["resources"] = {
        "single_timing": single["timing"], "single_memory": single["memory"],
        "forward_seconds_per_row_batch1": single["timing"]["forward_seconds"] / n,
        "total_seconds_per_row_batch1": single["timing"]["total_seconds"] / n,
        "mean_pilot_token_count": float(np.mean([a["token_count"] for a in single["boundary_audit"]])),
        "peak_allocated_gib": None if single["memory"]["peak_allocated_bytes"] is None else single["memory"]["peak_allocated_bytes"] / 2 ** 30,
        "passes": True}
    return checks, checks_runtime


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release-root", type=Path, required=True)
    p.add_argument("--model-cache", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("use a new output path")
    root = args.release_root.resolve()
    from release_check import verify_manifest
    manifest = verify_manifest(root, "CS795_THIRD_MODEL_PILOT_RELEASE")
    started = time.perf_counter()
    report = {"label": LABEL, "kind": "CS795_THIRD_MODEL_ENGINEERING_PILOT", "scientific_results": "NOT_RUN",
              "probe_or_hypothesis_quantities_computed": False, "vectors_saved": False,
              "thresholds_unchanged_from_model_1": THRESHOLDS, "hidden_state_tolerance": HS_TOLERANCE,
              "script_sha256": file_sha256(__file__), "release_manifest_sha256": manifest["manifest_sha256"],
              "checks": {}}
    try:
        import torch
        torch.set_num_threads(4)
        preflight = json.loads((root / "input/tokenizer-preflight.json").read_text())
        pre = {b["row_id"]: b for b in preflight["sets"]["core"]["boundaries"]}
        rows = pilot_rows(root)
        report["row_ids"] = [r["row_id"] for r in rows]
        t0 = time.perf_counter()
        model, tok = load_model3(args.model_cache)
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - t0
        report["memory_after_load_bytes"] = int(torch.cuda.memory_allocated())
        report.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                      parameter_dtype=str(next(model.parameters()).dtype),
                      attention_implementation=model.config._attn_implementation)
        checks, actual = run_checks(model, tok, rows, pre)
        report["checks"] = checks
        report["actual_runtime"] = actual
        report["status"] = "PASS" if all(c["passes"] for c in report["checks"].values()) else "FAIL"
    except Exception as exc:  # recorded, never hidden
        import traceback
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
    report["total_wall_seconds"] = time.perf_counter() - started
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "checks": {k: v.get("passes") for k, v in report["checks"].items()}}))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
