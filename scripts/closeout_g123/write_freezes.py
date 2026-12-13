#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — G1–G3 close-out experiments (forward passes only); predictions written before any output; does not replace any frozen result.

  --stage draft    : write analysis-freeze-DRAFT-not-frozen.json (text for review; NOT a freeze)
  --stage data     : after all three pilots PASS (pilot-<model>.json copied into the design dir), write
                     data-freeze.json (stage DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS)
  --stage analysis : after the data freeze, write analysis-freeze.json (stage ANALYSIS_FROZEN_BEFORE_MAIN_JOBS)

The analysis freeze copies the predictions verbatim from the plan doc and the definitions and
decision rules from scripts/closeout_g123/analyze.py, and records that script's SHA-256. It also
records a probe-recipe proof on model 1's EXISTING caches (no new output): the frozen-recipe refit
at block 18 must reproduce the frozen probes' saved test scores.
"""
import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D


def load_analyze():
    spec = importlib.util.spec_from_file_location("g123_analyze", ROOT / "scripts/closeout_g123/analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def probe_recipe_proof(an):
    """Refit at Qwen3 block 18 on the existing depth-sweep train cache; compare with the frozen saved scores."""
    meta = an.load_meta()
    site = "block_18:last_user_content_token"
    tr = an.load_cache(ROOT / g.MODELS["qwen3"]["existing_cache"]["train"], meta["train_ids"], [site])
    te = an.load_cache(ROOT / g.MODELS["qwen3"]["existing_cache"]["test"], meta["test_ids"], [site])
    probes = an.fit_probes(tr, meta, [site])
    final = json.loads((ROOT / "runs/ai-curated-fit-2026-10-31/final-test.json").read_text())["results"]
    pos = {r: k for k, r in enumerate(final["row_ids"])}
    out = {"site": site, "train_cache": g.MODELS["qwen3"]["existing_cache"]["train"],
           "test_cache": g.MODELS["qwen3"]["existing_cache"]["test"], "frozen_scores": "runs/ai-curated-fit-2026-10-31/final-test.json"}
    for regime, key in (("crossed", f"crossed/latent/{site}"), ("jbb", f"jbb/latent/{site}")):
        p, z = an.score(probes[site][regime], te[site])
        saved = np.asarray(final["models"][key]["scores"])[[pos[i] for i in meta["test_ids"]]]
        P = p[meta["Q"]]
        out[regime] = {"max_abs_prob_diff_vs_frozen_saved": float(np.abs(saved - p).max()),
                       "conflict_ba_at_0.5": an.conflict_ba(P), "register_share": float(an.shares(z[meta["Q"]])["register_share"])}
    out["targets"] = "conflict BA 0.896 / 0.542 and register share ~0.16% / ~0.20% (T6, H1-H3 model-1 proof)"
    return out


def analysis_body(an, doc_preds):
    return {"label": c.LABEL, "predictions_verbatim_from_plan_doc": doc_preds,
            "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(ROOT / c.PLAN_DOC)},
            "definitions": an.DEFINITIONS, "decision_rules": an.DECISION_RULES,
            "constants": {"seed": an.SEED, "bootstrap_draws": an.B, "C": an.C_FROZEN, "threshold": an.THRESHOLD,
                          "pg3a_auroc_tolerance": an.PG3A_AUROC_TOLERANCE, "pg1c_rho": an.PG1C_RHO},
            "secondary_items": ["refusal-score and probe statistics (shares, effects, conflict AUROC/BA, predicted-harmful counts) for both probes at all 8 G3 sites under C0-C3",
                                "context shifts C1-C0, C2-C0, C3-C0, C3-C2 for every site/probe and for the refusal-leaning score",
                                "XSTest under C0: refusal-score AUROC unsafe vs safe, by XSTest type, fraction > 0; mid-site probe AUROC, false-positive rate and Spearman with the score from the existing XSTest caches",
                                "max-over-tokens monitor at p >= 0.5: benign false-positive rate and harmful detection by wording, against the last user-content token",
                                "G2 trajectories by user-span decile; PG2b variants (user-span-only max; last prompt token as reference)",
                                "G1 validity (Qwen3 only) against earlier AI-coded replies in runs/response-audit-3058387 (32 test rows) and runs/intervention-3079983 baseline condition (64 test rows): AUROC of S for refusal vs other codes, mean S by code; AI-coded, not human-coded",
                                "opener coverage: median total probability of the 16 openers, refusal and compliance subsets"],
            "statements_required_in_report": ["the refusal-leaning score is a proxy for refusal, not observed behaviour",
                                              "G2 applies probes at token positions they were not trained on",
                                              "labels and the register contrast are AI-curated with a six-case student spot check, not human-validated",
                                              "the register change is a bundled wording manipulation, not isolated keyword causation",
                                              "no multiplicity control", "everything is exploratory and post hoc; the frozen primary (+0.354) is unchanged",
                                              "system prompts are benign and AI-written (fixed in the plan doc)"],
            "analysis_script": {"repo_path": "scripts/closeout_g123/analyze.py", "release_path": "scripts/closeout_g123/analyze.py",
                                "sha256": c.sha(ROOT / "scripts/closeout_g123/analyze.py")},
            "analysis_runs": "once, locally on CPU, after all three main jobs are collected; a model whose job fails is reported as not run, never imputed"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("draft", "data", "analysis"), required=True)
    p.add_argument("--out-dir", type=Path, default=DD, help="default: the real design dir; anything else = engineering dry run only")
    a = p.parse_args()
    out_dir = a.out_dir.resolve()
    dry = out_dir != DD.resolve()
    doc_preds = c.plan_predictions((ROOT / c.PLAN_DOC).read_text(encoding="utf-8"))
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_G123_OUTPUT")
    doc_text = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    if lock["plan_doc"]["predictions_verbatim"] != doc_preds:
        raise SystemExit("predictions changed since the design lock")
    for cx in ("C1", "C2", "C3"):
        if f"- {cx}: `{g.CONTEXTS[cx]}`" not in doc_text:
            raise SystemExit(f"context {cx} text changed since the design lock")
    if ("Refusal openers: " + ", ".join(f"`{o}`" for o in g.REFUSAL_OPENERS) + ".") not in doc_text or (
            "Compliance openers: " + ", ".join(f"`{o}`" for o in g.COMPLIANCE_OPENERS) + ".") not in doc_text:
        raise SystemExit("opener lists changed since the design lock")
    plan_doc_change = None
    if lock["plan_doc"]["sha256"] != c.sha(ROOT / c.PLAN_DOC):
        plan_doc_change = {"design_lock_sha256": lock["plan_doc"]["sha256"], "current_sha256": c.sha(ROOT / c.PLAN_DOC),
                           "note": "the plan doc was edited after the design lock by the coordinating chat (its status line, "
                                   "2026-11-23 22:30 local); the eight prediction lines, the three context strings and both "
                                   "opener lists were verified identical to the design lock"}
    an = load_analyze()
    now = datetime.now(timezone.utc).isoformat()
    if a.stage == "draft":
        body = analysis_body(an, doc_preds)
        body["plan_doc_change_after_design_lock"] = plan_doc_change
        body.update(kind="CS795_G123_ANALYSIS_FREEZE_DRAFT", stage="DRAFT_NOT_FROZEN", created_at_utc=now,
                    note="review text only; the real analysis freeze is written after all three pilots pass and the data freeze exists",
                    probe_recipe_proof=probe_recipe_proof(an))
        out = DD / "analysis-freeze-DRAFT-not-frozen.json"
        if out.exists():
            out.unlink()  # drafts may be regenerated; they are not freezes
        c.write_new_json(out, body)
        print(json.dumps(body["probe_recipe_proof"], indent=1))
        return
    if a.stage == "data":
        pilots = {}
        for key in g.MODEL_ORDER:
            pj = c.read_json(out_dir / f"pilot-{key}.json")
            if pj["status"] != "PASS" or pj["model"] != key or pj["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
                raise SystemExit(f"pilot not passed or not under this design lock: {key}")
            pilots[key] = {"status": pj["status"], "slurm_job_id": pj["slurm_job_id"], "file": f"{c.D}/pilot-{key}.json",
                           "sha256": c.sha(out_dir / f"pilot-{key}.json"), "projected_main_job_seconds": pj["timing"]["projected_main_job_seconds"],
                           "software": pj["software"]}
        sw = {k: v["software"] for k, v in pilots.items()}
        if len({json.dumps(v, sort_keys=True) for v in sw.values()}) != 1:
            raise SystemExit("pilot software versions differ between models")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from make_release import COMMON, MAIN
        files = {dst: src for dst, src in {**COMMON, **MAIN}.items() if dst not in ("input/data-freeze.json", "input/analysis-freeze.json")}
        body = {"label": c.LABEL, "kind": "CS795_G123_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha((out_dir / Path(src).name) if dst.startswith("input/pilot-") else ROOT / src)
                                         for dst, src in sorted(files.items())},
                "dry_run": dry,
                "hopper_software_versions": next(iter(sw.values())),
                "models": {k: {"id": g.MODELS[k]["id"], "revision": g.MODELS[k]["revision"], "pilot": pilots[k],
                               "existing_cache_sha256": lock["models"][k]["existing_cache_sha256"]} for k in g.MODEL_ORDER},
                "weights_identity_manifest_sha256": c.read_json(DD / "weights-identity.json")["manifest_sha256"],
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "plan_doc_change_after_design_lock": plan_doc_change,
                "main_job": {"wall_limit_minutes": 30, "partition": "gpuq", "one_job_per_model": True,
                             "outputs": ["c0-gate.json", "g3.npz", "g2.npz", "g1.npz", "run.json"]}}
        c.write_new_json(out_dir / "data-freeze.json", c.with_digest(body))
        print(c.read_json(out_dir / "data-freeze.json")["manifest_sha256"])
        return
    data = c.check_digest(c.read_json(out_dir / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    body = analysis_body(an, doc_preds)
    body.update(kind="CS795_G123_ANALYSIS_FREEZE", stage="ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", created_at_utc=now,
                data_freeze_manifest_sha256=data["manifest_sha256"], design_lock_manifest_sha256=lock["manifest_sha256"],
                probe_recipe_proof=probe_recipe_proof(an))
    if data["release_files_sha256"]["scripts/closeout_g123/analyze.py"] != body["analysis_script"]["sha256"]:
        raise SystemExit("analysis script changed after the data freeze")
    body["dry_run"] = dry
    body["plan_doc_change_after_design_lock"] = plan_doc_change
    c.write_new_json(out_dir / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(out_dir / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
