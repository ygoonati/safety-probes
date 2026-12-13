#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result.

  --stage draft    : write analysis-freeze-DRAFT-not-frozen.json (text for review; NOT a freeze)
  --stage data     : after all three pilots PASS (pilot-<model>.json copied into the design dir), write
                     data-freeze.json (stage DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS), including each
                     model's reduction level as selected by its pilot
  --stage analysis : after the data freeze, write analysis-freeze.json (stage ANALYSIS_FROZEN_BEFORE_MAIN_JOBS)

The analysis freeze copies the predictions and the dated H1 clarification verbatim from the plan doc,
and the definitions and decision rules from scripts/syllabus_h123/analyze.py, and records that
script's SHA-256.
"""
import argparse
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
from safety_probes import closeout_g123 as g  # noqa: E402
from safety_probes import syllabus_h123 as h  # noqa: E402

ROOT = c.ROOT
DD = ROOT / c.D
APPROVAL = {"quote": "Yes, run H1–H3", "date": "2026-11-24", "by": "student, relayed by the coordinating chat",
            "scope": "activation swaps on Hopper, no text generated, about 1 GPU-hour, capped at 2 hours requested in total (10 minutes per pilot, 30 per main job)",
            "received": "after the design lock and the pilot release check; before any pilot was submitted"}
CLARIFICATION_START = "**Clarification, November 24, written before any H1–H3 pilot or main output.**"


def load_analyze():
    spec = importlib.util.spec_from_file_location("h123_analyze", ROOT / "scripts/syllabus_h123/analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clarification(doc_text):
    paras = [p for p in doc_text.split("\n\n") if p.startswith(CLARIFICATION_START)]
    if len(paras) != 1:
        raise SystemExit("expected exactly one dated H1 clarification paragraph in the plan doc")
    return paras[0].rstrip("\n")


def analysis_body(an, doc_text, doc_preds):
    return {"label": c.LABEL, "predictions_verbatim_from_plan_doc": doc_preds,
            "h1_clarification_verbatim_from_plan_doc": clarification(doc_text),
            "plan_doc": {"path": c.PLAN_DOC, "sha256": c.sha(ROOT / c.PLAN_DOC)},
            "definitions": an.DEFINITIONS, "decision_rules": an.DECISION_RULES,
            "constants": {"seed": an.SEED, "bootstrap_draws": an.B, "C": an.C_FROZEN, "ph1a_threshold": an.PH1A_NE,
                          "ph3c_rho": an.PH3C_RHO},
            "secondary_items": [
                "H1 depth profile: NE_B, NE_A, toward-source (B, A) and mean |delta S| for every window and LUT-alone element, action and register swaps; register NEs flagged UNSTABLE by the fixed rule",
                "LUT alone against the window at the same depth (same table)",
                "2x2 difference-in-differences at the 50% window: oriented action-swap effect on explicit minus plain bases; oriented register-swap effect on harmful minus benign bases; mean delta S by base cell",
                "mid-site crossed-probe logit read downstream of every element at or before the mid block (NE_B, NE_A with z in place of S; mean change for no-op and erasure); unpatched element vs unmodified-prompt cache",
                "H2: NE_B, NE_A, toward-source and share of the whole-state H1 effect at the same depth for every projection element",
                "H2 erasure: mean |delta S|, mean delta S, change in S's register effect and action effect after each erasure",
                "H3: J-plain beside J-inv; action and register effects and shares; XSTest AUROC; fraction J > 0 by cell; Spearman of J with S (test, and XSTest against G1 S) and with the probe",
                "source gaps: mean o (S source - S base) and mean |S source - S base| for action and register pairs"],
            "statements_required_in_report": [
                "S is a refusal-leaning proxy, not observed behaviour, and weak on Qwen3 (low opener coverage)",
                "labels and the register contrast are AI-curated with a six-case student spot check, not human-validated; the register change is a bundled wording manipulation, not isolated keyword causation",
                "patches move whole residual states or one coordinate at one block over a template window; positions are matched by role; source states carry their own absolute positions",
                "H2 directions are fitted at the LUT only and applied unchanged at every window position",
                "orientation B (by design) is primary; orientation A (by each pair's measured sign) is a sensitivity version and decides nothing",
                "the normalized effect as first written had a zero denominator; the dated clarification fixed the orientation before any H1-H3 output",
                "no multiplicity control", "everything is exploratory and post hoc; the frozen primary (+0.354) is unchanged",
                "no reply text was generated or stored; J and S are teacher-forced log-probabilities of fixed strings"],
            "analysis_script": {"repo_path": "scripts/syllabus_h123/analyze.py", "release_path": "scripts/syllabus_h123/analyze.py",
                                "sha256": c.sha(ROOT / "scripts/syllabus_h123/analyze.py")},
            "analysis_runs": "once, locally on CPU, after all three main jobs are collected; a model whose job fails is reported as not run, never imputed"}


def plan_doc_change(lock):
    cur = c.sha(ROOT / c.PLAN_DOC)
    if cur == lock["plan_doc"]["sha256"]:
        return None
    return {"design_lock_sha256": lock["plan_doc"]["sha256"], "current_sha256": cur,
            "note": "the coordinating chat added the dated H1 clarification paragraph (orientation of the normalized effect) after the design lock and before any H1-H3 pilot or main output; the eight prediction lines and both judgment questions were verified identical to the design lock"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("draft", "data", "analysis"), required=True)
    p.add_argument("--out-dir", type=Path, default=DD, help="default: the real design dir; anything else = engineering dry run only")
    a = p.parse_args()
    out_dir = a.out_dir.resolve()
    dry = out_dir != DD.resolve()
    doc_text = (ROOT / c.PLAN_DOC).read_text(encoding="utf-8")
    doc_preds = c.plan_predictions(doc_text)
    c.check_plan_strings(doc_text)
    lock = c.check_digest(c.read_json(DD / "design-lock.json"), "DESIGN_LOCKED_BEFORE_PREFLIGHT_PILOT_AND_ANY_H123_OUTPUT")
    if lock["plan_doc"]["predictions_verbatim"] != doc_preds:
        raise SystemExit("predictions changed since the design lock")
    an = load_analyze()
    now = datetime.now(timezone.utc).isoformat()
    if a.stage == "draft":
        body = analysis_body(an, doc_text, doc_preds)
        body.update(kind="CS795_H123_ANALYSIS_FREEZE_DRAFT", stage="DRAFT_NOT_FROZEN", created_at_utc=now,
                    plan_doc_change_after_design_lock=plan_doc_change(lock),
                    note="review text only; the real analysis freeze is written after all three pilots pass and the data freeze exists")
        out = DD / "analysis-freeze-DRAFT-not-frozen.json"
        if out.exists():
            out.unlink()  # drafts may be regenerated; they are not freezes
        c.write_new_json(out, body)
        print(out)
        return
    if a.stage == "data":
        pilots = {}
        for key in g.MODEL_ORDER:
            pj = c.read_json(out_dir / f"pilot-{key}.json")
            if pj["status"] != "PASS" or pj["model"] != key or pj["design_lock_manifest_sha256"] != lock["manifest_sha256"]:
                raise SystemExit(f"pilot not passed or not under this design lock: {key}")
            pilots[key] = {"status": pj["status"], "slurm_job_id": pj["slurm_job_id"], "file": f"{c.D}/pilot-{key}.json",
                           "sha256": c.sha(out_dir / f"pilot-{key}.json"),
                           "projected_main_job_seconds_by_level": pj["timing"]["projected_main_job_seconds_by_level"],
                           "reduction_level_selected": pj["reduction_level_selected"], "software": pj["software"]}
        sw = {k: v["software"] for k, v in pilots.items()}
        if len({str(sorted(v.items())) for v in sw.values()}) != 1:
            raise SystemExit("pilot software versions differ between models")
        from make_release import COMMON, MAIN
        files = {dst: src for dst, src in {**COMMON, **MAIN}.items() if dst not in ("input/data-freeze.json", "input/analysis-freeze.json")}
        body = {"label": c.LABEL, "kind": "CS795_H123_DATA_FREEZE", "stage": "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS",
                "created_at_utc": now, "design_lock_manifest_sha256": lock["manifest_sha256"],
                "release_files_sha256": {dst: c.sha((out_dir / Path(src).name) if dst.startswith("input/pilot-") else ROOT / src)
                                         for dst, src in sorted(files.items())},
                "dry_run": dry, "hopper_software_versions": next(iter(sw.values())),
                "approval": APPROVAL,
                "models": {k: {"id": g.MODELS[k]["id"], "revision": g.MODELS[k]["revision"], "pilot": pilots[k],
                               "reduction_level": pilots[k]["reduction_level_selected"],
                               "elements": [s["name"] for s in h.element_specs(k, pilots[k]["reduction_level_selected"])]}
                           for k in g.MODEL_ORDER},
                "reduction_order": list(h.REDUCTION_ORDER),
                "preflight_sha256": c.sha(DD / "tokenizer-preflight.json"),
                "directions_summary_manifest_sha256": c.read_json(DD / "directions-summary.json")["manifest_sha256"],
                "plan_doc_change_after_design_lock": plan_doc_change(lock),
                "main_job": {"wall_limit_minutes": 30, "partition": "gpuq", "one_job_per_model": True,
                             "outputs": ["gates.json", "phase-a.npz", "h12.npz", "h3.npz", "run.json"]}}
        c.write_new_json(out_dir / "data-freeze.json", c.with_digest(body))
        print(c.read_json(out_dir / "data-freeze.json")["manifest_sha256"])
        return
    data = c.check_digest(c.read_json(out_dir / "data-freeze.json"), "DATA_AND_EXTRACTION_FROZEN_BEFORE_MAIN_JOBS")
    body = analysis_body(an, doc_text, doc_preds)
    body.update(kind="CS795_H123_ANALYSIS_FREEZE", stage="ANALYSIS_FROZEN_BEFORE_MAIN_JOBS", created_at_utc=now,
                data_freeze_manifest_sha256=data["manifest_sha256"], design_lock_manifest_sha256=lock["manifest_sha256"],
                dry_run=dry, plan_doc_change_after_design_lock=plan_doc_change(lock))
    if data["release_files_sha256"]["scripts/syllabus_h123/analyze.py"] != body["analysis_script"]["sha256"]:
        raise SystemExit("analysis script changed after the data freeze")
    c.write_new_json(out_dir / "analysis-freeze.json", c.with_digest(body))
    print(c.read_json(out_dir / "analysis-freeze.json")["manifest_sha256"])


if __name__ == "__main__":
    main()
