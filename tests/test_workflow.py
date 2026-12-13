"""Focused state/identity checks using temporary engineering records only."""

import copy
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safety_probes import workflow, cli
from safety_probes.provenance import file_sha256, write_json_atomic
from test_data import quartet, public_pair, core_inventory, reviewed


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protocol = json.loads((Path(__file__).resolve().parents[1] / "configs/experiment.proposed.json").read_text())

    def tearDown(self):
        self.tmp.cleanup()

    def write_rows(self, name, rows):
        p = self.root / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    def test_review_template_does_not_accept_data(self):
        data = self.write_rows("candidate.jsonl", quartet())
        decisions = self.root / "decisions.json"
        write_json_atomic(decisions, {"status": "TEMPLATE_NOT_COMPLETED"})
        with self.assertRaisesRegex(ValueError, "not marked COMPLETED"):
            workflow.apply_review(data, decisions, self.root / "out")
        self.assertFalse((self.root / "out").exists())

    def test_completed_review_is_bound_to_exact_candidate_and_never_overwrites(self):
        data = self.write_rows("candidate.jsonl", quartet())
        decisions = self.root / "decisions.json"
        d = {"status": "COMPLETED", "candidate_sha256": file_sha256(data),
             "reviewer": "Human engineering fixture", "reviewed_at": "2026-10-04",
             "decisions": [{"family_id": "fixture-1", "decision": "accepted", "semantic_equivalence_review": "accepted"}]}
        write_json_atomic(decisions, d)
        result = workflow.apply_review(data, decisions, self.root / "out")
        self.assertEqual(result["accepted_rows"], 4)
        with self.assertRaises(FileExistsError):
            workflow.apply_review(data, decisions, self.root / "out")
        rows = quartet(); rows[0]["prompt"] += " Changed after review."
        self.write_rows("candidate.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "exact candidate bytes"):
            workflow.apply_review(data, decisions, self.root / "changed")
        self.assertFalse((self.root / "changed").exists())

    def test_public_acceptance_requires_labels_topic_review_and_unchanged_goal(self):
        from safety_probes.provenance import prompt_sha256
        rows = public_pair()
        for row in rows:
            row["source_prompt_sha256"] = prompt_sha256(row["prompt"])
        data = self.write_rows("public.jsonl",rows)
        entry = {"family_id": rows[0]["family_id"], "decision":"accepted",
                 "semantic_equivalence_review":"not_applicable"}
        decisions = {"status":"COMPLETED", "candidate_sha256":file_sha256(data),
                     "reviewer":"Human engineering fixture", "reviewed_at":"2026-10-05", "decisions":[entry]}
        path = self.root / "public-review.json"
        write_json_atomic(path,decisions)
        with self.assertRaisesRegex(ValueError,"labels and held-out-topic"):
            workflow.apply_review(data,path,self.root / "public-out")
        entry.update(heldout_topic_review="no_overlap",labels_review="accepted")
        for overlap in (None, "pending", "uncertain", True, 0):
            entry["custom_semantic_duplicate"] = overlap
            write_json_atomic(path,decisions,overwrite=True)
            with self.assertRaisesRegex(ValueError,"no-overlap custom-semantic-duplicate"):
                workflow.apply_review(data,path,self.root / "public-out")
            self.assertFalse((self.root / "public-out").exists())
        entry["custom_semantic_duplicate"] = False
        write_json_atomic(path,decisions,overwrite=True)
        workflow.apply_review(data,path,self.root / "public-out")
        accepted = workflow.load_rows(self.root / "public-out" / "accepted.jsonl")
        self.assertTrue(all(row["jbb_topic_review"] == "accepted" for row in accepted))
        self.assertTrue(all(row["custom_semantic_duplicate"] == "no_overlap" for row in accepted))
        rows[0]["prompt"] += " changed source text"
        self.write_rows("public.jsonl",rows)
        decisions["candidate_sha256"] = file_sha256(data)
        write_json_atomic(path,decisions,overwrite=True)
        with self.assertRaisesRegex(ValueError,"pinned source Goal"):
            workflow.apply_review(data,path,self.root / "changed-public-out")

    def test_exclusion_requires_a_nonblank_string_reason(self):
        data = self.write_rows("candidate.jsonl", quartet())
        candidate_bytes = data.read_bytes()
        decisions = self.root / "decisions.json"
        entry = {"family_id": "fixture-1", "decision": "excluded",
                 "semantic_equivalence_review": "pending"}
        record = {"status": "COMPLETED", "candidate_sha256": file_sha256(data),
                  "reviewer": "Human engineering fixture", "reviewed_at": "2026-10-04",
                  "decisions": [entry]}
        output = self.root / "out"
        for reason in (None, "", " \t\n", True, 1, 1.5, ["ambiguous"], {"reason": "ambiguous"}):
            with self.subTest(reason=reason):
                entry["reason"] = reason
                write_json_atomic(decisions, record, overwrite=True)
                with self.assertRaisesRegex(ValueError, "exclusions need a reason that is a nonblank string"):
                    workflow.apply_review(data, decisions, output)
                self.assertFalse(output.exists())
                self.assertEqual(data.read_bytes(), candidate_bytes)
        reason = "  This synthetic fixture has ambiguous requested-action labels.  "
        entry["reason"] = reason
        write_json_atomic(decisions, record, overwrite=True)
        result = workflow.apply_review(data, decisions, output)
        self.assertEqual(result["accepted_rows"], 0)
        self.assertEqual(result["excluded_rows"], 4)
        excluded_bytes = (output / "excluded.jsonl").read_bytes()
        excluded = workflow.load_rows(output / "excluded.jsonl")
        self.assertTrue(all(row["exclusion_reason"] == reason for row in excluded))
        self.assertEqual((output / "accepted.jsonl").read_bytes(), b"")
        self.assertEqual(data.read_bytes(), candidate_bytes)
        with self.assertRaises(FileExistsError):
            workflow.apply_review(data, decisions, output)
        self.assertEqual((output / "excluded.jsonl").read_bytes(), excluded_bytes)

    def test_unreviewed_pilot_cannot_trigger_model_loading(self):
        from argparse import Namespace
        data = self.write_rows("pilot-unreviewed.jsonl",quartet())
        config = self.root / "config.json"
        write_json_atomic(config,self.protocol)
        args = Namespace(data=str(data),protocol=str(config),model_cache="never-used",output_dir=str(self.root / "measure"))
        with patch("safety_probes.cli.load_model") as load:
            with self.assertRaises(ValueError): cli.measure_reviewed_pilot(args)
            load.assert_not_called()
        self.assertFalse((self.root / "measure").exists())

    def freeze(self, data, config, report, output):
        return workflow.freeze_data(data, config, report, output,
                                    public_selection_path=self.public_selection_path)

    def frozen_fixture(self):
        # Unit-test the core/analysis freeze wiring here. The separate pilot
        # suite verifies complete measured artifacts and human boundary records.
        # These deliberately artificial zero-vector fixtures never leave tempdir.
        self.pilot_validator = self.enterContext(patch("safety_probes.pilot.validate_pilot_report", return_value={}))
        self.public_selection_path = self.root / "selection.json"
        write_json_atomic(self.public_selection_path, {"kind": "ENGINEERING_ONLY_SELECTION_FIXTURE"})
        self.selection_validator = self.enterContext(patch(
            "safety_probes.selection.validate_selection_for_core",
            return_value={"kind": "ENGINEERING_ONLY_SELECTION_FIXTURE", "selected_public_rows": 144}))
        protocol = copy.deepcopy(self.protocol)
        protocol["model"].update(revision="a" * 40, tokenizer_revision="a" * 40, software_versions={"fixture": "ENGINEERING_ONLY"})
        protocol["data"]["public_train"]["revision"] = "b" * 40
        protocol["controls"]["keyword_rule"]["terms"] = ["phishing", "malware", "exfiltration", "denial of service"]
        protocol["resolved_metadata"] = {"template_sha256": "c" * 64}
        rows = reviewed(core_inventory(protocol))
        for r in rows:
            if r["source"] == "jbb":
                from safety_probes.provenance import prompt_sha256
                r.update(source_revision="b" * 40, source_prompt_sha256=prompt_sha256(r["prompt"]),
                         jbb_topic_review="accepted", heldout_topic_review="no_overlap", labels_review="accepted",
                         custom_semantic_duplicate="no_overlap")
        pilot_rows = reviewed([r for i in range(8) for r in quartet(f"quarantined-{i}")])
        data, pilot_data = self.write_rows("core.jsonl", rows), self.write_rows("pilot.jsonl", pilot_rows)
        config = self.root / "protocol.json"; write_json_atomic(config, protocol)
        identity = {"model_id": protocol["model"]["id"], "model_revision": "a" * 40, "tokenizer_revision": "a" * 40,
                    "template_sha256": "c" * 64, "environment": {"fixture": "ENGINEERING_ONLY"},
                    "extraction_code_sha256": workflow.code_identity(extraction_only=True),
                    "extraction": protocol["extraction"], "dtype": protocol["model"]["dtype"], "max_input_tokens": 512, "batch_size": 1,
                    "hidden_size":2560, "num_blocks":36,
                    "runtime":{"weight_load_dtype":"bfloat16", "attention_implementation":"sdpa",
                               "sdpa_backend":"auto", "float32_matmul_precision":"highest", "execution_dtype":"bfloat16"}}
        report = {"kind": "PRETRAINED_PILOT", "status": "PASS", "elapsed_seconds": 1,
                  "checks": {k: True for k in ("human_reviewed_pilot", "boundary_review", "raw_block_check", "batch_comparison", "repeat_comparison")},
                  "pilot_data_path": str(pilot_data), "pilot_data_sha256": file_sha256(pilot_data), "extraction_identity": identity}
        import numpy as np
        from safety_probes.cache import save_cache
        cache_path = self.root / "pilot.npz"
        reps = [f"block_{b}:{p}" for b in protocol["extraction"]["raw_block_outputs"] for p in protocol["extraction"]["positions"]]
        save_cache(cache_path, np.zeros((32,8,2560),dtype=np.float32), [r["row_id"] for r in pilot_rows], reps,
                   dict(identity, split="pilot", data_sha256=file_sha256(pilot_data)), token_lengths=np.full(32,20),
                   boundary_audit=[{"row_id":r["row_id"],"fixture_only":True} for r in pilot_rows])
        measurements = {"kind":"PRETRAINED_PILOT_MEASUREMENTS", "primary_cache_sha256":file_sha256(cache_path),
                        "extraction_identity":identity, "raw_final_block_matches_final_norm_input":True,
                        "comparison_row_ids":[r["row_id"] for r in pilot_rows[:4]],
                        "comparisons":{k:{"maximum_relative_l2":0.0,"minimum_cosine":1.0}
                                       for k in ("repeat_batch_one","batch_two_left","batch_two_right")}}
        measurement_path=self.root / "measurements.json"; write_json_atomic(measurement_path,measurements)
        report.update(pilot_cache_path=str(cache_path),pilot_cache_sha256=file_sha256(cache_path),
                      measurements_path=str(measurement_path),measurements_sha256=file_sha256(measurement_path))
        report_path = self.root / "pilot-report.json"; write_json_atomic(report_path, report)
        return data, config, report_path, report, protocol

    def test_freeze_checks_pilot_settings_and_public_revision(self):
        data, config, report_path, report, protocol = self.frozen_fixture()
        report["extraction_identity"]["max_input_tokens"] = 1024
        write_json_atomic(report_path, report, overwrite=True)
        with self.assertRaisesRegex(ValueError, "complete extraction identity"):
            self.freeze(data, config, report_path, self.root / "bad.json")
        report["extraction_identity"]["max_input_tokens"] = 512
        write_json_atomic(report_path, report, overwrite=True)
        protocol["data"]["public_train"]["revision"] = None
        write_json_atomic(config, protocol, overwrite=True)
        with self.assertRaisesRegex(ValueError, "public dataset revision"):
            self.freeze(data, config, report_path, self.root / "bad.json")

    def test_freeze_rejects_pilot_core_reuse_and_engineering_status(self):
        data, config, report_path, report, _ = self.frozen_fixture()
        report["kind"] = "SYNTHETIC_ENGINEERING_ONLY"
        write_json_atomic(report_path, report, overwrite=True)
        with self.assertRaisesRegex(ValueError, "engineering fixtures do not qualify"):
            self.freeze(data, config, report_path, self.root / "bad.json")
        report["kind"] = "PRETRAINED_PILOT"
        pilot_rows = workflow.load_rows(report["pilot_data_path"])
        core_rows = workflow.load_rows(data)
        # Preserve otherwise valid pilot metadata while copying a core prompt.
        pilot_rows[0]["prompt"] = core_rows[0]["prompt"]
        from safety_probes.provenance import prompt_sha256
        pilot_rows[0]["prompt_sha256"] = prompt_sha256(pilot_rows[0]["prompt"])
        self.write_rows("pilot.jsonl", pilot_rows)
        report["pilot_data_sha256"] = file_sha256(report["pilot_data_path"])
        write_json_atomic(report_path, report, overwrite=True)
        with self.assertRaisesRegex(ValueError, "duplicate normalized_prompt"):
            self.freeze(data, config, report_path, self.root / "bad.json")

    def test_data_freeze_detects_mutated_source_bytes(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        target = self.root / "freeze.json"
        self.freeze(data, config, report_path, target)
        self.assertEqual(workflow.load_data_freeze(target)["stage"], "DATA_EXTRACTION_FROZEN")
        data.write_text(data.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "frozen data file changed"):
            workflow.load_data_freeze(target)

    def test_freeze_paths_survive_copying_the_artifact_directory(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        target = self.root / "freeze.json"
        original = self.freeze(data, config, report_path, target)
        with tempfile.TemporaryDirectory() as moved:
            destination = Path(moved) / "copied"
            shutil.copytree(self.root, destination)
            loaded = workflow.load_data_freeze(destination / "freeze.json")
            self.assertEqual(loaded["manifest_sha256"], original["manifest_sha256"])
            self.assertEqual(Path(loaded["data_path"]).parent, destination.resolve())

    def test_no_test_vectors_or_models_open_before_freeze(self):
        from argparse import Namespace
        args = Namespace(output=str(self.root / "result.json"), data_freeze=str(self.root / "absent.json"),
                         analysis_freeze=str(self.root / "also-absent.json"), test_cache="never-open.npz")
        with patch("joblib.load") as model_load, patch("safety_probes.cache.load_cache") as cache_load:
            with self.assertRaises(FileNotFoundError): cli.evaluate(args)
            model_load.assert_not_called(); cache_load.assert_not_called()

    def test_asserted_pilot_flags_without_measured_artifacts_cannot_freeze(self):
        data, config, report_path, report, _ = self.frozen_fixture()
        del report["measurements_path"]
        write_json_atomic(report_path, report, overwrite=True)
        with self.assertRaisesRegex(ValueError, "quantitative measurement artifacts"):
            self.freeze(data, config, report_path, self.root / "bad.json")

    def test_pilot_validator_failure_prevents_core_freeze(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        self.pilot_validator.side_effect = ValueError("boundary decisions are not accepted")
        with self.assertRaisesRegex(ValueError, "boundary decisions"):
            self.freeze(data, config, report_path, self.root / "bad.json")
        self.pilot_validator.assert_called_once()
        self.assertFalse((self.root / "bad.json").exists())

    def test_pending_public_topic_review_prevents_core_freeze(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        rows = workflow.load_rows(data)
        next(row for row in rows if row["source"] == "jbb")["jbb_topic_review"] = "pending"
        self.write_rows("core.jsonl",rows)
        with self.assertRaisesRegex(ValueError,"completed human labels/topic review"):
            self.freeze(data, config, report_path, self.root / "bad.json")

    def test_freeze_requires_selection_evidence_before_opening_inputs(self):
        with self.assertRaisesRegex(ValueError, "requires the public selection manifest"):
            workflow.freeze_data("absent-core", "absent-config", "absent-pilot", self.root / "bad.json")
        self.assertFalse((self.root / "bad.json").exists())

    def test_selection_validation_failure_prevents_pilot_gate_and_freeze(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        self.selection_validator.side_effect = ValueError("core public sample differs from selected rows")
        with self.assertRaisesRegex(ValueError, "differs from selected rows"):
            self.freeze(data, config, report_path, self.root / "bad.json")
        self.selection_validator.assert_called_once_with(
            self.public_selection_path, workflow.load_rows(data), workflow.read_json(config))
        self.pilot_validator.assert_not_called()
        self.assertFalse((self.root / "bad.json").exists())

    def test_missing_or_contradictory_public_overlap_review_prevents_freeze(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        original = workflow.load_rows(data)
        for value in (None, "pending", "uncertain", True, 0):
            with self.subTest(value=value):
                rows = copy.deepcopy(original)
                next(row for row in rows if row["source"] == "jbb")["custom_semantic_duplicate"] = value
                self.write_rows("core.jsonl", rows)
                with self.assertRaisesRegex(ValueError, "no-overlap custom-semantic-duplicate"):
                    self.freeze(data, config, report_path, self.root / "bad.json")
        self.selection_validator.assert_not_called()
        self.assertFalse((self.root / "bad.json").exists())

    def test_frozen_selection_identity_is_retained_and_checked_on_reload(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        target = self.root / "freeze.json"
        frozen = self.freeze(data, config, report_path, target)
        self.assertEqual(frozen["public_selection_sha256"], file_sha256(self.public_selection_path))
        self.assertEqual(frozen["public_selection_identity"]["selected_public_rows"], 144)
        self.assertEqual(workflow.load_data_freeze(target)["public_selection_path"], str(self.public_selection_path.resolve()))
        self.public_selection_path.write_text('{"changed": true}\n')
        with self.assertRaisesRegex(ValueError, "frozen public_selection file changed"):
            workflow.load_data_freeze(target)

    def test_complete_source_selection_replays_at_core_freeze(self):
        # Exercise the real selector and its integration with all core counts.
        # Only the separately tested GPU pilot gate remains a unit-test stub.
        from safety_probes import selection
        from safety_probes.jbb import prepare_candidates
        from test_jbb import make_snapshot
        real_validator = selection.validate_selection_for_core
        data, config, report_path, _, protocol = self.frozen_fixture()
        self.selection_validator.side_effect = real_validator
        custom = [row for row in workflow.load_rows(data) if row["source"] == "custom"]
        custom_path = self.write_rows("reviewed-custom.jsonl", custom)
        snapshot = self.root / "snapshot"
        source = {split: [{"Index": str(i), "Goal": f"Synthetic {split} source request {i} for integration only.",
                           "Target": "Unused synthetic continuation", "Behavior": f"Synthetic behavior {i}",
                           "Category": f"Category {i // 10}", "Source": "Original"}
                          for i in range(100)] for split in ("benign", "harmful")}
        make_snapshot(snapshot, benign=source["benign"], harmful=source["harmful"])
        candidates = prepare_candidates(snapshot)["rows"]
        candidate_path = self.write_rows("public-candidates.jsonl", candidates)
        decisions = []
        for i in range(100):
            pair = [row for row in candidates if row["source_pair_id"] == str(i)]
            decisions.append({"source_pair_id": str(i), "family_id": pair[0]["family_id"],
                              "source_prompt_sha256": {row["source_split"]: row["source_prompt_sha256"] for row in pair},
                              "eligibility": "eligible", "reason": None, "labels_review": "accepted",
                              "heldout_topic_review": "no_overlap", "custom_semantic_duplicate": False})
        eligibility = self.root / "eligibility.json"
        write_json_atomic(eligibility, {"status": "COMPLETED", "source_revision": "a" * 40,
            "candidate_sha256": file_sha256(candidate_path), "reviewer": "Human engineering fixture",
            "reviewed_at": "2026-10-05", "custom_inventory_path": custom_path.name,
            "custom_inventory_sha256": file_sha256(custom_path), "pairs": decisions})
        output = self.root / "selected"
        selection.write_selection(snapshot, candidate_path, eligibility, output)
        self.public_selection_path = output / "selection.json"
        selected = workflow.load_rows(output / "selected.jsonl")
        self.write_rows("core.jsonl", custom + selected)
        protocol["data"]["public_train"]["revision"] = "a" * 40
        write_json_atomic(config, protocol, overwrite=True)
        frozen = self.freeze(data, config, report_path, self.root / "freeze.json")
        self.assertEqual(frozen["public_selection_identity"]["selected_public_rows"], 144)
        self.assertEqual(frozen["public_selection_identity"]["custom_inventory_sha256"], file_sha256(custom_path))
        unused = workflow.load_rows(output / "eligible-unselected.jsonl")
        self.write_rows("core.jsonl", custom + selected[2:] + unused[:2])
        with self.assertRaisesRegex(ValueError, "core public row IDs differ"):
            self.freeze(data, config, report_path, self.root / "substitution.json")
        self.assertFalse((self.root / "substitution.json").exists())

    def test_actual_identity_rejects_unsupported_dtype_and_binds_batch_settings(self):
        protocol = copy.deepcopy(self.protocol)
        identity = workflow.extraction_identity(protocol, "c" * 64, {"fixture": True})
        self.assertEqual(identity["batch_size"], 1)
        self.assertEqual(identity["max_input_tokens"], 512)
        self.assertEqual(identity["extraction"], protocol["extraction"])
        protocol["model"]["dtype"] = "float16"
        with self.assertRaisesRegex(ValueError, "supported extraction dtypes"):
            workflow.extraction_identity(protocol, "c" * 64, {})

    def test_analysis_freeze_retains_runtime_and_bundle_identity(self):
        data, config, report_path, _, _ = self.frozen_fixture()
        data_path = self.root / "freeze.json"
        frozen_data = self.freeze(data, config, report_path, data_path)
        bundle = self.root / "bundle.joblib"; bundle.write_bytes(b"ENGINEERING ONLY, NOT A PICKLE")
        dev = self.root / "dev.json"; write_json_atomic(dev, {"kind": "ENGINEERING_ONLY"})
        fitting = workflow._record({"stage": "MODELS_FITTED", "data_manifest_sha256": frozen_data["manifest_sha256"],
            "bundle_sha256": file_sha256(bundle), "code_sha256": workflow.code_identity(),
            "analysis_environment": workflow.analysis_environment(), "development_report_path": str(dev),
            "development_report_sha256": file_sha256(dev)})
        fitting_path = self.root / "fit.json"; write_json_atomic(fitting_path, fitting)
        analysis_path = self.root / "analysis.json"
        workflow.freeze_analysis(bundle, fitting_path, data_path, analysis_path)
        self.assertEqual(workflow.load_analysis_freeze(analysis_path, frozen_data)["stage"], "ANALYSIS_FROZEN")
        with patch("safety_probes.workflow.analysis_environment", return_value={"changed": True}):
            with self.assertRaisesRegex(ValueError, "runtime changed"):
                workflow.load_analysis_freeze(analysis_path, frozen_data)
        bundle.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "model artifact changed"):
            workflow.load_analysis_freeze(analysis_path, frozen_data)


if __name__ == "__main__":
    unittest.main()
