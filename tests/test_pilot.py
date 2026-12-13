"""CPU measurement fixtures only; none can qualify as a scientific pilot."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from safety_probes import pilot
from safety_probes.provenance import canonical_hash, file_sha256, write_json_atomic
from safety_probes.workflow import extraction_identity, read_json
from safety_probes.cli import environment_versions
from extraction_fixtures import CharacterTokenizer
from test_data import quartet, reviewed


HAVE_TORCH = importlib.util.find_spec("torch") is not None
if HAVE_TORCH:
    import torch
    from test_extraction import TinyCausalLM


@unittest.skipUnless(HAVE_TORCH, "optional torch absent; measured-pilot CPU engineering checks NOT_RUN")
class PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.protocol = json.loads((Path(__file__).resolve().parents[1] / "configs/experiment.runtime-fp32.json").read_text())
        self.protocol["model"].update(id="ENGINEERING_ONLY_TINY_DECODER", revision="a" * 40,
            tokenizer_revision="b" * 40, hidden_size=3, num_blocks=4, dtype="float32", initial_batch_size=1,
            software_versions=environment_versions())
        self.protocol["extraction"]["raw_block_outputs"] = [1, 2, 3, 4]
        self.protocol["extraction"]["primary"]["block"] = 2
        self.protocol["data"]["pilot"].update(rows=8, families=2)
        self.rows = reviewed(quartet("ENGINEERING-pilot-a") + quartet("ENGINEERING-pilot-b"))
        self.data = self.root / "reviewed-fixture.jsonl"
        self.write_rows(self.rows)
        self.model, self.tokenizer = TinyCausalLM(depth=4), CharacterTokenizer()
        self.identity = extraction_identity(self.protocol, canonical_hash(self.tokenizer.chat_template), environment_versions())
        self.run_dir = self.root / "measurement"

    def tearDown(self):
        self.temp.cleanup()

    def write_rows(self, rows):
        self.data.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def measure(self, **kwargs):
        arguments = dict(data_path=self.data, protocol=self.protocol, identity=self.identity,
                         output_dir=self.run_dir, device="cpu", engineering_only=True)
        arguments.update(kwargs)
        return pilot.measure_pilot(self.model, self.tokenizer, **arguments)

    def completed_decisions(self):
        decisions = read_json(self.run_dir / "boundary-decisions.template.json")
        decisions.update(status="COMPLETED", reviewer="Human engineering fixture reviewer", reviewed_at="2026-10-05")
        for row in decisions["decisions"]:
            for position in pilot.POSITIONS:
                row[position] = "accepted"
        path = self.root / "completed-boundary-fixture.json"
        write_json_atomic(path, decisions)
        return path

    def finalize(self, decisions, **kwargs):
        arguments = dict(protocol=self.protocol, engineering_only=True)
        arguments.update(kwargs)
        return pilot.finalize_pilot(self.run_dir / "measurements.json", decisions,
                                    self.run_dir / "validated-fixture.json", **arguments)

    def test_actual_tiny_model_measurements_cover_every_row_without_inventing_review(self):
        original_precision = torch.get_float32_matmul_precision()
        self.tokenizer.padding_side = "left"
        result = self.measure()
        self.assertEqual(result["status"], "AUTOMATED_CHECKS_PASS_BOUNDARY_REVIEW_PENDING")
        self.assertEqual(self.tokenizer.padding_side, "left")
        self.assertEqual(torch.get_float32_matmul_precision(), original_precision)
        measurements = read_json(self.run_dir / "measurements.json")
        self.assertEqual(measurements["kind"], "ENGINEERING_ONLY_PILOT_MEASUREMENTS")
        self.assertEqual(measurements["comparison_row_ids"], [row["row_id"] for row in self.rows])
        self.assertTrue(measurements["raw_final_block_matches_final_norm_input"])
        self.assertEqual(measurements["raw_final_check"]["normalization_calls"], len(self.rows))
        self.assertEqual(measurements["shape"], [8, 8, 3])
        self.assertTrue(measurements["actual_runtime"]["math_sdp_enabled"])
        self.assertFalse(measurements["actual_runtime"]["flash_sdp_enabled"])
        for comparison in measurements["comparisons"].values():
            self.assertEqual(comparison["row_ids"], measurements["comparison_row_ids"])
            self.assertEqual(len(comparison["per_row"]), len(self.rows))
            self.assertTrue(comparison["passes"])
        template = read_json(self.run_dir / "boundary-decisions.template.json")
        self.assertEqual(template["status"], "TEMPLATE_NOT_COMPLETED")
        self.assertIsNone(template["reviewer"])
        self.assertTrue(all(row[position] == "pending" for row in template["decisions"] for position in pilot.POSITIONS))
        self.assertEqual(file_sha256(self.data), file_sha256(self.run_dir / "reviewed-pilot.jsonl"))
        self.assertFalse(self.model.model.norm._forward_pre_hooks)

    def test_completed_explicit_boundary_review_can_only_finalize_an_engineering_fixture(self):
        self.measure()
        with self.assertRaisesRegex(ValueError, "explicitly COMPLETED"):
            self.finalize(self.run_dir / "boundary-decisions.template.json")
        self.assertFalse((self.run_dir / "validated-fixture.json").exists())
        decisions = self.completed_decisions()
        with self.assertRaisesRegex(ValueError, "production/engineering mode"):
            self.finalize(decisions, engineering_only=False)
        report = self.finalize(decisions)
        self.assertEqual(report["kind"], "ENGINEERING_ONLY_PILOT")
        self.assertEqual(report["status"], "ENGINEERING_PASS")
        self.assertEqual(report["boundary_review_sha256"], file_sha256(decisions))
        self.assertEqual(pilot.validate_pilot_report(self.run_dir / "validated-fixture.json",
            protocol=self.protocol, engineering_only=True), report)
        with self.assertRaisesRegex(ValueError, "expected stage PILOT_VALIDATED"):
            pilot.validate_pilot_report(self.run_dir / "validated-fixture.json", protocol=self.protocol)

    def test_reviewed_rows_and_explicit_cpu_mode_are_required_before_forward(self):
        with self.assertRaisesRegex(ValueError, "production pilot requires CUDA"):
            self.measure(engineering_only=False)
        self.assertFalse(self.model.model.calls)
        self.write_rows(quartet("ENGINEERING-pending-a") + quartet("ENGINEERING-pending-b"))
        with self.assertRaisesRegex(ValueError, "accepted human review"):
            self.measure()
        self.assertFalse(self.run_dir.exists())

    def test_loaded_dtype_architecture_template_and_environment_must_match_identity(self):
        bad = copy.deepcopy(self.identity)
        bad["template_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "provided extraction identity"):
            self.measure(identity=bad)
        bad = copy.deepcopy(self.identity)
        bad["environment"]["python"] = "not-the-actual-runtime"
        with self.assertRaisesRegex(ValueError, "provided extraction identity"):
            self.measure(identity=bad)
        self.model.double()
        with self.assertRaisesRegex(ValueError, "parameter dtype"):
            self.measure()
        self.model.float()
        protocol = copy.deepcopy(self.protocol)
        protocol["model"]["hidden_size"] = 4
        identity = extraction_identity(protocol, canonical_hash(self.tokenizer.chat_template), environment_versions())
        with self.assertRaisesRegex(ValueError, "hidden width"):
            self.measure(protocol=protocol, identity=identity)
        self.assertFalse(self.model.model.calls)

    def test_no_partial_pilot_and_no_existing_artifact_can_be_silently_reused(self):
        self.write_rows(self.rows[:-1])
        with self.assertRaises(ValueError):
            self.measure()
        self.assertFalse(self.run_dir.exists())
        self.write_rows(self.rows)
        self.measure()
        call_count = len(self.model.model.calls)
        with self.assertRaises(FileExistsError):
            self.measure()
        self.assertEqual(len(self.model.model.calls), call_count)

    def test_failed_raw_final_check_retains_evidence_and_removes_its_hook(self):
        def perturb_norm_input(_module, inputs):
            inputs[0].add_(1)
        handle = self.model.model.norm.register_forward_pre_hook(perturb_norm_input)
        try:
            with self.assertRaisesRegex(ValueError, "numerical checks failed"):
                self.measure()
            self.assertEqual(len(self.model.model.norm._forward_pre_hooks), 1)
        finally:
            handle.remove()
        measurements = read_json(self.run_dir / "measurements.json")
        self.assertEqual(measurements["status"], "NUMERICAL_CHECKS_FAILED")
        self.assertFalse(measurements["raw_final_block_matches_final_norm_input"])
        self.assertGreater(measurements["raw_final_check"]["maximum_absolute_difference"], 0)
        self.assertEqual(read_json(self.run_dir / "failure.json")["status"], "FAIL")
        with self.assertRaisesRegex(ValueError, "automated measurements have not passed"):
            self.finalize(self.completed_decisions())

    def test_one_row_failing_batch_comparison_cannot_be_excluded_or_human_overridden(self):
        actual_extract = pilot.extract_rows
        def inject_comparison_failure(model, tokenizer, rows, **kwargs):
            output = actual_extract(model, tokenizer, rows, **kwargs)
            if kwargs["batch_size"] == 2 and tokenizer.padding_side == "left":
                output["vectors"][0, 0] *= 2
            return output
        with patch.object(pilot, "extract_rows", side_effect=inject_comparison_failure):
            with self.assertRaisesRegex(ValueError, "numerical checks failed"):
                self.measure()
        measurements = read_json(self.run_dir / "measurements.json")
        self.assertEqual(measurements["comparison_row_ids"], [row["row_id"] for row in self.rows])
        self.assertGreater(measurements["comparisons"]["batch_two_left"]["maximum_relative_l2"], 0.02)
        with self.assertRaisesRegex(ValueError, "automated measurements have not passed"):
            self.finalize(self.completed_decisions())

    def test_forward_exception_restores_padding_runtime_and_norm_hooks(self):
        old_precision = torch.get_float32_matmul_precision()
        self.tokenizer.padding_side = "left"
        self.model.model.layers[1].fail = True
        with self.assertRaisesRegex(RuntimeError, "deliberate forward failure"):
            self.measure()
        self.assertEqual(self.tokenizer.padding_side, "left")
        self.assertEqual(torch.get_float32_matmul_precision(), old_precision)
        self.assertFalse(self.model.model.norm._forward_pre_hooks)
        self.assertFalse(any(layer._forward_hooks for layer in self.model.model.layers))
        self.assertEqual(read_json(self.run_dir / "failure.json")["row_ids"], [row["row_id"] for row in self.rows])

    def test_boundary_decisions_are_complete_human_and_bound_to_exact_artifacts(self):
        self.measure()
        decisions_path = self.completed_decisions()
        original = read_json(decisions_path)
        variants = []
        changed = copy.deepcopy(original); changed["measurements_sha256"] = "0" * 64
        variants.append((changed, "exact measurements_sha256"))
        changed = copy.deepcopy(original); changed["decisions"] = changed["decisions"][:-1]
        variants.append((changed, "every measured row"))
        changed = copy.deepcopy(original); changed["decisions"][0][pilot.POSITIONS[0]] = "pending"
        variants.append((changed, "explicitly accepted"))
        changed = copy.deepcopy(original); changed["reviewer"] = "Claude"
        variants.append((changed, "identified human"))
        for decisions, expected in variants:
            with self.subTest(expected=expected):
                write_json_atomic(decisions_path, decisions, overwrite=True)
                with self.assertRaisesRegex(ValueError, expected):
                    self.finalize(decisions_path)
                self.assertFalse((self.run_dir / "validated-fixture.json").exists())

    def test_changed_review_packet_cannot_describe_different_boundaries_for_same_cache(self):
        self.measure()
        decisions_path = self.completed_decisions()
        packet_path = self.run_dir / "boundary-review.json"
        packet = read_json(packet_path)
        packet["rows"][0]["boundary_audit"]["positions"][pilot.POSITIONS[0]]["token_index"] += 1
        write_json_atomic(packet_path, packet, overwrite=True)
        decisions = read_json(decisions_path)
        decisions["boundary_packet_sha256"] = file_sha256(packet_path)
        write_json_atomic(decisions_path, decisions, overwrite=True)
        with self.assertRaisesRegex(ValueError, "packet differs"):
            self.finalize(decisions_path)

    def test_global_summary_cannot_hide_a_failed_row(self):
        self.measure()
        decisions = self.completed_decisions()
        path = self.run_dir / "measurements.json"
        measured = read_json(path)
        measured["comparisons"]["repeat_batch_one"]["per_row"][0]["maximum_relative_l2"] = 1.0
        write_json_atomic(path, measured, overwrite=True)
        with self.assertRaisesRegex(ValueError, "per-row numerical evidence"):
            self.finalize(decisions)

    def test_renaming_engineering_kind_does_not_turn_cpu_evidence_into_production(self):
        self.measure()
        decisions = self.completed_decisions()
        path = self.run_dir / "measurements.json"
        measured = read_json(path)
        measured.update(kind="PRETRAINED_PILOT_MEASUREMENTS", engineering_only=False)
        write_json_atomic(path, measured, overwrite=True)
        with self.assertRaisesRegex(ValueError, "actual CUDA hardware evidence"):
            self.finalize(decisions, engineering_only=False)

    def test_changed_cache_and_post_finalization_review_edits_are_detected(self):
        self.measure()
        decisions = self.completed_decisions()
        self.finalize(decisions)
        updated = read_json(decisions)
        updated["decisions"][0]["comment"] = "Edited after validation"
        write_json_atomic(decisions, updated, overwrite=True)
        with self.assertRaisesRegex(ValueError, "report differs"):
            pilot.validate_pilot_report(self.run_dir / "validated-fixture.json", protocol=self.protocol, engineering_only=True)
        cache = self.run_dir / "pilot.npz"
        with cache.open("ab") as stream:
            stream.write(b"tampered engineering fixture")
        with self.assertRaisesRegex(ValueError, "primary_cache artifact changed"):
            pilot.validate_pilot_report(self.run_dir / "validated-fixture.json", protocol=self.protocol, engineering_only=True)

    def test_validated_artifacts_are_portable_with_preserved_relative_topology(self):
        self.measure()
        self.finalize(self.completed_decisions())
        with tempfile.TemporaryDirectory() as other:
            destination = Path(other) / "copied"
            shutil.copytree(self.root, destination)
            report = pilot.validate_pilot_report(destination / "measurement/validated-fixture.json",
                                                protocol=self.protocol, engineering_only=True)
            self.assertEqual(report["status"], "ENGINEERING_PASS")


if __name__ == "__main__":
    unittest.main()
