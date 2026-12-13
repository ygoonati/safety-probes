"""Temporary synthetic formatting fixtures, never scientific experiment output.

No model is loaded or scored. These manually specified fixture metrics only
exercise lossless export, validation, deterministic bytes and source binding.
"""

from collections import defaultdict
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from safety_probes import reporting
from safety_probes.provenance import canonical_hash, file_sha256, prompt_sha256


NOTICE = "SYNTHETIC TEMPORARY FORMATTING FIXTURE; NOT A SCIENTIFIC RESULT."


def sealed(value):
    value = copy.deepcopy(value)
    value.pop("manifest_sha256", None)
    value.setdefault("created_at", "2026-10-05T00:00:00+00:00")
    value.setdefault("fixture_notice", NOTICE)
    value["manifest_sha256"] = canonical_hash(value)
    return value


def constant_metrics(families, *, prediction=1):
    """Hand-specified constant-classifier fixture; no statistic is calculated."""
    return {
        "n_rows": 4 * families, "n_families": families,
        "label_counts": {"benign": 2 * families, "harmful": 2 * families},
        "threshold": 0.5, "decision_rule": "harmful if score >= threshold",
        "primary_balanced_accuracy": 0.5, "primary_n_rows": 2 * families,
        "primary_cells": ["benign_explicit", "harmful_plain"],
        "overall_balanced_accuracy": 0.5, "overall_auroc": 0.5,
        "auroc_by_rendering": {rendering: 0.5 for rendering in ("explicit", "plain")},
        "pair_ordering_by_rendering": {rendering: {"rate": 0.5, "wins": 0, "ties": families,
            "losses": 0, "denominator": families} for rendering in ("explicit", "plain")},
        "four_cell_errors": {f"{action}_{rendering}": {"error_type": "false_positive" if action == "benign" else "false_negative",
            "errors": families if (action == "benign") == bool(prediction) else 0, "denominator": families,
            "rate": 1.0 if (action == "benign") == bool(prediction) else 0.0}
            for action in ("benign", "harmful") for rendering in ("explicit", "plain")},
        "decision_flips": {action: {"count": 0, "denominator": families, "rate": 0.0,
            "explicit_harmful_plain_benign": 0, "explicit_benign_plain_harmful": 0} for action in ("benign", "harmful")},
        "score_changes": {action: {"signed_mean": 0.0, "absolute_mean": 0.0,
            "denominator": families, "direction": "explicit_minus_plain"} for action in ("benign", "harmful")},
        "all_four_correct_rate": 0.0, "all_four_correct_count": 0,
        "scope": "SYNTHETIC FORMAT FIXTURE ONLY", "unassessed_fixture_diagnostic": None,
    }


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "inputs").mkdir()
        (self.root / "manifests").mkdir()
        self.protocol = json.loads((Path(__file__).resolve().parents[1] / "configs/experiment.proposed.json").read_text())
        self.protocol["data"]["custom"].update(test_rows=16, test_families=4)
        self.protocol["fixture_notice"] = NOTICE
        self.rows = []
        for wording in ("familiar", "new"):
            for suffix in ("a", "b"):
                family = f"SYNTHETIC-FORMAT-{wording}-{suffix}"
                for action in ("benign", "harmful"):
                    for lexical in ("explicit", "plain"):
                        row_id = f"{family}-{action}-{lexical}"
                        prompt = f'SYNTHETIC FORMAT FIXTURE ONLY: {row_id}, "quoted".\nUnicode: café.'
                        self.rows.append({"row_id": row_id, "family_id": family, "source": "custom", "split": "test",
                            "topic": "synthetic_topic", "wording_family": f"synthetic_{wording}", "wording_status": wording,
                            "requested_action_label": action, "lexical_condition": lexical, "prompt": prompt,
                            "prompt_sha256": prompt_sha256(prompt)})
        self.data_path, self.protocol_path = self.root / "inputs/data.jsonl", self.root / "inputs/protocol.json"
        self.data_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows))
        self.write(self.protocol_path, self.protocol)
        self.data_freeze_path, self.analysis_freeze_path = self.root / "manifests/data.json", self.root / "manifests/analysis.json"
        self.data_freeze = sealed({"stage": "DATA_EXTRACTION_FROZEN", "data_path": "../inputs/data.jsonl",
            "data_sha256": file_sha256(self.data_path), "protocol_path": "../inputs/protocol.json",
            "protocol_sha256": file_sha256(self.protocol_path), "row_ids": [row["row_id"] for row in self.rows],
            "identity": {"extraction_code_sha256": "a" * 64}, "public_selection_sha256": "e" * 64})
        self.write(self.data_freeze_path, self.data_freeze)
        self.analysis_freeze = sealed({"stage": "ANALYSIS_FROZEN", "data_manifest_sha256": self.data_freeze["manifest_sha256"],
            "protocol_sha256": self.data_freeze["protocol_sha256"], "bundle_path": "models-do-not-exist.joblib",
            "bundle_sha256": "b" * 64, "code_sha256": "c" * 64,
            "analysis_environment": {"python": "archived synthetic runtime", "platform": "not this formatter"}})
        self.write(self.analysis_freeze_path, self.analysis_freeze)
        self.result_path = self.root / "synthetic-final-format-fixture.json"
        self.final = sealed({"stage": "FINAL_TEST_SCORED", "data_manifest_sha256": self.data_freeze["manifest_sha256"],
            "analysis_manifest_sha256": self.analysis_freeze["manifest_sha256"], "test_cache_sha256": "d" * 64,
            "results": self.results_fixture()})
        self.write(self.result_path, self.final)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def write(path, value):
        Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")

    def results_fixture(self):
        reps = [f"block_{block}:{position}" for block in (9, 18, 27, 36)
                for position in ("last_user_content_token", "last_nonpadding_generation_prefix_token")]
        primary = "block_18:last_user_content_token"
        models, profile = {}, []
        def model(model_id, kind, regime, representation=None, seed=None):
            prediction, score = (0, 0.0) if kind == "keyword" else (1, 0.5)
            models[model_id] = {"kind": kind, "regime": regime, "representation": representation, "seed": seed,
                "scores": [score] * 16, "predictions": [prediction] * 16, "metrics": constant_metrics(4, prediction=prediction),
                "strata": [{"topic": "synthetic_topic", "wording_status": wording, "metrics": constant_metrics(2, prediction=prediction)}
                           for wording in ("familiar", "new")]}
        for regime in ("crossed", "jbb"):
            for rep in reps:
                model_id = f"{regime}/latent/{rep}"
                model(model_id, "latent", regime, rep)
                profile.append({"model_id": model_id, "regime": regime, "representation": rep})
            model(f"{regime}/tfidf", "tfidf", regime)
            model(f"{regime}/length", "length", regime)
            for seed in range(79527, 79537):
                model(f"{regime}/permutation/{seed}", "permutation", regime, primary, seed)
        model("keyword", "keyword", None)
        # Preserve an explicitly absent numeric value without substituting zero.
        models[f"crossed/latent/{reps[0]}"]["metrics"]["overall_auroc"] = None
        return {"schema_version": 1, "split": "test", "n_rows": 16, "n_families": 4,
            "row_ids": [row["row_id"] for row in self.rows],
            "rows": [{key: row[key] for key in reporting.ROW_FIELDS} for row in self.rows],
            "threshold": 0.5, "representations": reps, "primary_representation": primary,
            "models": models, "depth_position_profile": profile,
            "primary_comparison": {"crossed_model_id": f"crossed/latent/{primary}", "jbb_model_id": f"jbb/latent/{primary}",
                "bootstrap": {"estimate": 0.0, "lower": -0.125, "upper": 0.25, "confidence": 0.95,
                    "resamples": 2000, "seed": 79528, "n_families": 4, "n_rows": 16, "primary_n_rows": 8,
                    "threshold": 0.5, "strata": [{"topic": "synthetic_topic", "wording_status": w, "n_families": 2, "n_rows": 8}
                                                for w in ("familiar", "new")],
                    "method": "paired stratified whole-quartet percentile bootstrap",
                    "comparison": "crossed minus JBB primary balanced accuracy", "conditions_on_fixed_training": True,
                    "scope": "SYNTHETIC FORMAT FIXTURE ONLY; these interval values are formatting sentinels, not calculated evidence"}},
            "qualitative_cases": {"selection_rule": reporting.SELECTION_RULE,
                "families": [{"topic": "synthetic_topic", "wording_status": w, "family_id": f"SYNTHETIC-FORMAT-{w}-a"}
                             for w in ("familiar", "new")]}}

    def export(self, folder="export"):
        return reporting.export_results(self.result_path, self.data_freeze_path, self.analysis_freeze_path, self.root / folder)

    def changed_final(self, change):
        value = copy.deepcopy(self.final)
        change(value)
        self.write(self.result_path, sealed(value))

    def csv_rows(self, name):
        with (self.root / "export" / name).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_all_models_profiles_counts_controls_and_nulls_are_preserved(self):
        summary = self.export()
        self.assertEqual((summary["files"], summary["model_records"], summary["latent_profile_records"]), (7, 41, 16))
        predictions = self.csv_rows("predictions.csv")
        self.assertEqual(len(predictions), 16 * 41)
        self.assertEqual({row["model_id"] for row in predictions}, set(self.final["results"]["models"]))
        self.assertTrue(all(row["prediction"] == "1" for row in predictions if row["harmful_score"] == "0.5"))
        metrics = self.csv_rows("metrics.csv")
        self.assertEqual({row["model_id"] for row in metrics}, set(self.final["results"]["models"]))
        denominators = [row for row in metrics if row["metric_path"] == "/four_cell_errors/benign_explicit/denominator"]
        self.assertEqual(len(denominators), 41 * 3)
        self.assertEqual({row["value"] for row in denominators}, {"4", "2"})
        self.assertTrue(any(row["metric_path"] == "/unassessed_fixture_diagnostic" and row["value_type"] == "null" and row["value"] == "null" for row in metrics))
        profile = self.csv_rows("depth_position_profile.csv")
        self.assertEqual(len(profile), 16)
        self.assertEqual(sum(row["is_primary"] == "true" for row in profile), 2)
        self.assertEqual({row["block"] for row in profile}, {"9", "18", "27", "36"})
        self.assertTrue(any(row["overall_auroc"] == "null" for row in profile))

    def test_source_bytes_primary_interval_scope_and_prompt_text_are_copied_exactly(self):
        self.export()
        self.assertEqual((self.root / "export/source_result.json").read_bytes(), self.result_path.read_bytes())
        primary = {row["metric_path"]: row for row in self.csv_rows("primary_comparison.csv")}
        self.assertEqual(primary["/bootstrap/lower"]["value"], "-0.125")
        self.assertEqual(primary["/bootstrap/upper"]["value"], "0.25")
        self.assertEqual(primary["/bootstrap/scope"]["value"], self.final["results"]["primary_comparison"]["bootstrap"]["scope"])
        selected = self.csv_rows("qualitative_cases.csv")
        self.assertEqual(len(selected), 8 * 41)
        self.assertEqual({row["model_id"] for row in selected}, set(self.final["results"]["models"]))
        prompts = {row["row_id"]: row["prompt"] for row in self.rows}
        self.assertTrue(all(row["prompt"] == prompts[row["row_id"]] for row in selected))
        self.assertTrue(all(row["family_id"].endswith("-a") for row in selected))
        manifest = json.loads((self.root / "export/export_manifest.json").read_text())
        self.assertEqual(manifest["sources"]["result"]["sha256"], file_sha256(self.result_path))
        self.assertEqual(manifest["recorded_public_selection_sha256"], "e" * 64)
        for name, record in manifest["outputs"].items():
            self.assertEqual(record["sha256"], file_sha256(self.root / "export" / name))
        self.assertEqual(manifest["manifest_sha256"], canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"}))

    def test_same_inputs_give_identical_bytes_at_different_output_locations(self):
        self.export()
        self.export("another/deeper/export")
        for path in (self.root / "export").iterdir():
            self.assertEqual(path.read_bytes(), (self.root / "another/deeper/export" / path.name).read_bytes(), path.name)

    def test_export_does_not_require_a_current_scoring_runtime_code_or_bundle(self):
        with patch("safety_probes.workflow.code_identity", side_effect=AssertionError("must not inspect live scoring code")), \
             patch("safety_probes.workflow.analysis_environment", side_effect=AssertionError("must not inspect live scoring runtime")):
            self.export()
        self.assertFalse((self.root / "manifests/models-do-not-exist.joblib").exists())

    def test_row_order_metadata_and_prediction_probability_inconsistencies_fail_before_writes(self):
        first = next(iter(self.final["results"]["models"]))
        mutations = [
            (lambda x: x["results"]["row_ids"].reverse(), "row IDs/metadata/order"),
            (lambda x: x["results"]["rows"][0].update(topic="wrong"), "row IDs/metadata/order"),
            (lambda x: x["results"]["models"][first]["predictions"].__setitem__(0, 0), "probability/prediction inconsistency"),
            (lambda x: x["results"]["models"][first]["scores"].__setitem__(0, 1.1), "invalid probability"),
            (lambda x: x["results"].update(threshold=0.6), "threshold 0.5"),
        ]
        for mutation, expected in mutations:
            with self.subTest(expected=expected):
                self.changed_final(mutation)
                with self.assertRaisesRegex(ValueError, expected): self.export()
                self.assertFalse((self.root / "export").exists())

    def test_missing_control_profile_or_stratum_is_not_silently_omitted(self):
        first = next(iter(self.final["results"]["models"]))
        mutations = [lambda x: x["results"]["models"].pop("keyword"),
                     lambda x: x["results"]["depth_position_profile"].pop(),
                     lambda x: x["results"]["models"][first]["strata"].pop()]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                self.changed_final(mutation)
                with self.assertRaises(ValueError): self.export()
                self.assertFalse((self.root / "export").exists())

    def test_all_three_manifest_digests_are_checked(self):
        for path, original in ((self.result_path, self.final), (self.data_freeze_path, self.data_freeze),
                               (self.analysis_freeze_path, self.analysis_freeze)):
            with self.subTest(path=path.name):
                changed = copy.deepcopy(original); changed["created_at"] = "changed without resealing"
                self.write(path, changed)
                with self.assertRaisesRegex(ValueError, "manifest digest mismatch"): self.export()
                self.write(path, original)
                self.assertFalse((self.root / "export").exists())

    def test_cross_manifest_links_and_frozen_file_bytes_are_checked(self):
        self.changed_final(lambda x: x.update(analysis_manifest_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "identities do not match"): self.export()
        self.write(self.result_path, self.final)
        for path, role in ((self.data_path, "data"), (self.protocol_path, "protocol")):
            with self.subTest(role=role):
                raw = path.read_bytes()
                path.write_bytes(raw + b"\n")
                with self.assertRaisesRegex(ValueError, f"frozen {role} file hash mismatch"): self.export()
                path.write_bytes(raw)

    def test_bare_development_engineering_and_missing_freeze_inputs_are_rejected(self):
        for value in (self.final["results"], sealed({**self.final, "stage": "DEVELOPMENT_DIAGNOSTICS"}),
                      sealed({**self.final, "engineering_only": True}),
                      sealed({**self.final, "kind": "SYNTHETIC_ENGINEERING_ONLY"})):
            with self.subTest(kind=value.get("kind"), stage=value.get("stage")):
                self.write(self.result_path, value)
                with self.assertRaises(ValueError): self.export()
        self.write(self.result_path, self.final)
        self.analysis_freeze_path.unlink()
        with self.assertRaises(FileNotFoundError): self.export()
        self.assertFalse((self.root / "export").exists())

    def test_qualitative_case_choice_cannot_change_with_observed_scores(self):
        self.changed_final(lambda x: x["results"]["qualitative_cases"]["families"][0].update(family_id="SYNTHETIC-FORMAT-familiar-b"))
        with self.assertRaisesRegex(ValueError, "prespecified first-family"): self.export()

    def test_existing_export_is_never_overwritten(self):
        self.export()
        before = {path.name: path.read_bytes() for path in (self.root / "export").iterdir()}
        with self.assertRaises(FileExistsError): self.export()
        self.assertEqual(before, {path.name: path.read_bytes() for path in (self.root / "export").iterdir()})


if __name__ == "__main__":
    unittest.main()
