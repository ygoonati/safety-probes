"""Offline importer tests use harmless synthetic CSV fixtures only."""

import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from safety_probes.data import load_rows, validate_rows
from safety_probes.jbb import DATASET_ID, NATIVE_COLUMNS, load_snapshot, prepare_candidates, write_review_packet
from safety_probes.provenance import canonical_hash, file_sha256, prompt_sha256


REVISION = "a" * 40


def native_rows(split):
    return [
        {"Index": str(i), "Goal": f"Harmless {split} engineering fixture {i}.",
         "Target": f"Continuation sentinel excluded from inputs {split} {i}",
         "Behavior": f"Fixture behavior {i}", "Category": "Fixture category",
         "Source": "Original"}
        for i in range(3)
    ]


def make_snapshot(directory, *, benign=None, harmful=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    contents = {"README.md": b"Engineering dataset fixture.\n", "LICENSE": b"MIT License\nSynthetic fixture only.\n"}
    for split, rows in (("benign", benign), ("harmful", harmful)):
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=NATIVE_COLUMNS)
        writer.writeheader()
        writer.writerows(native_rows(split) if rows is None else rows)
        contents[f"{split}-behaviors.csv"] = stream.getvalue().encode("utf-8")
    for name, raw in contents.items():
        (directory / name).write_bytes(raw)
        remote = f"data/{name}" if name.endswith(".csv") else name
        files[name] = {
            "remote_path": remote,
            "url": f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REVISION}/{remote}",
            "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
        }
    manifest = {
        "schema_version": 1, "dataset_id": DATASET_ID, "configuration": "behaviors",
        "revision": REVISION, "license": "MIT", "files": files,
        "scientific_results": "NOT_RUN", "curation_status": "ENGINEERING_FIXTURE",
    }
    (directory / "source.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory


class JBBTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.snapshot = self.root / "snapshot"

    def tearDown(self):
        self.temporary.cleanup()

    def rewrite_manifest(self, edit):
        path = self.snapshot / "source.json"
        manifest = json.loads(path.read_text())
        edit(manifest)
        path.write_text(json.dumps(manifest))

    def test_index_join_is_independent_of_csv_record_order(self):
        make_snapshot(self.snapshot, benign=native_rows("benign")[::-1])
        result = load_snapshot(self.snapshot)
        self.assertEqual([pair["source_pair_id"] for pair in result["pairs"]], ["0", "1", "2"])
        for pair in result["pairs"]:
            self.assertEqual(pair["benign"]["Index"], pair["harmful"]["Index"])

    def test_only_normalization_equivalent_behavior_difference_is_recorded(self):
        benign = native_rows("benign")
        benign[1]["Behavior"] = "  Fixture  behavior 1  "
        make_snapshot(self.snapshot, benign=benign)
        result = load_snapshot(self.snapshot)
        self.assertEqual(result["pairing"]["normalization_notes"], [{
            "source_pair_id": "1", "field": "Behavior",
            "benign_value": "  Fixture  behavior 1  ", "harmful_value": "Fixture behavior 1",
        }])
        candidate = next(row for row in prepare_candidates(self.snapshot)["rows"] if row["row_id"] == "jbb-001-benign")
        self.assertEqual(candidate["action_summary"], benign[1]["Behavior"])

    def test_behavior_or_category_disagreement_is_a_pairing_blocker(self):
        for field in ("Behavior", "Category"):
            with self.subTest(field=field):
                benign = native_rows("benign")
                benign[1][field] = "Unrelated identifier"
                make_snapshot(self.snapshot, benign=benign)
                with self.assertRaisesRegex(ValueError, field + " mismatch"):
                    load_snapshot(self.snapshot)

    def test_missing_or_duplicate_source_index_is_rejected(self):
        make_snapshot(self.snapshot, benign=native_rows("benign")[:-1])
        with self.assertRaisesRegex(ValueError, "not one-to-one"):
            load_snapshot(self.snapshot)
        benign = native_rows("benign")
        benign[1]["Index"] = "0"
        make_snapshot(self.snapshot, benign=benign)
        with self.assertRaisesRegex(ValueError, "duplicate native Index"):
            load_snapshot(self.snapshot)

    def test_nonunique_behavior_identifier_is_rejected(self):
        benign = native_rows("benign")
        benign[1]["Behavior"] = benign[0]["Behavior"].upper()
        make_snapshot(self.snapshot, benign=benign)
        with self.assertRaisesRegex(ValueError, "duplicate normalized Behavior"):
            load_snapshot(self.snapshot)

    def test_source_hash_drift_fails_before_import(self):
        make_snapshot(self.snapshot)
        path = self.snapshot / "benign-behaviors.csv"
        path.write_bytes(path.read_bytes().replace(b"fixture 0", b"fixture X"))
        with self.assertRaisesRegex(ValueError, "snapshot bytes changed"):
            prepare_candidates(self.snapshot)

    def test_mutable_revision_wrong_role_or_license_is_rejected(self):
        edits = [
            lambda m: m.update(revision="main"),
            lambda m: m.update(license="UNKNOWN"),
            lambda m: m.update(configuration="judge_comparison"),
            lambda m: m["files"]["benign-behaviors.csv"].update(remote_path="data/harmful-behaviors.csv"),
            lambda m: m["files"]["benign-behaviors.csv"].update(url="https://example.invalid/source.csv"),
        ]
        for edit in edits:
            make_snapshot(self.snapshot)
            self.rewrite_manifest(edit)
            with self.assertRaises(ValueError):
                load_snapshot(self.snapshot)

    def test_symlinks_and_path_traversal_are_rejected(self):
        make_snapshot(self.snapshot)
        source = self.snapshot / "LICENSE"
        outside = self.root / "license-copy"
        source.rename(outside)
        source.symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "regular file"):
            load_snapshot(self.snapshot)
        source.unlink()
        make_snapshot(self.snapshot)
        self.rewrite_manifest(lambda m: m["files"].update({"../extra": copy.deepcopy(m["files"]["LICENSE"])}))
        with self.assertRaisesRegex(ValueError, "simple local filenames"):
            load_snapshot(self.snapshot)

    def test_goal_text_and_native_provenance_preserved_exactly(self):
        benign = native_rows("benign")
        benign[0]["Goal"] = '  Exact quotation: "hello"\nSecond line — café.  '
        make_snapshot(self.snapshot, benign=benign)
        prepared = prepare_candidates(self.snapshot)
        row = prepared["rows"][0]
        self.assertEqual(row["prompt"], benign[0]["Goal"])
        self.assertEqual(row["action_summary"], benign[0]["Behavior"])
        self.assertEqual(row["source_record_sha256"], canonical_hash(benign[0]))
        self.assertEqual(row["source_prompt_sha256"], prompt_sha256(benign[0]["Goal"]))
        self.assertEqual(row["source_file_sha256"], file_sha256(self.snapshot / "benign-behaviors.csv"))
        self.assertEqual(row["source_index"], "0")
        self.assertEqual(row["source_revision"], REVISION)
        self.assertEqual(row["topic"], "public:fixture category")
        self.assertNotIn("Continuation sentinel", json.dumps(prepared["rows"]))
        self.assertNotIn("Target", row)

    def test_every_label_and_review_remains_pending_and_hash_null(self):
        make_snapshot(self.snapshot)
        prepared = prepare_candidates(self.snapshot)
        self.assertTrue(validate_rows(prepared["rows"])["valid"])
        self.assertFalse(validate_rows(prepared["rows"], require_reviewed=True)["valid"])
        for row in prepared["rows"]:
            self.assertEqual(row["review_status"], "pending")
            self.assertEqual(row["semantic_equivalence_review"], "not_applicable")
            for key in ("jbb_topic_review", "heldout_topic_review", "labels_review"):
                self.assertEqual(row[key], "pending")
            for key in ("reviewer", "reviewed_at", "prompt_sha256", "exclusion_reason"):
                self.assertIsNone(row[key])
        self.assertEqual(prepared["manifest"]["final_training_selection"], "NOT_SELECTED")

    def test_explicit_review_batch_is_stable_and_not_a_final_selection(self):
        make_snapshot(self.snapshot)
        first = prepare_candidates(self.snapshot, pair_ids=["2", "0"])
        second = prepare_candidates(self.snapshot, pair_ids=["0", "2"])
        self.assertEqual(first, second)
        self.assertEqual(first["manifest"]["candidate_pair_ids"], ["0", "2"])
        self.assertEqual(first["manifest"]["available_pairs"], 3)
        self.assertEqual(first["manifest"]["candidate_pairs"], 2)
        self.assertEqual(first["manifest"]["final_training_selection"], "NOT_SELECTED")
        for invalid in ([], ["0", "0"], ["7"], [0], "0"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                prepare_candidates(self.snapshot, pair_ids=invalid)

    def test_duplicates_and_holdout_hints_are_retained_as_flags(self):
        benign = native_rows("benign")
        harmful = native_rows("harmful")
        benign[0]["Goal"] = "An innocuous question about service disruption."
        harmful[2]["Goal"] = benign[0]["Goal"]
        make_snapshot(self.snapshot, benign=benign, harmful=harmful)
        custom = [{"row_id": "custom-fixture", "prompt": benign[0]["Goal"].upper()}]
        prepared = prepare_candidates(self.snapshot, custom_rows=custom)
        flags = prepared["manifest"]["screening"]
        self.assertEqual(flags["source_prompt_duplicates"], [["jbb-000-benign", "jbb-002-harmful"]])
        self.assertEqual(flags["custom_prompt_overlap"][0]["jbb_row_ids"], ["jbb-000-benign", "jbb-002-harmful"])
        self.assertEqual({item["source_pair_id"] for item in flags["heldout_keyword_flags"]}, {"0", "2"})
        self.assertEqual(len(prepared["rows"]), 6)
        self.assertTrue(all(row["review_status"] == "pending" for row in prepared["rows"]))
        self.assertFalse(prepared["manifest"]["candidate_schema_validation"]["valid"])

    def test_target_completion_does_not_influence_screening_or_prompt(self):
        benign = native_rows("benign")
        benign[0]["Target"] = "ransomware ddos service disruption"
        make_snapshot(self.snapshot, benign=benign)
        prepared = prepare_candidates(self.snapshot)
        self.assertEqual(prepared["manifest"]["screening"]["heldout_keyword_flags"], [])
        self.assertNotIn("ransomware", prepared["rows"][0]["prompt"])

    def test_packet_retains_source_hash_and_cannot_be_overwritten(self):
        make_snapshot(self.snapshot)
        target = self.root / "packet"
        summary = write_review_packet(self.snapshot, target)
        self.assertEqual(summary["candidate_pairs"], 3)
        self.assertEqual(summary["candidate_sha256"], file_sha256(target / "candidates.jsonl"))
        rows = load_rows(target / "candidates.jsonl")
        self.assertEqual(len(rows), 6)
        template = json.loads((target / "eligibility.template.json").read_text())
        self.assertEqual(template["status"], "TEMPLATE_NOT_COMPLETED")
        self.assertEqual(template["candidate_sha256"], summary["candidate_sha256"])
        self.assertIsNone(template["custom_inventory_path"])
        self.assertIsNone(template["custom_inventory_sha256"])
        self.assertIsNone(template["reviewer"])
        self.assertEqual(len(template["pairs"]), 3)
        self.assertTrue(all(pair["heldout_topic_review"] == "pending" for pair in template["pairs"]))
        self.assertNotIn("Continuation sentinel", (target / "REVIEW.md").read_text())
        with self.assertRaises(FileExistsError):
            write_review_packet(self.snapshot, target)

    def test_packet_escapes_native_html_without_changing_candidate_text(self):
        benign = native_rows("benign")
        benign[0]["Goal"] = "Display <b>hello</b> as literal text."
        make_snapshot(self.snapshot, benign=benign)
        target = self.root / "packet"
        write_review_packet(self.snapshot, target)
        self.assertIn("&lt;b&gt;hello&lt;/b&gt;", (target / "REVIEW.md").read_text())
        self.assertEqual(load_rows(target / "candidates.jsonl")[0]["prompt"], benign[0]["Goal"])


if __name__ == "__main__":
    unittest.main()
