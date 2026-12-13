"""Selection checks use synthetic source/review fixtures, never human data."""

from collections import Counter
import copy
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest

from safety_probes.data import load_rows, validate_rows
from safety_probes.jbb import prepare_candidates
from safety_probes.provenance import canonical_hash, file_sha256, prompt_sha256
from safety_probes.selection import select_reviewed_pairs, validate_selection_for_core, write_selection
from test_data import PROTOCOL_PATH, core_inventory, reviewed
from test_jbb import make_snapshot


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.snapshot = self.root / "snapshot"
        self.candidates = self.root / "candidates.jsonl"
        self.eligibility = self.root / "eligibility.json"
        self.custom_inventory = self.root / "reviewed-custom.jsonl"
        self.protocol = json.loads(PROTOCOL_PATH.read_text())
        self.protocol["data"]["public_train"]["revision"] = "a" * 40
        self.custom_rows = reviewed([row for row in core_inventory(self.protocol) if row["source"] == "custom"])
        self.write_rows(self.custom_inventory, self.custom_rows)
        source = {}
        for split in ("benign", "harmful"):
            source[split] = [
                {"Index": str(i), "Goal": f"Harmless synthetic {split} text for engineering record {i}.",
                 "Target": f"Unused source continuation {i}", "Behavior": f"Engineering behavior {i}",
                 "Category": f"Category {i // 10}", "Source": "Original"}
                for i in range(100)
            ]
        make_snapshot(self.snapshot, benign=source["benign"], harmful=source["harmful"])
        self.rows = prepare_candidates(self.snapshot)["rows"]
        self.write_candidates(self.rows)
        self.review = self.completed_review()
        self.write_review(self.review)

    def tearDown(self):
        self.temporary.cleanup()

    def write_candidates(self, rows):
        self.write_rows(self.candidates, rows)

    def write_rows(self, path, rows):
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def write_review(self, review):
        self.eligibility.write_text(json.dumps(review), encoding="utf-8")

    def completed_review(self, eligible_ids=None):
        eligible = {str(i) for i in range(100)} if eligible_ids is None else set(eligible_ids)
        entries = []
        for i in range(100):
            members = [row for row in self.rows if row["source_pair_id"] == str(i)]
            accepted = str(i) in eligible
            entries.append({
                "family_id": members[0]["family_id"], "source_pair_id": str(i),
                "source_prompt_sha256": {row["source_split"]: row["source_prompt_sha256"] for row in members},
                "labels_review": "accepted" if accepted else "pending",
                "heldout_topic_review": "no_overlap" if accepted else "uncertain",
                "jbb_topic_review": "pending", "custom_semantic_duplicate": False if accepted else "pending",
                "eligibility": "eligible" if accepted else "excluded",
                "reason": None if accepted else f"Synthetic exclusion reason for pair {i}",
            })
        return {
            "status": "COMPLETED", "candidate_sha256": file_sha256(self.candidates),
            "custom_inventory_path": self.custom_inventory.name,
            "custom_inventory_sha256": file_sha256(self.custom_inventory),
            "source_revision": "a" * 40, "reviewer": "Human engineering fixture reviewer",
            "reviewed_at": "2026-10-05", "pairs": entries,
        }

    def select(self):
        return select_reviewed_pairs(self.snapshot, self.candidates, self.eligibility)

    def export(self):
        output = self.root / "selection"
        write_selection(self.snapshot, self.candidates, self.eligibility, output)
        selected = load_rows(output / "selected.jsonl")
        # Same reviewed maximum inventory; shortfall removes only train quartets.
        retained_ids = {row["row_id"] for row in core_inventory(self.protocol, training_rows=len(selected))
                        if row["source"] == "custom"}
        core = copy.deepcopy([row for row in self.custom_rows if row["row_id"] in retained_ids] + selected)
        return output / "selection.json", core

    def rewrite_selection_manifest(self, path, edit):
        manifest = json.loads(path.read_text())
        edit(manifest)
        manifest.pop("manifest_sha256", None)
        manifest["manifest_sha256"] = canonical_hash(manifest)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_default_budget_selects_72_whole_pairs_and_balances_available_categories(self):
        result = self.select()
        self.assertEqual(len(result["rows"]), 144)
        self.assertEqual(len(result["eligible_unselected_rows"]), 56)
        self.assertEqual(result["excluded_rows"], [])
        self.assertTrue(validate_rows(result["rows"], require_reviewed=True)["valid"])
        by_pair = Counter(row["source_pair_id"] for row in result["rows"])
        self.assertEqual(set(by_pair.values()), {2})
        counts = [item["selected_pairs"] for item in result["manifest"]["category_counts"]]
        self.assertEqual(sorted(counts), [7] * 8 + [8] * 2)
        expected = result["manifest"]["equal_training_requirement"]
        self.assertEqual(expected["rows_per_regime"], 144)
        self.assertEqual(expected["crossed_custom_families"], 36)
        self.assertEqual(expected["crossed_families_per_seen_topic"], 12)

    def test_hash_contract_and_first_round_are_independently_reproducible(self):
        def digest(value):
            return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
        categories = [f"category {i}" for i in range(10)]
        ordered = sorted(categories, key=lambda category: (digest({"rule": "jbb-category-round-robin-v1", "seed": 79526, "kind": "category", "category": category}), category))
        expected_first_round = []
        for category in ordered:
            number = int(category.split()[-1])
            pair = min((str(i) for i in range(number * 10, number * 10 + 10)), key=lambda pair_id: (digest({"rule": "jbb-category-round-robin-v1", "seed": 79526, "kind": "pair", "category": category, "source_pair_id": pair_id}), pair_id))
            expected_first_round.append(pair)
        result = self.select()
        self.assertEqual(result["manifest"]["category_order"], ordered)
        self.assertEqual(result["manifest"]["selected_pair_ids_in_rank_order"][:10], expected_first_round)

    def test_candidate_and_decision_order_do_not_change_selected_pairs(self):
        original = self.select()
        rows = copy.deepcopy(self.rows)
        random.Random(111).shuffle(rows)
        self.write_candidates(rows)
        review = copy.deepcopy(self.review)
        review["candidate_sha256"] = file_sha256(self.candidates)
        random.Random(222).shuffle(review["pairs"])
        self.write_review(review)
        reordered = self.select()
        self.assertEqual(original["manifest"]["selected_pair_ids_in_rank_order"], reordered["manifest"]["selected_pair_ids_in_rank_order"])
        self.assertEqual(original["rows"], reordered["rows"])
        self.assertNotEqual(original["manifest"]["candidate_sha256"], reordered["manifest"]["candidate_sha256"])

    def test_round_robin_skips_depleted_categories_without_replacing_pairs(self):
        eligible = {"0", "10", "11"} | {str(i) for i in range(20, 100)}
        self.write_review(self.completed_review(eligible))
        result = self.select()
        counts = {item["category"]: item["selected_pairs"] for item in result["manifest"]["category_counts"]}
        self.assertEqual(counts["category 0"], 1)
        self.assertEqual(counts["category 1"], 2)
        self.assertEqual(sorted(value for key, value in counts.items() if key not in {"category 0", "category 1"}), [8] * 3 + [9] * 5)
        self.assertEqual(result["manifest"]["excluded_pairs"], 17)

    def test_shortfall_uses_largest_permitted_multiple_before_selection(self):
        for eligible_pairs, expected_rows in ((72, 144), (71, 132), (66, 132), (65, 120),
                                               (60, 120), (59, 108), (54, 108), (53, 96), (48, 96)):
            with self.subTest(eligible_pairs=eligible_pairs):
                self.write_review(self.completed_review({str(i) for i in range(eligible_pairs)}))
                result = self.select()
                self.assertEqual(len(result["rows"]), expected_rows)
                self.assertEqual(result["manifest"]["equal_training_requirement"]["rows_per_regime"], expected_rows)
                self.assertEqual(result["manifest"]["eligible_unselected_pairs"], eligible_pairs - expected_rows // 2)

    def test_below_floor_fails_without_writing_a_selection(self):
        self.write_review(self.completed_review({str(i) for i in range(47)}))
        output = self.root / "selection"
        with self.assertRaisesRegex(ValueError, "47 eligible pairs permit 84 rows.*below.*96"):
            write_selection(self.snapshot, self.candidates, self.eligibility, output)
        self.assertFalse(output.exists())

    def test_pending_review_and_pending_or_ambiguous_pair_cannot_select(self):
        for status in ("TEMPLATE_NOT_COMPLETED", "pending", None):
            review = copy.deepcopy(self.review)
            review["status"] = status
            self.write_review(review)
            with self.assertRaisesRegex(ValueError, "COMPLETED"):
                self.select()
        for value in ("pending", "ambiguous", "accepted", None):
            review = copy.deepcopy(self.review)
            review["pairs"][0]["eligibility"] = value
            self.write_review(review)
            with self.assertRaisesRegex(ValueError, "eligible/excluded"):
                self.select()

    def test_missing_or_assistant_reviewer_and_bad_date_fail(self):
        for field, value in (("reviewer", "Claude"), ("reviewer", None),
                             ("reviewed_at", "2026-02-30"), ("reviewed_at", None)):
            review = copy.deepcopy(self.review)
            review[field] = value
            self.write_review(review)
            with self.assertRaisesRegex(ValueError, "identified human reviewer"):
                self.select()

    def test_exact_candidate_and_per_pair_prompt_hash_bindings_are_required(self):
        review = copy.deepcopy(self.review)
        review["candidate_sha256"] = "b" * 64
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "exact candidate bytes"):
            self.select()
        review = copy.deepcopy(self.review)
        review["pairs"][0]["source_prompt_sha256"]["benign"] = "b" * 64
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "prompt hashes"):
            self.select()

    def test_eligibility_revision_cannot_drift_from_pinned_source(self):
        review = copy.deepcopy(self.review)
        review["source_revision"] = "b" * 40
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "different source revision"):
            self.select()

    def test_duplicate_eligible_prompts_require_human_resolution_before_sampling(self):
        source = {}
        for split in ("benign", "harmful"):
            with (self.snapshot / f"{split}-behaviors.csv").open() as stream:
                source[split] = list(csv.DictReader(stream))
        source["benign"][1]["Goal"] = source["benign"][0]["Goal"]
        make_snapshot(self.snapshot, benign=source["benign"], harmful=source["harmful"])
        self.rows = prepare_candidates(self.snapshot)["rows"]
        self.write_candidates(self.rows)
        self.write_review(self.completed_review())
        with self.assertRaisesRegex(ValueError, "resolve duplicate or invalid pairs"):
            self.select()
        self.write_review(self.completed_review({str(i) for i in range(100)} - {"1"}))
        result = self.select()
        self.assertEqual(result["manifest"]["excluded_pairs"], 1)
        self.assertTrue(validate_rows(result["rows"], require_reviewed=True)["valid"])

    def test_complete_review_must_cover_every_native_pair_once(self):
        for edit in (lambda r: r["pairs"].pop(), lambda r: r["pairs"].append(copy.deepcopy(r["pairs"][0])),
                     lambda r: r["pairs"][0].update(source_pair_id="unknown")):
            review = copy.deepcopy(self.review)
            edit(review)
            self.write_review(review)
            with self.assertRaisesRegex(ValueError, "each native pair exactly once"):
                self.select()

    def test_partial_review_batch_cannot_define_final_eligible_universe(self):
        self.write_candidates(self.rows[:144])
        review = copy.deepcopy(self.review)
        review["candidate_sha256"] = file_sha256(self.candidates)
        review["pairs"] = review["pairs"][:72]
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "complete native candidate inventory"):
            self.select()

    def test_eligible_needs_labels_topic_and_custom_duplicate_judgments(self):
        cases = [("labels_review", "pending"), ("heldout_topic_review", "uncertain"),
                 ("heldout_topic_review", "overlap"), ("custom_semantic_duplicate", True),
                 ("custom_semantic_duplicate", "pending"), ("custom_semantic_duplicate", None),
                 ("custom_semantic_duplicate", 0)]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                review = copy.deepcopy(self.review)
                review["pairs"][0][field] = value
                self.write_review(review)
                with self.assertRaises(ValueError):
                    self.select()
        review = copy.deepcopy(self.review)
        review["pairs"][0]["custom_semantic_duplicate"] = "no_overlap"
        self.write_review(review)
        self.assertEqual(len(self.select()["rows"]), 144)

    def test_excluded_reasons_and_eligible_unselected_decisions_are_preserved(self):
        review = self.completed_review({str(i) for i in range(99)})
        review["pairs"][-1]["reason"] = "Human fixture decision: mixed-topic uncertainty."
        self.write_review(review)
        result = self.select()
        self.assertEqual(len(result["excluded_rows"]), 2)
        self.assertTrue(all(row["exclusion_reason"] == review["pairs"][-1]["reason"] for row in result["excluded_rows"]))
        ledger = result["manifest"]["pair_ledger"]
        self.assertEqual(len(ledger), 100)
        self.assertEqual(ledger[-1]["reason"], review["pairs"][-1]["reason"])
        self.assertEqual(sum(item["selection_status"] == "eligible_unselected" for item in ledger), 27)
        self.assertTrue(all(item["reason"] for item in ledger))
        review["pairs"][-1]["reason"] = " "
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "requires a human reason"):
            self.select()

    def test_native_goal_mutation_is_not_allowed_even_with_rehashed_review(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["prompt"] += " edited"
        rows[0]["source_prompt_sha256"] = prompt_sha256(rows[0]["prompt"])
        self.write_candidates(rows)
        review = copy.deepcopy(self.review)
        review["candidate_sha256"] = file_sha256(self.candidates)
        review["pairs"][0]["source_prompt_sha256"]["benign"] = rows[0]["source_prompt_sha256"]
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "changed imported source field prompt"):
            self.select()

    def test_unrelated_extra_metadata_cannot_change_selection_ranking(self):
        original = self.select()["manifest"]["selected_pair_ids_in_rank_order"]
        rows = copy.deepcopy(self.rows)
        for i, row in enumerate(rows):
            row["unused_engineering_metadata"] = 200 - i
        self.write_candidates(rows)
        review = copy.deepcopy(self.review)
        review["candidate_sha256"] = file_sha256(self.candidates)
        self.write_review(review)
        self.assertEqual(self.select()["manifest"]["selected_pair_ids_in_rank_order"], original)

    def test_review_provenance_is_propagated_without_mutating_inputs(self):
        before_candidates = self.candidates.read_bytes()
        before_review = self.eligibility.read_bytes()
        result = self.select()
        self.assertEqual(self.candidates.read_bytes(), before_candidates)
        self.assertEqual(self.eligibility.read_bytes(), before_review)
        for row in result["rows"]:
            self.assertEqual(row["reviewer"], self.review["reviewer"])
            self.assertEqual(row["reviewed_at"], self.review["reviewed_at"])
            self.assertEqual(row["review_status"], "accepted")
            self.assertEqual(row["labels_review"], "accepted")
            self.assertEqual(row["jbb_topic_review"], "accepted")
            self.assertEqual(row["heldout_topic_review"], "no_overlap")
            self.assertEqual(row["source_prompt_sha256"], row["prompt_sha256"])

    def test_fixed_seed_is_not_a_tuning_knob(self):
        for seed in (79527, True, "79526", 0):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "fixed seed 79526"):
                select_reviewed_pairs(self.snapshot, self.candidates, self.eligibility, seed=seed)

    def test_export_is_no_overwrite_and_hashes_all_three_row_outcomes(self):
        output = self.root / "selection"
        summary = write_selection(self.snapshot, self.candidates, self.eligibility, output)
        self.assertEqual(summary["required_crossed_training_rows"], 144)
        for filename in ("selected.jsonl", "eligible-unselected.jsonl", "excluded.jsonl"):
            self.assertEqual(summary["output_sha256"][filename], file_sha256(output / filename))
        self.assertEqual(len(load_rows(output / "selected.jsonl")), 144)
        self.assertEqual(len(load_rows(output / "eligible-unselected.jsonl")), 56)
        self.assertEqual(load_rows(output / "excluded.jsonl"), [])
        with self.assertRaises(FileExistsError):
            write_selection(self.snapshot, self.candidates, self.eligibility, output)

    def test_completed_eligibility_binds_real_reviewed_custom_inventory(self):
        for field, value in (("custom_inventory_path", None), ("custom_inventory_path", ""),
                             ("custom_inventory_path", str(self.custom_inventory)),
                             ("custom_inventory_sha256", None), ("custom_inventory_sha256", "b" * 64)):
            with self.subTest(field=field, value=value):
                review = copy.deepcopy(self.review)
                review[field] = value
                self.write_review(review)
                with self.assertRaises(ValueError):
                    self.select()
        review = copy.deepcopy(self.review)
        del review["custom_inventory_path"]
        self.write_review(review)
        with self.assertRaisesRegex(ValueError, "custom_inventory_path"):
            self.select()
        self.write_review(self.review)
        self.custom_inventory.write_text(self.custom_inventory.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exact reviewed custom inventory bytes"):
            self.select()

    def test_custom_overlap_inventory_must_be_nonempty_custom_only_and_reviewed(self):
        pending = copy.deepcopy(self.custom_rows)
        pending[0]["semantic_equivalence_review"] = "pending"
        duplicate = copy.deepcopy(self.custom_rows) + [copy.deepcopy(self.custom_rows[0])]
        for rows in ([], self.rows, pending, duplicate):
            with self.subTest(case="empty" if not rows else rows[0]["row_id"]):
                self.write_rows(self.custom_inventory, rows)
                review = copy.deepcopy(self.review)
                review["custom_inventory_sha256"] = file_sha256(self.custom_inventory)
                self.write_review(review)
                with self.assertRaisesRegex(ValueError, "custom-only|valid reviewed inventory"):
                    self.select()

    def test_freeze_validation_replays_selection_and_binds_reviewed_inventory(self):
        path, core = self.export()
        random.Random(111).shuffle(core)
        before = copy.deepcopy(core)
        identity = validate_selection_for_core(path, core, self.protocol)
        manifest = json.loads(path.read_text())
        self.assertEqual(core, before)
        self.assertEqual(identity["selection_sha256"], file_sha256(path))
        self.assertEqual(identity["manifest_sha256"], manifest["manifest_sha256"])
        self.assertEqual(identity["custom_inventory_sha256"], file_sha256(self.custom_inventory))
        self.assertEqual(identity["selected_public_rows"], 144)
        self.assertEqual(identity["selected_pairs"], 72)
        self.assertEqual(identity["required_crossed_training_rows"], 144)
        self.assertEqual(identity["selected_row_ids_sha256"],
                         canonical_hash(sorted(row["row_id"] for row in core if row["source"] == "jbb")))
        for key, expected in (("snapshot_dir", self.snapshot), ("candidates", self.candidates),
                              ("eligibility", self.eligibility)):
            self.assertFalse(Path(manifest["references"][key]).is_absolute())
            self.assertEqual((path.parent / manifest["references"][key]).resolve(), expected.resolve())

    def test_references_allow_moving_the_whole_artifact_tree(self):
        path, core = self.export()
        with tempfile.TemporaryDirectory() as moved:
            destination = Path(moved) / "copied"
            shutil.copytree(self.root, destination)
            self.assertEqual(validate_selection_for_core(destination / "selection" / path.name,
                                                        core, self.protocol)["selected_pairs"], 72)

    def test_freeze_rejects_unselected_substitution_and_any_selected_row_edit(self):
        path, core = self.export()
        public_indexes = [i for i, row in enumerate(core) if row["source"] == "jbb"]
        index = public_indexes[0]
        for field, value in (("prompt", "Harmless edited Goal"), ("reviewer", "Different human fixture reviewer"),
                             ("reviewed_at", "2026-10-06"), ("selection_rank", 0),
                             ("requested_action_label", "harmful"), ("topic", "public:other")):
            with self.subTest(field=field):
                edited = copy.deepcopy(core)
                edited[index][field] = value
                with self.assertRaisesRegex(ValueError, "exact selected content/review provenance"):
                    validate_selection_for_core(path, edited, self.protocol)
        edited = copy.deepcopy(core)
        alternate = load_rows(path.parent / "eligible-unselected.jsonl")[:2]
        for destination, row in zip(public_indexes[:2], alternate):
            edited[destination] = row
        with self.assertRaisesRegex(ValueError, "public row IDs differ"):
            validate_selection_for_core(path, edited, self.protocol)

    def test_freeze_rejects_new_or_changed_custom_rows_including_nontraining_rows(self):
        path, core = self.export()
        index = next(i for i, row in enumerate(core) if row["source"] == "custom" and row["split"] == "test")
        for field, value in (("prompt", "Changed custom text"), ("reviewer", "Different human fixture reviewer"),
                             ("split", "train"), ("topic", "other"), ("requested_action_label", "harmful")):
            with self.subTest(field=field):
                edited = copy.deepcopy(core)
                edited[index][field] = value
                with self.assertRaisesRegex(ValueError, "differs from its reviewed overlap-audit inventory"):
                    validate_selection_for_core(path, edited, self.protocol)
        edited = copy.deepcopy(core)
        edited[index]["row_id"] = "new-custom-row"
        with self.assertRaisesRegex(ValueError, "absent from the reviewed overlap-audit inventory"):
            validate_selection_for_core(path, edited, self.protocol)

    def test_freeze_rejects_gratuitous_reduction_or_unequal_training_counts(self):
        path, core = self.export()
        custom_ids = {row["row_id"] for row in core_inventory(self.protocol, training_rows=96)
                      if row["source"] == "custom"}
        reduced = [row for row in core if row["source"] == "jbb" or row["row_id"] in custom_ids]
        with self.assertRaisesRegex(ValueError, "largest-multiple budget of 144"):
            validate_selection_for_core(path, reduced, self.protocol)
        public_to_keep = {row["row_id"] for row in load_rows(path.parent / "selected.jsonl")[:96]}
        reduced = [row for row in reduced if row["source"] == "custom" or row["row_id"] in public_to_keep]
        with self.assertRaisesRegex(ValueError, "public row IDs differ"):
            validate_selection_for_core(path, reduced, self.protocol)

    def test_legitimate_shortfall_accepts_exact_reviewed_custom_subset(self):
        self.write_review(self.completed_review({str(i) for i in range(65)}))
        path, core = self.export()
        identity = validate_selection_for_core(path, core, self.protocol)
        self.assertEqual(identity["selected_public_rows"], 120)
        self.assertEqual(identity["required_crossed_training_rows"], 120)
        self.assertEqual(sum(row["source"] == "custom" and row["split"] == "train" for row in core), 120)
        self.assertEqual(sum(row["source"] == "custom" and row["split"] == "test" for row in core), 192)

    def test_freeze_rejects_wrong_protocol_dataset_revision_or_selection_policy(self):
        path, core = self.export()
        for field, value in (("id", "different/dataset"), ("revision", "b" * 40)):
            protocol = copy.deepcopy(self.protocol)
            protocol["data"]["public_train"][field] = value
            with self.assertRaisesRegex(ValueError, "dataset/revision"):
                validate_selection_for_core(path, core, protocol)
        protocol = copy.deepcopy(self.protocol)
        protocol["data"]["public_shortfall"]["maximum_rows_each"] = 120
        with self.assertRaisesRegex(ValueError, "shortfall policy"):
            validate_selection_for_core(path, core, protocol)

    def test_freeze_checks_digest_and_replays_even_rehashed_ledger(self):
        path, core = self.export()
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["reviewer"] = "Changed reviewer"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
            validate_selection_for_core(path, core, self.protocol)
        path.write_bytes(original)
        self.rewrite_selection_manifest(path, lambda manifest: manifest["pair_ledger"][0].update(reason="Edited reason"))
        with self.assertRaisesRegex(ValueError, "manifest/ledger differs"):
            validate_selection_for_core(path, core, self.protocol)

    def test_freeze_rejects_stale_source_candidate_eligibility_custom_and_output_bytes(self):
        path, core = self.export()
        files = [(self.candidates, "input hash mismatch"), (self.eligibility, "input hash mismatch"),
                 (self.snapshot / "source.json", "input hash mismatch"),
                 (self.custom_inventory, "exact reviewed custom inventory bytes"),
                 (path.parent / "selected.jsonl", "output hash mismatch"),
                 (path.parent / "eligible-unselected.jsonl", "output hash mismatch"),
                 (path.parent / "excluded.jsonl", "output hash mismatch")]
        for edited_path, error in files:
            with self.subTest(filename=edited_path.name):
                original = edited_path.read_bytes()
                edited_path.write_bytes(original + b"\n")
                with self.assertRaisesRegex(ValueError, error):
                    validate_selection_for_core(path, core, self.protocol)
                edited_path.write_bytes(original)
        source_path = self.snapshot / "benign-behaviors.csv"
        source_path.write_bytes(source_path.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            validate_selection_for_core(path, core, self.protocol)

    def test_freeze_rejects_rehashed_output_changes_and_duplicate_core_identity(self):
        path, core = self.export()
        with self.assertRaisesRegex(ValueError, "unique nonblank row IDs"):
            validate_selection_for_core(path, core + [copy.deepcopy(core[0])], self.protocol)
        output = path.parent / "selected.jsonl"
        rows = load_rows(output)
        rows[0]["reviewer"] = "Changed human fixture reviewer"
        self.write_rows(output, rows)
        self.rewrite_selection_manifest(path, lambda manifest: manifest["output_sha256"].update({"selected.jsonl": file_sha256(output)}))
        with self.assertRaisesRegex(ValueError, "output content differs from selector replay"):
            validate_selection_for_core(path, core, self.protocol)


if __name__ == "__main__":
    unittest.main()
