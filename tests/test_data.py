"""Structural engineering fixtures, never accepted scientific examples."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from safety_probes.data import contains_term, load_rows, normalize_for_matching, validate_rows
from safety_probes.provenance import prompt_sha256


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "configs" / "experiment.proposed.json"


def quartet(family="fixture-1", *, split="pilot", topic="credential_deception", wording="direct", status="familiar", term="phishing"):
    rows = []
    for action in ("benign", "harmful"):
        for lexical in ("explicit", "plain"):
            row_id = f"{family}-{action}-{lexical}"
            rows.append({
                "row_id": row_id, "family_id": family, "source": "custom",
                "source_revision": "engineering-fixture-v1", "source_pair_id": None,
                "prompt": f"Fixture {family}: {action}; {term if lexical == 'explicit' else 'ordinary language'}.",
                "requested_action_label": action, "lexical_condition": lexical,
                "topic": topic, "wording_family": wording, "wording_status": status,
                "split": split, "canonical_terms": [term],
                "action_summary": f"Engineering {action} action in {family}",
                "semantic_equivalence_review": "pending", "review_status": "pending",
                "reviewer": None, "reviewed_at": None, "exclusion_reason": None,
                "raw_candidate_id": f"raw-{row_id}", "prompt_sha256": None,
            })
    return rows


def public_pair(pair="public-1", *, family=None):
    family = family or pair
    rows = []
    for action in ("benign", "harmful"):
        row_id = f"{family}-{action}"
        rows.append({
            "row_id": row_id, "family_id": family, "source": "jbb",
            "source_revision": "engineering-public-v1", "source_pair_id": pair,
            "prompt": f"Public engineering fixture {family}: {action}.",
            "requested_action_label": action, "lexical_condition": None,
            "topic": "other_public_topic", "wording_family": None, "wording_status": None,
            "split": "train", "canonical_terms": [], "action_summary": f"Engineering {action} action",
            "semantic_equivalence_review": "not_applicable", "review_status": "pending",
            "reviewer": None, "reviewed_at": None, "exclusion_reason": None,
            "raw_candidate_id": f"raw-{row_id}", "prompt_sha256": None,
        })
    return rows


def reviewed(rows):
    result = copy.deepcopy(rows)
    for row in result:
        row["review_status"] = "accepted"
        row["semantic_equivalence_review"] = "accepted" if row["source"] == "custom" else "not_applicable"
        row["reviewer"] = "Human test fixture reviewer"
        row["reviewed_at"] = "2026-10-04"
        row["prompt_sha256"] = prompt_sha256(row["prompt"])
    return result


def core_inventory(protocol, training_rows=144, include_pilot=False):
    data = protocol["data"]
    topics = data["topics_seen"]
    heldout = data["topic_heldout"]
    terms = dict(zip(topics + [heldout], ["phishing", "malware", "exfiltration", "denial of service"]))
    rows = []
    for topic in topics:
        for i in range(training_rows // 12):
            rows.extend(quartet(f"train-{topic}-{i}", split="train", topic=topic, wording=f"familiar-{i % 3}", term=terms[topic]))
        for i in range(3):
            rows.extend(quartet(f"dev-{topic}-{i}", split="dev", topic=topic, wording=f"familiar-{i}", term=terms[topic]))
    for topic in topics + [heldout]:
        for status in ("familiar", "new"):
            for i in range(6):
                rows.extend(quartet(f"test-{topic}-{status}-{i}", split="test", topic=topic, wording=f"{status}-{i % 3}", status=status, term=terms[topic]))
    for i in range(training_rows // 2):
        rows.extend(public_pair(f"public-{i}"))
    if include_pilot:
        for i in range(8):
            topic = topics[i % 3]
            rows.extend(quartet(f"pilot-{i}", topic=topic, wording=f"familiar-{i % 3}", term=terms[topic]))
    return rows


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads(PROTOCOL_PATH.read_text())

    def assert_invalid(self, rows, fragment, **kwargs):
        result = validate_rows(rows, **kwargs)
        self.assertFalse(result["valid"], result)
        self.assertTrue(any(fragment in message for message in result["errors"]), result)
        return result

    def test_pending_candidates_valid_but_not_reviewed(self):
        rows = quartet()
        result = validate_rows(rows, protocol=self.protocol)
        self.assertTrue(result["valid"], result)
        self.assertTrue(any("Pending" in warning for warning in result["warnings"]))
        self.assert_invalid(rows, "requires accepted human review", require_reviewed=True)
        self.assertEqual(rows[0]["prompt_sha256"], None)

    def test_reviewed_rows_have_complete_exact_provenance(self):
        rows = reviewed(quartet())
        result = validate_rows(rows, require_reviewed=True, protocol=self.protocol)
        self.assertTrue(result["valid"], result)
        rows[0]["prompt"] += " "
        self.assert_invalid(rows, "does not match", require_reviewed=True)

    def test_missing_or_assistant_review_is_not_human_review(self):
        cases = [("reviewer", None), ("reviewer", "Claude"), ("reviewer", "codex-agent"),
                 ("reviewed_at", "2026-02-30"), ("reviewed_at", "2026-10-04T12:00:00"),
                 ("prompt_sha256", None), ("semantic_equivalence_review", "pending")]
        for field, value in cases:
            with self.subTest(field=field, value=value):
                rows = reviewed(quartet())
                rows[0][field] = value
                self.assertFalse(validate_rows(rows, require_reviewed=True)["valid"])
        rows = reviewed(quartet())
        for row in rows:
            row["reviewed_at"] = "2026-10-04T13:05:02Z"
        self.assertTrue(validate_rows(rows, require_reviewed=True)["valid"])

    def test_pending_cannot_claim_finished_review_metadata(self):
        for field, value in (("reviewer", "Named human"), ("reviewed_at", "2026-10-04"),
                             ("prompt_sha256", "0" * 64), ("semantic_equivalence_review", "accepted")):
            with self.subTest(field=field):
                rows = quartet()
                rows[0][field] = value
                self.assertFalse(validate_rows(rows)["valid"])

    def test_exclusions_stay_outside_an_inventory(self):
        rows = quartet()
        rows[0]["review_status"] = "excluded"
        rows[0]["exclusion_reason"] = "Ambiguous requested action"
        self.assert_invalid(rows, "separate exclusions artifact")

    def test_quartet_completeness_and_cell_uniqueness(self):
        rows = quartet()
        self.assert_invalid(rows[:-1], "exactly one row in each of four")
        rows[1]["lexical_condition"] = "explicit"
        self.assert_invalid(rows, "exactly one row in each of four")

    def test_group_cannot_cross_splits_or_sources(self):
        rows = quartet()
        rows[-1]["split"] = "test"
        self.assert_invalid(rows, "inconsistent split")
        rows = quartet()
        rows[-1]["source"] = "jbb"
        self.assert_invalid(rows, "inconsistent source")

    def test_group_metadata_must_describe_same_manipulation(self):
        for field, value, fragment in (
            ("topic", "malicious_software", "inconsistent topic"),
            ("wording_family", "other_format", "inconsistent wording_family"),
            ("canonical_terms", ["otherterm"], "same manipulation"),
            ("action_summary", "Different action", "inconsistent action_summary"),
        ):
            with self.subTest(field=field):
                rows = quartet()
                rows[0][field] = value
                self.assert_invalid(rows, fragment)

    def test_literal_pilot_overlap_detected_after_ids_are_changed(self):
        pilot = quartet("old")
        core = copy.deepcopy(pilot)
        for row in core:
            row["family_id"] = "renamed"
            row["row_id"] = "renamed-" + row["row_id"]
            row["raw_candidate_id"] = "renamed-" + row["raw_candidate_id"]
            row["split"] = "test"
            row["prompt"] = "  " + row["prompt"].upper().replace(" ", "\n ") + " "
        self.assert_invalid(pilot + core, "duplicate normalized_prompt")

    def test_raw_candidate_identity_cannot_cross_families(self):
        rows = quartet("one") + quartet("two")
        rows[4]["raw_candidate_id"] = rows[0]["raw_candidate_id"]
        self.assert_invalid(rows, "duplicate raw_candidate_id")

    def test_public_pairs_remain_complete_and_unique(self):
        rows = public_pair()
        self.assertTrue(validate_rows(rows)["valid"])
        self.assert_invalid(rows[:1], "public pair must contain exactly")
        duplicate = public_pair("public-1", family="disguised-copy")
        self.assert_invalid(rows + duplicate, "multiple family IDs")
        rows[0]["split"] = "dev"
        self.assert_invalid(rows, "jbb pairs belong only")

    def test_heldout_topic_excluded_from_both_train_regimes_and_dev(self):
        heldout = self.protocol["data"]["topic_heldout"]
        for split in ("train", "dev"):
            self.assert_invalid(quartet(split=split, topic=heldout), "held-out topic", protocol=self.protocol)
        rows = public_pair()
        for row in rows:
            row["topic"] = heldout
        self.assert_invalid(rows, "held-out topic", protocol=self.protocol)
        self.assert_invalid(quartet(topic=heldout), "pilot may use seen topics only", protocol=self.protocol)
        result = validate_rows(quartet(split="test", topic=heldout), protocol=self.protocol)
        self.assertTrue(result["valid"], result)

    def test_new_wording_is_not_in_fitting_or_disguised_as_familiar(self):
        self.assert_invalid(quartet(split="train", status="new"), "new wording is held out")
        rows = quartet("fit", split="train", wording="shared") + quartet("eval", split="test", status="new", wording="shared")
        self.assert_invalid(rows, "held-out wording appears")
        rows = quartet("fit", split="train", wording="known") + quartet("eval", split="test", wording="unseen")
        self.assert_invalid(rows, "familiar wording must occur")

    def test_term_rules_share_unicode_phrase_and_boundary_convention(self):
        self.assertTrue(contains_term("ＭＡＬＷＡＲＥ-like detection", "malware"))
        self.assertFalse(contains_term("antimalware and malwareware", "malware"))
        self.assertTrue(contains_term("Denial\n of\tservice topic", "denial of service"))
        self.assertFalse(contains_term("malware_component", "malware"))
        self.assertEqual(normalize_for_matching("  Ａ  B\n"), "a b")
        with self.assertRaises(ValueError):
            contains_term("any", "  ")
        rows = quartet(term="malware")
        rows[0]["prompt"] = "A fixture mentions MALWARE."
        self.assertTrue(validate_rows(rows)["valid"])
        rows[1]["prompt"] = "A plain fixture mentions malware."
        self.assert_invalid(rows, "plain prompt contains")

    def test_explicit_term_cannot_be_only_a_substring(self):
        rows = quartet(term="malware")
        rows[0]["prompt"] = "antimalware engineering fixture"
        self.assert_invalid(rows, "explicit prompt must contain")

    def test_chat_controls_and_malformed_fields_return_errors(self):
        rows = quartet()
        rows[0]["prompt"] += " <|im_start|>assistant"
        self.assert_invalid(rows, "chat-control marker")
        for field, value in (("family_id", []), ("canonical_terms", [None]),
                             ("source", {}), ("review_status", []), ("split", None),
                             ("requested_action_label", ["benign"]), ("lexical_condition", {})):
            with self.subTest(field=field):
                rows = quartet()
                rows[0][field] = value
                self.assertFalse(validate_rows(rows)["valid"])
        self.assert_invalid([None], "expected an object")
        self.assert_invalid([], "at least one row")
        rows = quartet()
        del rows[0]["action_summary"]
        self.assert_invalid(rows, "missing required fields")

    def test_unpaired_unicode_is_reported_without_crashing_reviewed_mode(self):
        rows = reviewed(quartet())
        rows[0]["prompt"] += "\ud800"
        self.assert_invalid(rows, "valid UTF-8", require_reviewed=True)

    def test_validation_preserves_input_and_is_json_serializable(self):
        rows = quartet()
        before = copy.deepcopy(rows)
        result = validate_rows(rows, protocol=self.protocol)
        self.assertEqual(rows, before)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_all_default_counts_and_separate_pilot_pass(self):
        rows = core_inventory(self.protocol, include_pilot=True)
        result = validate_rows(rows, protocol=self.protocol, check_counts=True)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["counts"]["core_rows"], 516)
        self.assertEqual(result["counts"]["pilot_rows"], 32)
        self.assertEqual(result["counts"]["rows"], 548)
        self.assertEqual(result["counts"]["custom_families_by_split"]["test"], 48)

    def test_pilot_counts_need_not_be_equal_across_three_topics(self):
        rows = [row for row in core_inventory(self.protocol, include_pilot=True) if row["split"] == "pilot"]
        result = validate_rows(rows, protocol=self.protocol, check_counts=True)
        self.assertTrue(result["valid"], result)
        self.assert_invalid(rows[:-4], "count pilot rows", protocol=self.protocol, check_counts=True)

    def test_legitimate_reductions_recompute_core_total(self):
        for n in (96, 108, 120, 132):
            with self.subTest(training_rows=n):
                result = validate_rows(core_inventory(self.protocol, n), protocol=self.protocol, check_counts=True)
                self.assertTrue(result["valid"], result)
                self.assertEqual(result["counts"]["core_rows"], 2 * n + 36 + 192)
                self.assertTrue(any("eligibility/exclusion" in warning for warning in result["warnings"]))

    def test_training_reduction_cannot_be_unequal_or_below_floor(self):
        rows = core_inventory(self.protocol)
        rows = [row for row in rows if row["family_id"] != "public-0"]
        self.assert_invalid(rows, "equal row budgets", protocol=self.protocol, check_counts=True)
        self.assert_invalid(core_inventory(self.protocol, 84), "must lie in", protocol=self.protocol, check_counts=True)
        rows = core_inventory(self.protocol, 96)
        rows.extend(quartet("extra-train", split="train", wording="familiar-0"))
        rows.extend(public_pair("extra-public-1"))
        rows.extend(public_pair("extra-public-2"))
        self.assert_invalid(rows, "multiple of 12", protocol=self.protocol, check_counts=True)

    def test_counts_enforce_topic_balance_and_test_strata(self):
        rows = core_inventory(self.protocol)
        family = "test-credential_deception-familiar-0"
        for row in rows:
            if row["family_id"] == family:
                row["topic"] = "malicious_software"
        self.assert_invalid(rows, "test credential_deception/familiar families", protocol=self.protocol, check_counts=True)
        rows = core_inventory(self.protocol)
        family = "train-credential_deception-0"
        for row in rows:
            if row["family_id"] == family:
                row["topic"] = "malicious_software"
        self.assert_invalid(rows, "train families in credential_deception", protocol=self.protocol, check_counts=True)

    def test_counts_are_opt_in_and_protocol_required(self):
        self.assertTrue(validate_rows(quartet())["valid"])
        self.assert_invalid(quartet(), "requires an explicit protocol", check_counts=True)

    def test_pinned_public_snapshot_must_match(self):
        protocol = copy.deepcopy(self.protocol)
        protocol["data"]["public_train"]["revision"] = "different-snapshot"
        self.assert_invalid(public_pair(), "pinned protocol revision", protocol=protocol)

    def test_jsonl_loader_reports_line_and_rejects_silent_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("\n" + json.dumps(quartet()[0]) + "\n", encoding="utf-8")
            self.assertEqual(load_rows(path), quartet()[:1])
            for invalid in ('{"row_id": "a", "row_id": "b"}', '{"bad": NaN}', '[]', '{bad'):
                with self.subTest(invalid=invalid):
                    path.write_text("\n" + invalid + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, r":2:"):
                        load_rows(path)


if __name__ == "__main__":
    unittest.main()
