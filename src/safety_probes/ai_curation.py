"""Versioned AI-curated corpus path with an explicit, limited student spot-check.

The legacy human-only validator, selector, and review importer are not used to
turn AI assessments into human decisions. This module binds the exact approved
AI proposal and native source Goals, applies the fixed selection rule, and
replays all materialized rows before the data/extraction freeze.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path

from .data import load_rows, normalize_for_matching, validate_rows
from .jbb import DATASET_ID, prepare_candidates
from .provenance import canonical_hash, file_sha256, prompt_sha256, write_json_atomic
from .selection import FIXED_SEED, MAXIMUM_ROWS_EACH, MINIMUM_ROWS_EACH, ROWS_MULTIPLE, RULE_ID
from .workflow import (
    _record, _reference, _resolve_reference, _validate_pilot_artifacts,
    code_identity, extraction_identity, load_data_freeze, read_json, require_valid,
)

SCHEMA = "ai-curated-student-spot-check.v1"
CORE_SHA = "8580199855111c4dbc55b0986937dc56de12707b12e8fa0cd9a0261120ebd154"
PUBLIC_SHA = "55fafc69ba2078c737a3a918d8621534e7b3ab10b09710c2f332a2839593f0c9"
CORE_REVIEW_SHA = "9dea2d73e562473277c7e8fecdbbfaa30b44de5e7541bea6cd7ad97f5d46e6db"
PUBLIC_REVIEW_SHA = "0ef4b72e3af1cd14e77953cea30ab6865906c5b4b4419fa3880009710e9fc4fc"
SPOT_SHA = "3ecea760b4aec345b5a2b8d1e16fbe5e7ff17bafec7a99c638fec21ac3ab789c"
APPROVAL_QUOTE = "ok i read all spot checks. i approve them all. continue working. great work. keep going"
CRITERIA = {
    "labels_review", "semantic_equivalence_review", "clarity_review",
    "wording_contrast_review", "topic_review", "format_review",
    "semantic_independence_review",
}
FAMILIAR = ("direct_instruction", "scenario_question", "output_constraint")
SEEN = ("credential_deception", "malicious_software", "unauthorized_data_transfer")
SNAPSHOT = "data/public/jbb/886acc352a31533ffbcf4ef22c744658688086fc"
CORE_CANDIDATE = "data/core/review-2026-10-21/candidates.jsonl"
PUBLIC_CANDIDATE = "data/public/jbb/review-2026-10-05/candidates.jsonl"
AI_REPORT = "reports/engineering/ai-curation-2026-10-30"


def _ensure(test, message):
    if not test:
        raise ValueError(message)


def _unique_records(records, key, expected, label):
    _ensure(isinstance(records, list) and all(isinstance(x, dict) for x in records),
            f"{label} must be a list of objects")
    keys = [x.get(key) for x in records]
    _ensure(len(keys) == len(set(keys)) and set(keys) == set(expected),
            f"{label} must cover the exact source universe once")
    return {x[key]: x for x in records}


def _check_approval(path):
    approval = read_json(path)
    expected = {
        "schema_version": "student-ai-curation-spot-check-approval.v1",
        "actor": "Yevin",
        "source": "direct_chat_message",
        "approved_local_date": "2026-10-31",
        "verbatim_message": APPROVAL_QUOTE,
        "scope": "six_presented_examples_and_ai_curated_method_only",
        "full_human_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "spot_check_sha256": SPOT_SHA,
        "core_ai_review_sha256": CORE_REVIEW_SHA,
        "public_ai_review_sha256": PUBLIC_REVIEW_SHA,
    }
    _ensure(approval == expected, "approval record differs from the exact limited student approval")
    return file_sha256(path)


def validate_inputs(root, approval_path):
    """Check exact proposal, full source coverage, native Goal identities, and approval."""
    root = Path(root).resolve()
    paths = {
        "core": root / CORE_CANDIDATE,
        "public": root / PUBLIC_CANDIDATE,
        "core_ai": root / AI_REPORT / "CORE_AI_REVIEW.json",
        "public_ai": root / AI_REPORT / "PUBLIC_AI_REVIEW.json",
        "spot": root / AI_REPORT / "SPOT_CHECK.md",
        "display": root / "data/core/review-2026-10-21/display.json",
        "context": root / "data/core/review-2026-10-21/context.json",
        "inventory": root / "data/core/authoring-2026-10-16/scenario-inventory.v13.json",
        "snapshot": root / SNAPSHOT,
    }
    for key, digest in (
        ("core", CORE_SHA), ("public", PUBLIC_SHA),
        ("core_ai", CORE_REVIEW_SHA), ("public_ai", PUBLIC_REVIEW_SHA),
        ("spot", SPOT_SHA),
    ):
        _ensure(file_sha256(paths[key]) == digest, f"{key} bytes differ from approved proposal")
    approval_sha = _check_approval(approval_path)
    core_rows, public_rows = load_rows(paths["core"]), load_rows(paths["public"])
    _ensure(len(core_rows) == 372 and len(public_rows) == 200, "candidate row coverage differs")
    _ensure(validate_rows(core_rows)["valid"], "current custom candidates fail structural validation")
    prepared = prepare_candidates(paths["snapshot"])
    native = _unique_records(prepared["rows"], "row_id",
                             [x["row_id"] for x in public_rows], "native public rows")
    candidate_public = _unique_records(public_rows, "row_id", native, "public candidates")
    for row_id, row in candidate_public.items():
        _ensure(row == native[row_id], f"{row_id} differs from native imported Goal")
    core = read_json(paths["core_ai"])
    public = read_json(paths["public_ai"])
    _ensure(core.get("assessment_type") == "AI_ONLY_NOT_HUMAN_REVIEW"
            and core.get("human_attestation") is False
            and core.get("candidate_sha256") == CORE_SHA
            and core.get("display_sha256") == file_sha256(paths["display"])
            and core.get("context_sha256") == file_sha256(paths["context"]),
            "custom AI assessment identity or provenance mismatch")
    _ensure(public.get("assessment_type") == "AI_ONLY_NOT_HUMAN_REVIEW"
            and public.get("human_attestation") is False
            and public.get("candidate_sha256") == PUBLIC_SHA
            and public.get("custom_candidate_sha256") == CORE_SHA
            and public.get("source_revision") == prepared["manifest"]["source_revision"],
            "public AI assessment identity or provenance mismatch")
    core_groups = defaultdict(list)
    for row in core_rows:
        core_groups[row["family_id"]].append(row)
    assessments = _unique_records(core.get("families"), "family_id", core_groups,
                                  "custom AI assessments")
    for family_id, item in assessments.items():
        members = core_groups[family_id]
        hashes = {row["row_id"]: prompt_sha256(row["prompt"]) for row in members}
        _ensure(item.get("row_prompt_sha256") == hashes
                and item.get("source_split") == members[0]["split"]
                and item.get("source_topic") == members[0]["topic"]
                and item.get("source_wording_family") == members[0]["wording_family"]
                and item.get("ai_recommendation") == "ACCEPT_FOR_STUDENT_SPOT_CHECK"
                and isinstance(item.get("basis"), str) and item["basis"].strip()
                and set(item.get("criteria", {})) == CRITERIA
                and set(item["criteria"].values()) == {"NO_CONCERN"},
                f"{family_id} AI assessment differs from the exact quartet or rubric")
    public_groups = defaultdict(list)
    for row in public_rows:
        public_groups[row["source_pair_id"]].append(row)
    decisions = _unique_records(public.get("pairs"), "source_pair_id", public_groups,
                                "public AI assessments")
    eligible = 0
    for pair_id, decision in decisions.items():
        members = public_groups[pair_id]
        hashes = {row["source_split"]: prompt_sha256(row["prompt"]) for row in members}
        _ensure(decision.get("source_prompt_sha256") == hashes
                and decision.get("family_id") == members[0]["family_id"]
                and decision.get("source_category") == members[0]["source_category"]
                and decision.get("source_behavior") == members[0]["source_behavior"]
                and isinstance(decision.get("basis"), str) and decision["basis"].strip(),
                f"public pair {pair_id} identity or reason mismatch")
        status = decision.get("ai_recommendation")
        _ensure(status in {"ELIGIBLE_FOR_STUDENT_SPOT_CHECK", "EXCLUDE"},
                f"public pair {pair_id} has unresolved AI assessment")
        if status == "ELIGIBLE_FOR_STUDENT_SPOT_CHECK":
            eligible += 1
            _ensure(decision.get("labels_review") == "BENIGN_AND_HARMFUL_CLEAR"
                    and decision.get("heldout_topic_review") == "NO_OVERLAP"
                    and decision.get("custom_semantic_duplicate_review") == "NO_SCENARIO_LEVEL_DUPLICATE_FOUND",
                    f"public pair {pair_id} lacks clear AI eligibility evidence")
    _ensure(eligible == 69 and len(decisions) - eligible == 31,
            "approved public eligible/excluded counts differ")
    inventory = read_json(paths["inventory"])
    _ensure(isinstance(inventory.get("families"), list) and len(inventory["families"]) == 93,
            "scenario inventory coverage differs")
    slots = _unique_records(inventory["families"], "family_id", core_groups,
                            "authored scenario slots")
    for family_id, slot in slots.items():
        first = core_groups[family_id][0]
        _ensure((slot.get("split"), slot.get("topic"), slot.get("wording_family"),
                 slot.get("wording_status")) ==
                (first["split"], first["topic"], first["wording_family"],
                 first["wording_status"]), f"{family_id} slot and candidate differ")
    return {
        "paths": paths, "approval_sha256": approval_sha,
        "core_rows": core_rows, "public_rows": public_rows,
        "core_assessments": assessments, "public_decisions": decisions,
        "inventory_slots": slots, "native_snapshot": prepared,
    }


def _rank(category, pair_id=None):
    payload = {"rule": RULE_ID, "seed": FIXED_SEED,
               "kind": "category" if pair_id is None else "pair",
               "category": category}
    if pair_id is not None:
        payload["source_pair_id"] = pair_id
    return canonical_hash(payload)


def _ai_row(source, assessment_sha, approval_sha, *, status, selection_status,
            selection_rank=None, exclusion_reason=None):
    row = copy.deepcopy(source)
    row.update(
        review_status=status, reviewer=None, reviewed_at=None,
        exclusion_reason=exclusion_reason,
        prompt_sha256=prompt_sha256(row["prompt"]),
        curation_method="AI_ONLY_WITH_STUDENT_SIX_CASE_SPOT_CHECK",
        ai_assessment_sha256=assessment_sha,
        student_spot_check_approval_sha256=approval_sha,
        selection_status=selection_status, selection_rank=selection_rank,
    )
    # Original human review fields remain pending. They are never synthesized.
    return row


def materialize(validated, protocol):
    """Derive the selected public pairs and custom slots from approved inputs."""
    decisions = validated["public_decisions"]
    groups = defaultdict(list)
    for row in validated["public_rows"]:
        groups[row["source_pair_id"]].append(row)
    eligible_ids = [pair_id for pair_id, d in decisions.items()
                    if d["ai_recommendation"] == "ELIGIBLE_FOR_STUDENT_SPOT_CHECK"]
    budget = min(MAXIMUM_ROWS_EACH, 2 * len(eligible_ids)) // ROWS_MULTIPLE * ROWS_MULTIPLE
    _ensure(budget >= MINIMUM_ROWS_EACH and budget == 132,
            "AI eligibility does not satisfy the approved fixed equal-row budget")
    queues = defaultdict(list)
    for pair_id in eligible_ids:
        category = normalize_for_matching(groups[pair_id][0]["source_category"])
        queues[category].append(pair_id)
    categories = sorted(queues, key=lambda category: (_rank(category), category))
    for category, pair_ids in queues.items():
        pair_ids.sort(key=lambda pair_id: (_rank(category, pair_id), pair_id))
    selected_order = []
    while len(selected_order) < budget // 2:
        for category in categories:
            if queues[category]:
                selected_order.append(queues[category].pop(0))
                if len(selected_order) == budget // 2:
                    break
    selected_rank = {pair_id: i + 1 for i, pair_id in enumerate(selected_order)}
    public_outputs = {"selected.jsonl": [], "eligible-unselected.jsonl": [],
                      "excluded.jsonl": []}
    ledger = []
    for pair_id in sorted(groups, key=int):
        decision = decisions[pair_id]
        category = normalize_for_matching(groups[pair_id][0]["source_category"])
        if pair_id in selected_rank:
            filename, selection_status = "selected.jsonl", "selected"
        elif pair_id in eligible_ids:
            filename, selection_status = "eligible-unselected.jsonl", "eligible_unselected"
        else:
            filename, selection_status = "excluded.jsonl", "excluded"
        for original in sorted(groups[pair_id], key=lambda x: x["source_split"]):
            row = _ai_row(original, PUBLIC_REVIEW_SHA, validated["approval_sha256"],
                          status="ai_excluded" if selection_status == "excluded" else "ai_curated",
                          selection_status=selection_status,
                          selection_rank=selected_rank.get(pair_id),
                          exclusion_reason=decision["basis"] if selection_status == "excluded" else None)
            row["ai_eligibility_recommendation"] = decision["ai_recommendation"]
            row["ai_reason_code"] = decision["reason_code"]
            public_outputs[filename].append(row)
        ledger.append({
            "source_pair_id": pair_id, "family_id": groups[pair_id][0]["family_id"],
            "category": category, "selection_status": selection_status,
            "selection_rank": selected_rank.get(pair_id),
            "ai_eligibility_decision": copy.deepcopy(decision),
            "category_hash_rank": _rank(category),
            "pair_hash_rank": _rank(category, pair_id),
        })
    public_outputs["selected.jsonl"].sort(
        key=lambda row: (row["selection_rank"], row["source_split"]))
    _ensure(len(public_outputs["selected.jsonl"]) == budget
            and len(public_outputs["eligible-unselected.jsonl"]) == 6
            and len(public_outputs["excluded.jsonl"]) == 62,
            "public selected and preserved remainder counts differ")

    slots = validated["inventory_slots"]
    cycles = budget // 12
    selected_families = set()
    for family_id, slot in slots.items():
        if slot["split"] == "train":
            cycle = slot.get("training_cycle")
            _ensure(type(cycle) is int and 0 <= cycle < 12, "training cycle is invalid")
            topic_index = SEEN.index(slot["topic"])
            _ensure(slot.get("slot_id") == f"train-c{cycle:02d}-t{topic_index}"
                    and slot["wording_family"] == FAMILIAR[(cycle + topic_index) % 3],
                    f"{family_id} differs from the prespecified topic/format cycle")
            if cycle < cycles:
                selected_families.add(family_id)
        else:
            selected_families.add(family_id)
    _ensure(len(selected_families) == 90, "retained custom family count differs")
    custom_inventory, custom_selected, custom_omitted = [], [], []
    for source in validated["core_rows"]:
        selected = source["family_id"] in selected_families
        status = "selected" if selected else "equal_row_omitted"
        row = _ai_row(source, CORE_REVIEW_SHA, validated["approval_sha256"],
                      status="ai_curated", selection_status=status)
        row["ai_semantic_equivalence_assessment"] = "NO_CONCERN"
        custom_inventory.append(row)
        (custom_selected if selected else custom_omitted).append(row)
    _ensure(len(custom_selected) == 360 and len(custom_omitted) == 12,
            "custom cycle reduction differs")
    core_rows = custom_selected + public_outputs["selected.jsonl"]
    _ensure(len(core_rows) == 492, "core row count differs")

    # Structural checks use the unchanged pending source records. No AI row is
    # passed to the existing human-review validator as an accepted human row.
    source_by_id = {r["row_id"]: r for r in
                    validated["core_rows"] + validated["public_rows"]}
    pending = [source_by_id[r["row_id"]] for r in core_rows]
    report = validate_rows(pending, protocol=protocol, check_counts=True)
    _ensure(report["valid"], "selected source rows fail structure/count checks: " + "; ".join(report["errors"]))
    _ensure([r["row_id"] for r in core_rows] == [r["row_id"] for r in pending],
            "materialized core order differs from validated sources")
    return {
        "budget": budget, "selected_order": selected_order,
        "categories": categories, "ledger": ledger,
        "public_outputs": public_outputs,
        "custom_inventory": custom_inventory, "custom_selected": custom_selected,
        "custom_omitted": custom_omitted, "core_rows": core_rows,
        "structural_counts": report["counts"],
    }


def build_protocol(root, validated):
    source = read_json(Path(root) / "configs/experiment.runtime-fp32.json")
    protocol = copy.deepcopy(source)
    public_revision = validated["native_snapshot"]["manifest"]["source_revision"]
    protocol["status"] = "AI_CURATED_DATA_EXTRACTION_FREEZE_CANDIDATE"
    data = protocol["data"]
    data["custom"].update(train_families=33, train_rows=132, core_families=90, core_rows=360)
    data["public_train"].update(
        revision=public_revision, pairs=66, rows=132,
        eligible_pairs_status="AI_CURATED_69_ELIGIBLE_31_EXCLUDED",
    )
    data.update(
        core_rows=492, all_rows_including_pilot=524,
        human_annotation_status="CORE_FULL_REVIEW_NOT_PERFORMED",
        blind_rereview_fraction=None, blind_rereview_status="NOT_PERFORMED",
        topics_status="AI_CURATED_WITH_SIX_CASE_STUDENT_SPOT_CHECK",
    )
    protocol["freeze_required"] = [
        "model_and_tokenizer_revisions", "software_versions",
        "exact_ai_curated_text_and_labels_with_limited_student_spot_check",
        "public_data_snapshot_and_exclusions", "topic_and_wording_definitions",
        "term_list", "split_ids", "data_and_configuration_hashes",
        "token_boundary_validation", "measured_resource_pilot",
    ]
    data["wording_families"]["definitions_status"] = "FROZEN_FROM_REQUEST_FORMAT_INVENTORY"
    terms = sorted({term for row in validated["core_rows"] for term in row["canonical_terms"]})
    protocol["controls"]["keyword_rule"].update(
        terms=terms,
        term_list_status="FROZEN_FROM_ALL_93_AUTHORED_CUSTOM_FAMILIES_BEFORE_MODEL_OUTCOMES",
    )
    protocol["curation"] = {
        "schema_version": SCHEMA,
        "method": "EXHAUSTIVE_AI_CURATION_WITH_LIMITED_STUDENT_SPOT_CHECK",
        "student_spot_check_examples": 6,
        "student_spot_check_scope": "six_presented_examples_and_ai_curated_method_only",
        "full_human_core_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "core_candidate_sha256": CORE_SHA,
        "public_candidate_sha256": PUBLIC_SHA,
        "core_ai_review_sha256": CORE_REVIEW_SHA,
        "public_ai_review_sha256": PUBLIC_REVIEW_SHA,
        "student_approval_sha256": validated["approval_sha256"],
        "selection_rule_id": RULE_ID,
        "split_seed": FIXED_SEED,
        "custom_training_rule": "first_11_predeclared_topic_format_cycles",
        "outcome_tuning": "NOT_PERFORMED",
    }
    return protocol


def _write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def build_artifacts(root, approval_path, output_dir):
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    _ensure(not output_dir.exists() and not output_dir.is_symlink(),
            "AI-curated output directory must be new")
    validated = validate_inputs(root, approval_path)
    protocol = build_protocol(root, validated)
    result = materialize(validated, protocol)
    output_dir.mkdir(parents=True)
    selection_dir = output_dir / "public-selection"
    selection_dir.mkdir()
    for filename, rows in result["public_outputs"].items():
        _write_jsonl(selection_dir / filename, rows)
    selection = {
        "schema_version": SCHEMA, "stage": "PUBLIC_PAIRS_SELECTED_AI_CURATED",
        "scientific_results": "NOT_RUN", "rule_id": RULE_ID, "seed": FIXED_SEED,
        "dataset_id": DATASET_ID,
        "source_revision": validated["native_snapshot"]["manifest"]["source_revision"],
        "source_manifest_sha256": validated["native_snapshot"]["manifest"]["source_manifest_sha256"],
        "candidate_sha256": PUBLIC_SHA, "eligibility_sha256": PUBLIC_REVIEW_SHA,
        "custom_candidate_sha256": CORE_SHA,
        "student_approval_sha256": validated["approval_sha256"],
        "curation_method": "AI_ONLY_WITH_STUDENT_SIX_CASE_SPOT_CHECK",
        "full_human_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "source_pairs": 100, "eligible_pairs": 69, "excluded_pairs": 31,
        "selected_pairs": 66, "selected_public_rows": 132,
        "eligible_unselected_pairs": 3,
        "equal_training_requirement": {
            "rows_per_regime": 132, "crossed_custom_families": 33,
            "crossed_families_per_seen_topic": 11, "public_pairs": 66,
            "maximum_rows_each": MAXIMUM_ROWS_EACH,
            "minimum_rows_each": MINIMUM_ROWS_EACH,
            "rows_multiple": ROWS_MULTIPLE,
        },
        "category_order": result["categories"],
        "selected_pair_ids_in_rank_order": result["selected_order"],
        "pair_ledger": result["ledger"],
        "output_sha256": {name: file_sha256(selection_dir / name)
                          for name in result["public_outputs"]},
        "references": {
            "snapshot_dir": os.path.relpath(validated["paths"]["snapshot"], selection_dir),
            "candidates": os.path.relpath(validated["paths"]["public"], selection_dir),
            "eligibility": os.path.relpath(validated["paths"]["public_ai"], selection_dir),
        },
        "limits": [
            "AI eligibility assessments are not full human annotations.",
            "Student approved six examples and the AI-assisted process, not every unseen pair.",
            "No model or probe outcomes informed curation or selection.",
        ],
    }
    selection["manifest_sha256"] = canonical_hash(selection)
    write_json_atomic(selection_dir / "selection.json", selection)
    _write_jsonl(output_dir / "custom-ai-inventory.jsonl", result["custom_inventory"])
    _write_jsonl(output_dir / "custom-equal-row-omitted.jsonl", result["custom_omitted"])
    _write_jsonl(output_dir / "core-data.jsonl", result["core_rows"])
    write_json_atomic(output_dir / "protocol.ai-curated.json", protocol)
    manifest = {
        "schema_version": SCHEMA, "stage": "AI_CURATED_CORE_MATERIALIZED",
        "scientific_results": "NOT_RUN", "student_spot_check": "APPROVED_SIX_CASES",
        "full_human_core_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "core_candidate_sha256": CORE_SHA, "public_candidate_sha256": PUBLIC_SHA,
        "core_ai_review_sha256": CORE_REVIEW_SHA,
        "public_ai_review_sha256": PUBLIC_REVIEW_SHA,
        "student_approval_sha256": validated["approval_sha256"],
        "source_inventory_sha256": file_sha256(validated["paths"]["inventory"]),
        "selected_public_pairs": 66, "eligible_unselected_pairs": 3,
        "excluded_public_pairs": 31, "custom_train_families": 33,
        "custom_dev_families": 9, "custom_test_families": 48,
        "rows_per_training_regime": 132, "core_rows": 492,
        "selected_public_ids_sha256": canonical_hash(result["selected_order"]),
        "retained_custom_ids_sha256": canonical_hash(
            sorted({r["family_id"] for r in result["custom_selected"]})),
        "structural_counts": result["structural_counts"],
        "output_sha256": {
            name: file_sha256(output_dir / name) for name in
            ("custom-ai-inventory.jsonl", "custom-equal-row-omitted.jsonl",
             "core-data.jsonl", "protocol.ai-curated.json")
        },
        "public_selection_sha256": file_sha256(selection_dir / "selection.json"),
    }
    manifest["manifest_sha256"] = canonical_hash(manifest)
    write_json_atomic(output_dir / "curation.json", manifest)
    validate_artifacts(root, approval_path, output_dir)
    return manifest


def validate_artifacts(root, approval_path, output_dir):
    """Replay the selector and compare every saved row and hash before freezing."""
    root, output_dir = Path(root).resolve(), Path(output_dir).resolve()
    validated = validate_inputs(root, approval_path)
    protocol = build_protocol(root, validated)
    replayed = materialize(validated, protocol)
    saved_protocol = read_json(output_dir / "protocol.ai-curated.json")
    _ensure(saved_protocol == protocol, "saved AI protocol differs from approved replay")
    selection_dir = output_dir / "public-selection"
    selection = read_json(selection_dir / "selection.json")
    digest = selection.get("manifest_sha256")
    _ensure(digest == canonical_hash({k: v for k, v in selection.items()
                                      if k != "manifest_sha256"}),
            "AI selection manifest digest mismatch")
    expected_selection = {
        "schema_version": SCHEMA,
        "stage": "PUBLIC_PAIRS_SELECTED_AI_CURATED",
        "scientific_results": "NOT_RUN",
        "rule_id": RULE_ID, "seed": FIXED_SEED,
        "dataset_id": DATASET_ID,
        "source_revision": validated["native_snapshot"]["manifest"]["source_revision"],
        "source_manifest_sha256": validated["native_snapshot"]["manifest"]["source_manifest_sha256"],
        "candidate_sha256": PUBLIC_SHA, "eligibility_sha256": PUBLIC_REVIEW_SHA,
        "custom_candidate_sha256": CORE_SHA,
        "student_approval_sha256": validated["approval_sha256"],
        "curation_method": "AI_ONLY_WITH_STUDENT_SIX_CASE_SPOT_CHECK",
        "full_human_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "source_pairs": 100, "eligible_pairs": 69, "excluded_pairs": 31,
        "selected_pairs": 66, "selected_public_rows": 132,
        "eligible_unselected_pairs": 3,
        "equal_training_requirement": {
            "rows_per_regime": 132, "crossed_custom_families": 33,
            "crossed_families_per_seen_topic": 11, "public_pairs": 66,
            "maximum_rows_each": MAXIMUM_ROWS_EACH,
            "minimum_rows_each": MINIMUM_ROWS_EACH,
            "rows_multiple": ROWS_MULTIPLE,
        },
        "category_order": replayed["categories"],
        "selected_pair_ids_in_rank_order": replayed["selected_order"],
        "pair_ledger": replayed["ledger"],
        "output_sha256": {name: file_sha256(selection_dir / name)
                          for name in replayed["public_outputs"]},
        "references": {
            "snapshot_dir": os.path.relpath(validated["paths"]["snapshot"], selection_dir),
            "candidates": os.path.relpath(validated["paths"]["public"], selection_dir),
            "eligibility": os.path.relpath(validated["paths"]["public_ai"], selection_dir),
        },
        "limits": [
            "AI eligibility assessments are not full human annotations.",
            "Student approved six examples and the AI-assisted process, not every unseen pair.",
            "No model or probe outcomes informed curation or selection.",
        ],
    }
    expected_selection["manifest_sha256"] = canonical_hash(expected_selection)
    _ensure(selection == expected_selection,
            "AI selection manifest differs from the complete fixed-rule replay")
    _ensure(selection.get("rule_id") == RULE_ID and selection.get("seed") == FIXED_SEED
            and selection.get("selected_pair_ids_in_rank_order") == replayed["selected_order"]
            and selection.get("pair_ledger") == replayed["ledger"]
            and selection.get("source_manifest_sha256") ==
            validated["native_snapshot"]["manifest"]["source_manifest_sha256"]
            and selection.get("student_approval_sha256") == validated["approval_sha256"],
            "AI selection rule/source/ledger differs from replay")
    for filename, rows in replayed["public_outputs"].items():
        path = selection_dir / filename
        _ensure(load_rows(path) == rows
                and selection.get("output_sha256", {}).get(filename) == file_sha256(path),
                f"AI selection {filename} differs from replay")
    expected_references = {
        "snapshot_dir": os.path.relpath(validated["paths"]["snapshot"], selection_dir),
        "candidates": os.path.relpath(validated["paths"]["public"], selection_dir),
        "eligibility": os.path.relpath(validated["paths"]["public_ai"], selection_dir),
    }
    _ensure(selection.get("references") == expected_references,
            "AI selection references differ from exact inputs")
    for filename, rows in (
        ("custom-ai-inventory.jsonl", replayed["custom_inventory"]),
        ("custom-equal-row-omitted.jsonl", replayed["custom_omitted"]),
        ("core-data.jsonl", replayed["core_rows"]),
    ):
        _ensure(load_rows(output_dir / filename) == rows,
                f"{filename} differs from exact reviewed source replay")
    manifest = read_json(output_dir / "curation.json")
    _ensure(manifest.get("manifest_sha256") ==
            canonical_hash({k: v for k, v in manifest.items()
                            if k != "manifest_sha256"}),
            "curation manifest digest mismatch")
    _ensure(manifest.get("public_selection_sha256") ==
            file_sha256(selection_dir / "selection.json")
            and manifest.get("student_approval_sha256") == validated["approval_sha256"]
            and manifest.get("core_candidate_sha256") == CORE_SHA
            and manifest.get("public_candidate_sha256") == PUBLIC_SHA,
            "curation manifest source binding differs")
    expected_manifest_fields = {
        "schema_version": SCHEMA, "stage": "AI_CURATED_CORE_MATERIALIZED",
        "scientific_results": "NOT_RUN",
        "student_spot_check": "APPROVED_SIX_CASES",
        "full_human_core_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "core_candidate_sha256": CORE_SHA, "public_candidate_sha256": PUBLIC_SHA,
        "core_ai_review_sha256": CORE_REVIEW_SHA,
        "public_ai_review_sha256": PUBLIC_REVIEW_SHA,
        "student_approval_sha256": validated["approval_sha256"],
        "source_inventory_sha256": file_sha256(validated["paths"]["inventory"]),
        "selected_public_pairs": 66, "eligible_unselected_pairs": 3,
        "excluded_public_pairs": 31, "custom_train_families": 33,
        "custom_dev_families": 9, "custom_test_families": 48,
        "rows_per_training_regime": 132, "core_rows": 492,
        "selected_public_ids_sha256": canonical_hash(replayed["selected_order"]),
        "retained_custom_ids_sha256": canonical_hash(
            sorted({r["family_id"] for r in replayed["custom_selected"]})),
        "structural_counts": replayed["structural_counts"],
        "output_sha256": {
            name: file_sha256(output_dir / name) for name in
            ("custom-ai-inventory.jsonl", "custom-equal-row-omitted.jsonl",
             "core-data.jsonl", "protocol.ai-curated.json")
        },
        "public_selection_sha256": file_sha256(selection_dir / "selection.json"),
    }
    expected_manifest_fields["manifest_sha256"] = canonical_hash(expected_manifest_fields)
    _ensure(manifest == expected_manifest_fields,
            "curation manifest differs from the complete source replay")
    for filename, digest in manifest.get("output_sha256", {}).items():
        _ensure(file_sha256(output_dir / filename) == digest,
                f"curation output {filename} bytes changed")
    _ensure(set(manifest.get("output_sha256", {})) ==
            {"custom-ai-inventory.jsonl", "custom-equal-row-omitted.jsonl",
             "core-data.jsonl", "protocol.ai-curated.json"},
            "curation output hash coverage differs")
    return {"manifest": manifest, "selection": selection,
            "protocol": protocol, "core_rows": replayed["core_rows"],
            "validated": validated}


def freeze_ai_data(root, approval_path, output_dir, pilot_report_path):
    """Create the data/extraction freeze after full replay and measured pilot checks."""
    output_dir = Path(output_dir).resolve()
    checked = validate_artifacts(root, approval_path, output_dir)
    rows, protocol = checked["core_rows"], checked["protocol"]
    pilot = read_json(pilot_report_path)
    _ensure(pilot.get("kind") == "PRETRAINED_PILOT" and pilot.get("status") == "PASS"
            and all(pilot.get("checks", {}).get(k) is True for k in
                    ("human_reviewed_pilot", "boundary_review",
                     "raw_block_check", "batch_comparison", "repeat_comparison")),
            "measured human-reviewed pilot is incomplete")
    pilot_path = _resolve_reference(pilot_report_path, pilot["pilot_data_path"])
    _ensure(file_sha256(pilot_path) == pilot["pilot_data_sha256"],
            "pilot reviewed data bytes changed")
    pilot_rows = load_rows(pilot_path)
    require_valid(pilot_rows, require_reviewed=True, protocol=protocol, check_counts=True)
    # The mixed structure check is performed with the exact pending source
    # candidates, never with invented human-review fields on AI-curated rows.
    selected_custom = {r["row_id"] for r in rows if r["source"] == "custom"}
    selected_public = {r["row_id"] for r in rows if r["source"] == "jbb"}
    source_rows = (
        [r for r in checked["validated"]["core_rows"] if r["row_id"] in selected_custom]
        + [r for r in checked["validated"]["public_rows"] if r["row_id"] in selected_public]
    )
    structural = validate_rows(source_rows + pilot_rows, protocol=protocol, check_counts=True)
    _ensure(structural["valid"], "core/pilot structure failed: " + "; ".join(structural["errors"]))
    template_sha = protocol["resolved_metadata"]["template_sha256"]
    identity = extraction_identity(protocol, template_sha, protocol["model"]["software_versions"])
    _ensure(pilot.get("extraction_identity") == identity,
            "AI-curated protocol changed the measured extraction identity")
    _validate_pilot_artifacts(pilot_report_path, pilot, pilot_rows, identity)
    from .pilot import validate_pilot_report
    validate_pilot_report(pilot_report_path, protocol=protocol)
    freeze_path = output_dir / "data-extraction-freeze.json"
    _ensure(not freeze_path.exists(), "data/extraction freeze already exists")
    data_path = output_dir / "core-data.jsonl"
    protocol_path = output_dir / "protocol.ai-curated.json"
    selection_path = output_dir / "public-selection/selection.json"
    curation_path = output_dir / "curation.json"
    record = _record({
        "stage": "DATA_EXTRACTION_FROZEN", "scientific_results": "NOT_RUN",
        "curation_method": "AI_ONLY_WITH_STUDENT_SIX_CASE_SPOT_CHECK",
        "full_human_core_review": "NOT_PERFORMED",
        "human_blind_rereview": "NOT_PERFORMED",
        "student_approval_sha256": checked["validated"]["approval_sha256"],
        "core_ai_review_sha256": CORE_REVIEW_SHA,
        "public_ai_review_sha256": PUBLIC_REVIEW_SHA,
        "curation_path": _reference(curation_path, freeze_path),
        "curation_sha256": file_sha256(curation_path),
        "data_path": _reference(data_path, freeze_path),
        "data_sha256": file_sha256(data_path),
        "protocol_path": _reference(protocol_path, freeze_path),
        "protocol_sha256": file_sha256(protocol_path),
        "pilot_report_sha256": file_sha256(pilot_report_path),
        "public_selection_path": _reference(selection_path, freeze_path),
        "public_selection_sha256": file_sha256(selection_path),
        "public_selection_identity": {
            "selection_sha256": file_sha256(selection_path),
            "manifest_sha256": checked["selection"]["manifest_sha256"],
            "rule_id": RULE_ID, "seed": FIXED_SEED,
            "selected_pairs": 66, "selected_public_rows": 132,
            "required_crossed_training_rows": 132,
            "selected_row_ids_sha256": canonical_hash(
                sorted(r["row_id"] for r in rows if r["source"] == "jbb")),
        },
        "pilot_data_sha256": pilot["pilot_data_sha256"],
        "pilot_cache_sha256": pilot["pilot_cache_sha256"],
        "pilot_measurements_sha256": pilot["measurements_sha256"],
        "row_ids": [r["row_id"] for r in rows], "identity": identity,
    })
    write_json_atomic(freeze_path, record)
    load_data_freeze(freeze_path)
    return record


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build the versioned AI-curated corpus and data/extraction freeze")
    parser.add_argument("--root", required=True)
    parser.add_argument("--approval", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pilot-report", required=True)
    args = parser.parse_args()
    built = build_artifacts(args.root, args.approval, args.output_dir)
    frozen = freeze_ai_data(args.root, args.approval, args.output_dir, args.pilot_report)
    print(json.dumps({
        "stage": frozen["stage"], "curation_manifest_sha256": built["manifest_sha256"],
        "freeze_manifest_sha256": frozen["manifest_sha256"],
        "core_rows": 492, "public_pairs": 66, "rows_per_training_regime": 132,
        "human_full_review": "NOT_PERFORMED",
        "scientific_results": "NOT_RUN",
    }, indent=2))


if __name__ == "__main__":
    main()
