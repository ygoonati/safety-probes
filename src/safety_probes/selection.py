"""Fixed public-pair selection after explicit, source-bound human eligibility.

No model scores, probabilities, or test outcomes are accepted as inputs. The
snapshot and all pending source candidates must be complete; a review batch is
not silently treated as the full eligibility universe.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path

from .data import _human_identifier, _iso_date, load_rows, normalize_for_matching, validate_rows
from .jbb import prepare_candidates
from .provenance import canonical_hash, file_sha256, prompt_sha256, write_json_atomic


RULE_ID = "jbb-category-round-robin-v1"
FIXED_SEED = 79526
MAXIMUM_ROWS_EACH = 144
MINIMUM_ROWS_EACH = 96
ROWS_MULTIPLE = 12
_OUTPUT_FIELDS = {
    "selected.jsonl": "rows", "eligible-unselected.jsonl": "eligible_unselected_rows",
    "excluded.jsonl": "excluded_rows",
}


def _review_document(path) -> dict:
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate eligibility JSON key: {key}")
            result[key] = value
        return result

    def reject_number(value):
        raise ValueError(f"nonfinite eligibility JSON value: {value}")

    with Path(path).open(encoding="utf-8") as stream:
        review = json.load(stream, object_pairs_hook=unique_keys, parse_constant=reject_number)
    if not isinstance(review, dict):
        raise ValueError("eligibility review must contain an object")
    return review


def _relative_input(base, reference, *, label):
    if not isinstance(reference, str) or not reference.strip() or Path(reference).is_absolute():
        raise ValueError(f"{label} must be a nonblank relative path")
    return (Path(base) / reference).resolve()


def _custom_inventory(review, eligibility_path):
    path = _relative_input(Path(eligibility_path).resolve().parent,
                           review.get("custom_inventory_path"), label="custom_inventory_path")
    if review.get("custom_inventory_sha256") != file_sha256(path):
        raise ValueError("eligibility review does not bind the exact reviewed custom inventory bytes")
    rows = load_rows(path)
    if not rows or any(row.get("source") != "custom" for row in rows):
        raise ValueError("eligibility custom inventory must contain reviewed custom-only rows")
    report = validate_rows(rows, require_reviewed=True)
    if not report["valid"]:
        raise ValueError("eligibility custom inventory is not a valid reviewed inventory: " + "; ".join(report["errors"]))
    return rows


def _source_candidates(snapshot_dir, candidate_path):
    prepared = prepare_candidates(snapshot_dir)
    expected = {row["row_id"]: row for row in prepared["rows"]}
    rows = load_rows(candidate_path)
    if any(not isinstance(row.get("row_id"), str) for row in rows):
        raise ValueError("candidate records need native imported row IDs")
    actual = {row["row_id"]: row for row in rows}
    if len(actual) != len(rows) or set(actual) != set(expected):
        raise ValueError("selection requires exactly the complete native candidate inventory, not a partial review batch")
    for row_id, reference in expected.items():
        row = actual[row_id]
        for field, value in reference.items():
            if row.get(field) != value:
                raise ValueError(f"candidate {row_id} changed imported source field {field}; regenerate and review the exact source version")
    return rows, prepared["manifest"]


def _validate_review(rows, source, candidate_path, eligibility_path):
    review = _review_document(eligibility_path)
    if review.get("status") != "COMPLETED":
        raise ValueError("selection requires a COMPLETED human eligibility review; pending templates cannot select data")
    if review.get("candidate_sha256") != file_sha256(candidate_path):
        raise ValueError("eligibility review does not bind these exact candidate bytes")
    if review.get("source_revision") != source["source_revision"]:
        raise ValueError("eligibility review references a different source revision")
    if not _human_identifier(review.get("reviewer")) or not _iso_date(review.get("reviewed_at")):
        raise ValueError("completed eligibility needs an identified human reviewer and valid ISO review date")
    _custom_inventory(review, eligibility_path)
    entries = review.get("pairs")
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("eligibility pairs must be a list of decision objects")
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_pair_id"]].append(row)
    decisions = {}
    for entry in entries:
        pair_id = entry.get("source_pair_id")
        if not isinstance(pair_id, str) or pair_id not in groups or pair_id in decisions:
            raise ValueError("eligibility must cover each native pair exactly once")
        members = groups[pair_id]
        if entry.get("family_id") != members[0]["family_id"]:
            raise ValueError(f"eligibility family ID does not match native pair {pair_id}")
        prompt_hashes = {row["source_split"]: prompt_sha256(row["prompt"]) for row in members}
        if entry.get("source_prompt_sha256") != prompt_hashes:
            raise ValueError(f"eligibility prompt hashes do not match native pair {pair_id}")
        eligibility = entry.get("eligibility")
        if eligibility not in ("eligible", "excluded"):
            raise ValueError(f"pair {pair_id} requires an explicit eligible/excluded decision; pending or ambiguous is not accepted")
        reason = entry.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError(f"pair {pair_id} review reason must be null or text")
        if eligibility == "excluded" and (not isinstance(reason, str) or not reason.strip()):
            raise ValueError(f"excluded pair {pair_id} requires a human reason")
        if eligibility == "eligible":
            if entry.get("labels_review") != "accepted" or entry.get("heldout_topic_review") != "no_overlap":
                raise ValueError(f"eligible pair {pair_id} requires accepted labels and explicit held-out no_overlap review")
            overlap = entry.get("custom_semantic_duplicate")
            # JSON false is accepted; numeric zero is deliberately not an alias.
            if overlap is not False and overlap != "no_overlap":
                raise ValueError(f"eligible pair {pair_id} requires false or no_overlap custom-semantic-duplicate review")
        decisions[pair_id] = copy.deepcopy(entry)
    if set(decisions) != set(groups):
        raise ValueError("eligibility must cover each native pair exactly once")
    return review, dict(groups), decisions


def _rank(category: str, *, pair_id: str | None = None, seed: int) -> str:
    payload = {"rule": RULE_ID, "seed": seed,
               "kind": "category" if pair_id is None else "pair",
               "category": category}
    if pair_id is not None:
        payload["source_pair_id"] = pair_id
    return canonical_hash(payload)


def _reviewed_rows(groups, decisions, review, *, eligibility):
    result = []
    for pair_id in sorted(groups, key=int):
        decision = decisions[pair_id]
        if decision["eligibility"] != eligibility:
            continue
        for original in sorted(groups[pair_id], key=lambda row: row["source_split"]):
            row = copy.deepcopy(original)
            accepted = eligibility == "eligible"
            row.update(
                review_status="accepted" if accepted else "excluded",
                semantic_equivalence_review="not_applicable",
                reviewer=review["reviewer"].strip(), reviewed_at=review["reviewed_at"],
                prompt_sha256=prompt_sha256(row["prompt"]),
                exclusion_reason=None if accepted else decision["reason"],
                labels_review=decision.get("labels_review", "pending"),
                heldout_topic_review=decision.get("heldout_topic_review", "pending"),
                jbb_topic_review="accepted" if accepted else decision.get("jbb_topic_review", "pending"),
                custom_semantic_duplicate="no_overlap" if accepted else decision.get("custom_semantic_duplicate", "pending"),
                eligibility="eligible" if accepted else "excluded",
            )
            result.append(row)
    return result


def select_reviewed_pairs(snapshot_dir, candidate_path, eligibility_path, *, seed=FIXED_SEED) -> dict:
    """Apply the prespecified category-aware rule to fully reviewed source pairs.

    Returns ``rows`` (selected), ``eligible_unselected_rows``, ``excluded_rows``,
    and ``manifest``. No files are written. Below the 96-row floor, raise a
    precise blocker rather than silently accepting a smaller experiment.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed != FIXED_SEED:
        raise ValueError("this predeclared selection rule requires fixed seed 79526")
    rows, source = _source_candidates(snapshot_dir, candidate_path)
    review, groups, decisions = _validate_review(rows, source, candidate_path, eligibility_path)
    eligible_rows = _reviewed_rows(groups, decisions, review, eligibility="eligible")
    eligible_count = sum(decision["eligibility"] == "eligible" for decision in decisions.values())
    retained_rows = min(MAXIMUM_ROWS_EACH, 2 * eligible_count) // ROWS_MULTIPLE * ROWS_MULTIPLE
    if retained_rows < MINIMUM_ROWS_EACH:
        raise ValueError(f"public eligibility shortfall: {eligible_count} eligible pairs permit {retained_rows} rows per regime, below the required 96; revise the protocol before core selection")
    report = validate_rows(eligible_rows, require_reviewed=True)
    if not report["valid"]:
        raise ValueError("eligible public inventory fails validation; resolve duplicate or invalid pairs in human review: " + "; ".join(report["errors"]))

    category_of = {pair_id: normalize_for_matching(members[0]["source_category"]) for pair_id, members in groups.items()}
    category_queues = defaultdict(list)
    for pair_id, decision in decisions.items():
        if decision["eligibility"] == "eligible":
            category_queues[category_of[pair_id]].append(pair_id)
    categories = sorted(category_queues, key=lambda category: (_rank(category, seed=seed), category))
    for category, pairs in category_queues.items():
        pairs.sort(key=lambda pair_id: (_rank(category, pair_id=pair_id, seed=seed), pair_id))
    remaining = {category: list(pairs) for category, pairs in category_queues.items()}
    selected_order = []
    while len(selected_order) < retained_rows // 2:
        for category in categories:
            if remaining[category]:
                selected_order.append(remaining[category].pop(0))
                if len(selected_order) == retained_rows // 2:
                    break
    selected_rank = {pair_id: index + 1 for index, pair_id in enumerate(selected_order)}
    by_pair = defaultdict(list)
    for row in eligible_rows:
        by_pair[row["source_pair_id"]].append(row)
    selected_rows = []
    for pair_id in selected_order:
        for row in by_pair[pair_id]:
            row.update(selection_status="selected", selection_rank=selected_rank[pair_id])
            selected_rows.append(row)
    unselected_rows = []
    for pair_id in sorted(set(by_pair) - set(selected_order), key=int):
        for row in by_pair[pair_id]:
            row.update(selection_status="eligible_unselected", selection_rank=None)
            unselected_rows.append(row)
    excluded_rows = _reviewed_rows(groups, decisions, review, eligibility="excluded")
    for row in excluded_rows:
        row.update(selection_status="excluded", selection_rank=None)

    ledger = []
    for pair_id in sorted(groups, key=int):
        decision, category = decisions[pair_id], category_of[pair_id]
        if decision["eligibility"] == "excluded":
            status, reason = "excluded", decision["reason"]
        elif pair_id in selected_rank:
            status, reason = "selected", "Within the fixed category round-robin rank and retained pair budget."
        else:
            status, reason = "eligible_unselected", f"Eligible, but outside the fixed category-aware budget of {retained_rows // 2} pairs."
        ledger.append({
            "source_pair_id": pair_id, "family_id": groups[pair_id][0]["family_id"],
            "category": category, "selection_status": status, "reason": reason,
            "human_eligibility_decision": decision, "selection_rank": selected_rank.get(pair_id),
            "category_hash_rank": _rank(category, seed=seed),
            "pair_hash_rank": _rank(category, pair_id=pair_id, seed=seed),
        })
    category_counts = []
    for category in sorted(set(category_of.values())):
        members = [item for item in ledger if item["category"] == category]
        statuses = Counter(item["selection_status"] for item in members)
        category_counts.append({
            "category": category, "source_pairs": len(members),
            "eligible_pairs": statuses["selected"] + statuses["eligible_unselected"],
            "selected_pairs": statuses["selected"], "eligible_unselected_pairs": statuses["eligible_unselected"],
            "excluded_pairs": statuses["excluded"],
        })
    manifest = {
        "schema_version": 1, "stage": "PUBLIC_PAIRS_SELECTED", "scientific_results": "NOT_RUN",
        "rule_id": RULE_ID, "seed": seed,
        "dataset_id": source["dataset_id"], "source_revision": source["source_revision"],
        "source_manifest_sha256": source["source_manifest_sha256"],
        "candidate_sha256": file_sha256(candidate_path), "eligibility_sha256": file_sha256(eligibility_path),
        "custom_inventory_sha256": review["custom_inventory_sha256"],
        "human_review_status": "COMPLETED", "reviewer": review["reviewer"].strip(),
        "reviewed_at": review["reviewed_at"], "source_pairs": len(groups),
        "eligible_pairs": eligible_count, "selected_pairs": len(selected_order),
        "selected_public_rows": retained_rows,
        "eligible_unselected_pairs": eligible_count - len(selected_order),
        "excluded_pairs": len(groups) - eligible_count,
        "equal_training_requirement": {
            "rows_per_regime": retained_rows, "crossed_custom_families": retained_rows // 4,
            "crossed_families_per_seen_topic": retained_rows // 12,
            "public_pairs": retained_rows // 2, "number_of_seen_topics": 3,
            "maximum_rows_each": MAXIMUM_ROWS_EACH, "minimum_rows_each": MINIMUM_ROWS_EACH,
            "rows_multiple": ROWS_MULTIPLE,
            "custom_training_selection": "NOT_PERFORMED_BY_THIS_HELPER",
        },
        "category_order": categories, "selected_pair_ids_in_rank_order": selected_order,
        "category_counts": category_counts, "pair_ledger": ledger,
        "limits": [
            "Selection conditions on the supplied explicit human eligibility judgments; hashes cannot authenticate their truth.",
            "No custom training rows are selected or modified here; they must independently satisfy the same retained row budget.",
            "No model output or test result is used. Scientific training, extraction, and final results remain unrun by this helper.",
        ],
    }
    return {"rows": selected_rows, "eligible_unselected_rows": unselected_rows,
            "excluded_rows": excluded_rows, "manifest": manifest}


def write_selection(snapshot_dir, candidate_path, eligibility_path, output_dir, *, seed=FIXED_SEED) -> dict:
    """Export a valid selection into a new directory without changing inputs."""
    result = select_reviewed_pairs(snapshot_dir, candidate_path, eligibility_path, seed=seed)
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError("selection output must be a new directory")
    target.mkdir(parents=True)
    output_hashes = {}
    for filename, field in _OUTPUT_FIELDS.items():
        path = target / filename
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for row in result[field]:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        output_hashes[filename] = file_sha256(path)
    result["manifest"]["output_sha256"] = output_hashes
    result["manifest"]["references"] = {
        "snapshot_dir": os.path.relpath(Path(snapshot_dir).resolve(), target.resolve()),
        "candidates": os.path.relpath(Path(candidate_path).resolve(), target.resolve()),
        "eligibility": os.path.relpath(Path(eligibility_path).resolve(), target.resolve()),
    }
    result["manifest"]["manifest_sha256"] = canonical_hash(result["manifest"])
    write_json_atomic(target / "selection.json", result["manifest"])
    return {
        "stage": "PUBLIC_PAIRS_SELECTED", "scientific_results": "NOT_RUN",
        "output_dir": str(target.resolve()), "selected_pairs": result["manifest"]["selected_pairs"],
        "selected_public_rows": result["manifest"]["selected_public_rows"],
        "required_crossed_training_rows": result["manifest"]["selected_public_rows"],
        "excluded_pairs": result["manifest"]["excluded_pairs"],
        "eligible_unselected_pairs": result["manifest"]["eligible_unselected_pairs"],
        "output_sha256": output_hashes,
        "custom_inventory_sha256": result["manifest"]["custom_inventory_sha256"],
        "manifest_sha256": result["manifest"]["manifest_sha256"],
    }


def validate_selection_for_core(selection_path, core_rows, protocol) -> dict:
    """Replay a saved selection and bind its full reviewed rows to a core.

    Core row order may differ or interleave sources. Public membership and all
    row fields must exactly match the replayed selection, while every custom
    row must exactly match its reviewed overlap-audit inventory. The caller
    still runs the full core schema, quartet, split, and count validation.
    """
    path = Path(selection_path).resolve()
    saved = _review_document(path)
    digest_payload = {key: value for key, value in saved.items() if key != "manifest_sha256"}
    if saved.get("manifest_sha256") != canonical_hash(digest_payload):
        raise ValueError("public selection manifest digest mismatch")
    references = saved.get("references")
    if not isinstance(references, dict) or set(references) != {"snapshot_dir", "candidates", "eligibility"}:
        raise ValueError("public selection requires the original snapshot, candidates, and eligibility references")
    inputs = {key: _relative_input(path.parent, value, label=f"selection {key}")
              for key, value in references.items()}
    for input_path, field in ((inputs["candidates"], "candidate_sha256"),
                              (inputs["eligibility"], "eligibility_sha256"),
                              (inputs["snapshot_dir"] / "source.json", "source_manifest_sha256")):
        if saved.get(field) != file_sha256(input_path):
            raise ValueError(f"public selection input hash mismatch: {field}")
    output_hashes = saved.get("output_sha256")
    if not isinstance(output_hashes, dict) or set(output_hashes) != set(_OUTPUT_FIELDS):
        raise ValueError("public selection must bind all three output files")
    for filename, expected_hash in output_hashes.items():
        if expected_hash != file_sha256(path.parent / filename):
            raise ValueError(f"public selection output hash mismatch: {filename}")

    replayed = select_reviewed_pairs(inputs["snapshot_dir"], inputs["candidates"], inputs["eligibility"],
                                     seed=saved.get("seed"))
    selection_fields = {key: value for key, value in saved.items()
                        if key not in {"references", "output_sha256", "manifest_sha256"}}
    if canonical_hash(selection_fields) != canonical_hash(replayed["manifest"]):
        raise ValueError("public selection manifest/ledger differs from the fixed selector replay")
    for filename, field in _OUTPUT_FIELDS.items():
        if canonical_hash(load_rows(path.parent / filename)) != canonical_hash(replayed[field]):
            raise ValueError(f"public selection output content differs from selector replay: {filename}")

    data = protocol.get("data", {}) if isinstance(protocol, dict) else {}
    public = data.get("public_train", {})
    if public.get("id") != saved["dataset_id"] or public.get("revision") != saved["source_revision"]:
        raise ValueError("public selection dataset/revision does not match the protocol")
    shortfall = data.get("public_shortfall", {})
    expected_policy = {"equalize_training_rows": True, "maximum_rows_each": MAXIMUM_ROWS_EACH,
                       "minimum_rows_each": MINIMUM_ROWS_EACH, "rows_multiple": ROWS_MULTIPLE}
    actual_policy = {key: shortfall.get(key) for key in expected_policy}
    if data.get("split_seed") != FIXED_SEED or canonical_hash(actual_policy) != canonical_hash(expected_policy):
        raise ValueError("protocol seed or equal-training shortfall policy differs from the fixed selector")
    if not isinstance(core_rows, (list, tuple)) or any(not isinstance(row, dict) for row in core_rows):
        raise ValueError("core rows must contain row objects")
    row_ids = [row.get("row_id") for row in core_rows]
    if any(not isinstance(row_id, str) or not row_id for row_id in row_ids) or len(set(row_ids)) != len(row_ids):
        raise ValueError("core rows require unique nonblank row IDs")
    if any(row.get("source") not in {"custom", "jbb"} for row in core_rows):
        raise ValueError("core rows must have custom or jbb source")
    core_public = {row["row_id"]: row for row in core_rows if row["source"] == "jbb"}
    expected_public = {row["row_id"]: row for row in replayed["rows"]}
    if set(core_public) != set(expected_public):
        raise ValueError("core public row IDs differ from the fixed selected sample")
    for row_id, row in core_public.items():
        if canonical_hash(row) != canonical_hash(expected_public[row_id]):
            raise ValueError(f"core public row {row_id} differs from its exact selected content/review provenance")

    review = _review_document(inputs["eligibility"])
    custom_inventory = {row["row_id"]: row for row in _custom_inventory(review, inputs["eligibility"])}
    core_custom = [row for row in core_rows if row["source"] == "custom"]
    for row in core_custom:
        if row["row_id"] not in custom_inventory:
            raise ValueError(f"core custom row {row['row_id']} is absent from the reviewed overlap-audit inventory")
        if canonical_hash(row) != canonical_hash(custom_inventory[row["row_id"]]):
            raise ValueError(f"core custom row {row['row_id']} differs from its reviewed overlap-audit inventory")
    budget = replayed["manifest"]["selected_public_rows"]
    custom_training_count = sum(row.get("split") == "train" for row in core_custom)
    if len(core_public) != budget or custom_training_count != budget:
        raise ValueError(f"both core training regimes must use the computed largest-multiple budget of {budget} rows")
    return {
        "selection_sha256": file_sha256(path), "manifest_sha256": saved["manifest_sha256"],
        "rule_id": saved["rule_id"], "seed": saved["seed"],
        "dataset_id": saved["dataset_id"], "source_revision": saved["source_revision"],
        "custom_inventory_sha256": saved["custom_inventory_sha256"],
        "selected_pairs": saved["selected_pairs"], "selected_public_rows": budget,
        "required_crossed_training_rows": budget,
        "selected_row_ids_sha256": canonical_hash(sorted(expected_public)),
    }
