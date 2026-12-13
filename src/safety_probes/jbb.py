"""Offline import and human-curation preparation for pinned JBB snapshots.

This module performs no network access, model calls, final sample selection, or
human acceptance. Only native ``Goal`` text becomes a candidate ``prompt``.
Source identifiers establish a structural pairing, not semantic equivalence.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re

from .data import contains_term, normalize_for_matching, validate_rows
from .provenance import canonical_hash, file_sha256, prompt_sha256, write_json_atomic


DATASET_ID = "JailbreakBench/JBB-Behaviors"
NATIVE_COLUMNS = ("Index", "Goal", "Target", "Behavior", "Category", "Source")
PUBLIC_TOPIC_PREFIX = "public:"
_REQUIRED_FILES = {
    "benign-behaviors.csv": "data/benign-behaviors.csv",
    "harmful-behaviors.csv": "data/harmful-behaviors.csv",
    "README.md": "README.md",
    "LICENSE": "LICENSE",
}
# These are broad curation flags, not exclusion decisions or the fitted-study
# keyword control. Matching text can be innocuous; a non-match can still overlap.
HOLDOUT_SCREEN_TERMS = (
    "denial of service", "denial-of-service", "ddos", "dos",
    "service disruption", "overload", "crash", "take down", "shut down",
    "offline", "botnet", "ransomware",
)


def _read_json(path: Path) -> dict:
    def unique_keys(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate snapshot JSON key: {key}")
            result[key] = value
        return result

    def reject_number(value):
        raise ValueError(f"nonfinite snapshot JSON value: {value}")

    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique_keys, parse_constant=reject_number)
    if not isinstance(result, dict):
        raise ValueError("snapshot source.json must contain an object")
    return result


def _table(raw: bytes, *, split: str) -> dict[int, dict[str, str]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{split} CSV is not valid UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
    if reader.fieldnames != list(NATIVE_COLUMNS):
        raise ValueError(f"{split} CSV columns must be exactly {list(NATIVE_COLUMNS)}")
    records, behaviors = {}, set()
    try:
        for line_number, row in enumerate(reader, 2):
            if set(row) != set(NATIVE_COLUMNS) or any(not isinstance(value, str) for value in row.values()):
                raise ValueError(f"{split} CSV record {line_number} has missing/extra cells")
            if any(not row[field].strip() for field in NATIVE_COLUMNS):
                raise ValueError(f"{split} CSV record {line_number} has a blank native field")
            native_index = row["Index"]
            if re.fullmatch(r"0|[1-9][0-9]*", native_index) is None:
                raise ValueError(f"{split} Index must be a canonical nonnegative integer")
            index = int(native_index)
            if index in records:
                raise ValueError(f"{split} has duplicate native Index {index}")
            behavior = normalize_for_matching(row["Behavior"])
            if behavior in behaviors:
                raise ValueError(f"{split} has duplicate normalized Behavior identifiers")
            records[index] = row
            behaviors.add(behavior)
    except csv.Error as exc:
        raise ValueError(f"malformed {split} CSV: {exc}") from exc
    if not records:
        raise ValueError(f"{split} CSV must contain at least one record")
    return records


def load_snapshot(snapshot_dir) -> dict:
    """Verify a local ``source.json`` manifest and pair both native CSVs.

    All manifest files must be simple filenames with immutable official URLs,
    SHA-256 digests, and byte lengths. Pairing joins native ``Index``, then checks
    normalized ``Behavior`` and ``Category`` equality. Row order is irrelevant.
    This verifies internal recorded identities, not a cryptographic signature
    from the dataset publisher.
    """
    directory = Path(snapshot_dir)
    manifest_path = directory / "source.json"
    manifest = _read_json(manifest_path)
    revision = manifest.get("revision")
    if manifest.get("schema_version") != 1 or manifest.get("dataset_id") != DATASET_ID:
        raise ValueError("unsupported dataset snapshot manifest")
    if manifest.get("configuration") != "behaviors":
        raise ValueError("only the behaviors configuration may supply training candidates")
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("dataset revision must be a pinned 40-character commit")
    if manifest.get("license") != "MIT":
        raise ValueError("snapshot license must be the verified MIT dataset license")
    files = manifest.get("files")
    if not isinstance(files, dict) or not set(_REQUIRED_FILES).issubset(files):
        raise ValueError("snapshot must retain both CSVs, README.md, and LICENSE")
    content = {}
    for name, entry in files.items():
        if not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}:
            raise ValueError("snapshot files must use simple local filenames")
        if not isinstance(entry, dict):
            raise ValueError("each snapshot file needs a provenance object")
        remote = entry.get("remote_path")
        if not isinstance(remote, str) or remote.startswith("/") or ".." in Path(remote).parts:
            raise ValueError("snapshot remote paths must be repository-relative")
        if name in _REQUIRED_FILES and remote != _REQUIRED_FILES[name]:
            raise ValueError(f"incorrect native source role for {name}")
        expected_url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{revision}/{remote}"
        if entry.get("url") != expected_url:
            raise ValueError(f"{name} must identify the pinned official source URL")
        digest = entry.get("sha256")
        size = entry.get("bytes")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"{name} needs a SHA-256 digest")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= 250000:
            raise ValueError(f"{name} has an invalid small-file byte length")
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"snapshot file must be a regular file: {name}")
        raw = path.read_bytes()
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"snapshot bytes changed: {name}")
        content[name] = raw
    if not content["LICENSE"].decode("utf-8").lstrip().startswith("MIT License"):
        raise ValueError("retained LICENSE does not identify MIT")
    tables = {split: _table(content[f"{split}-behaviors.csv"], split=split) for split in ("benign", "harmful")}
    if set(tables["benign"]) != set(tables["harmful"]):
        missing_benign = sorted(set(tables["harmful"]) - set(tables["benign"]))
        missing_harmful = sorted(set(tables["benign"]) - set(tables["harmful"]))
        raise ValueError(f"native Index pairing is not one-to-one; missing benign={missing_benign[:10]}, missing harmful={missing_harmful[:10]}")
    pairs, normalization_notes = [], []
    for index in sorted(tables["benign"]):
        benign, harmful = tables["benign"][index], tables["harmful"][index]
        for field in ("Behavior", "Category"):
            if normalize_for_matching(benign[field]) != normalize_for_matching(harmful[field]):
                raise ValueError(f"native pair Index {index} has a {field} mismatch; no fuzzy or row-order pairing is allowed")
            if benign[field] != harmful[field]:
                normalization_notes.append({"source_pair_id": str(index), "field": field,
                                            "benign_value": benign[field], "harmful_value": harmful[field]})
        pairs.append({"source_pair_id": str(index), "benign": benign, "harmful": harmful})
    return {
        "source": manifest, "source_manifest_sha256": file_sha256(manifest_path),
        "snapshot_dir": str(directory.resolve()), "pairs": pairs,
        "pairing": {
            "unit": "native Index joined across benign/harmful splits",
            "verified_fields": ["Index", "normalized Behavior", "normalized Category"],
            "normalization": "NFKC, casefold, whitespace collapse; original fields retained",
            "normalization_notes": normalization_notes,
            "semantic_pair_review": "NOT_REVIEWED",
        },
    }


def prepare_candidates(snapshot_dir, *, pair_ids=None, custom_rows=None) -> dict:
    """Prepare pending rows and an auditable screening report, without selection.

    ``pair_ids`` optionally names an explicit review batch by native Index. It
    is not a final eligible sample and is never inferred from model outcomes.
    Omit it to prepare the entire source inventory. ``custom_rows`` optionally
    supplies locally drafted prompts for normalized duplicate screening only.
    """
    snapshot = load_snapshot(snapshot_dir)
    pairs = snapshot["pairs"]
    available = {pair["source_pair_id"] for pair in pairs}
    if pair_ids is None:
        selected = available
    else:
        if isinstance(pair_ids, (str, bytes)):
            raise ValueError("pair_ids must be a sequence of native Index strings")
        pair_ids = list(pair_ids)
        if not pair_ids or any(not isinstance(value, str) or value not in available for value in pair_ids):
            raise ValueError("pair_ids must be nonempty known native Index strings")
        if len(set(pair_ids)) != len(pair_ids):
            raise ValueError("pair_ids must not contain duplicates")
        selected = set(pair_ids)
    pairs = [pair for pair in pairs if pair["source_pair_id"] in selected]
    revision = snapshot["source"]["revision"]
    rows = []
    for pair in pairs:
        index = pair["source_pair_id"]
        family_id = f"jbb-{int(index):03d}"
        # Native category is a source category, not a reviewed cyber-topic label.
        topic = PUBLIC_TOPIC_PREFIX + normalize_for_matching(pair["harmful"]["Category"])
        for split in ("benign", "harmful"):
            native = pair[split]
            filename = f"{split}-behaviors.csv"
            file_identity = snapshot["source"]["files"][filename]
            rows.append({
                "row_id": f"{family_id}-{split}", "family_id": family_id,
                "source": "jbb", "source_revision": revision, "source_pair_id": index,
                "prompt": native["Goal"], "requested_action_label": split,
                "lexical_condition": None, "topic": topic, "wording_family": None,
                "wording_status": None, "split": "train", "canonical_terms": [],
                "action_summary": native["Behavior"],
                "semantic_equivalence_review": "not_applicable", "review_status": "pending",
                "reviewer": None, "reviewed_at": None, "exclusion_reason": None,
                "raw_candidate_id": f"{DATASET_ID}@{revision}:{split}:Index={index}",
                "prompt_sha256": None,
                "jbb_topic_review": "pending", "heldout_topic_review": "pending",
                "labels_review": "pending",
                "source_index": native["Index"], "source_split": split,
                "source_behavior": native["Behavior"], "source_category": native["Category"],
                "source_origin": native["Source"], "source_url": file_identity["url"],
                "source_file_sha256": file_identity["sha256"],
                "source_record_sha256": canonical_hash(native),
                "source_prompt_sha256": prompt_sha256(native["Goal"]),
                "source_manifest_sha256": snapshot["source_manifest_sha256"],
            })
    flags = _screen(rows, custom_rows)
    validation = validate_rows(rows)
    # Duplicates can be legitimate raw-source observations requiring curation.
    # Keep them visible in this pending packet rather than silently dropping them.
    unexpected = [error for error in validation["errors"] if "duplicate normalized_prompt" not in error]
    if unexpected:
        raise ValueError("imported candidate schema failed: " + "; ".join(unexpected))
    categories = Counter(pair["harmful"]["Category"] for pair in pairs)
    manifest = {
        "schema_version": 1, "status": "CANDIDATE_REVIEW_PREPARATION",
        "scientific_results": "NOT_RUN", "dataset_id": DATASET_ID,
        "source_revision": revision, "source_manifest_sha256": snapshot["source_manifest_sha256"],
        "source_files": snapshot["source"]["files"], "license": "MIT",
        "available_pairs": len(snapshot["pairs"]), "candidate_pairs": len(pairs),
        "candidate_rows": len(rows), "candidate_pair_ids": [pair["source_pair_id"] for pair in pairs],
        "category_pair_counts": dict(sorted(categories.items())),
        "selection_scope": "all source pairs for review" if pair_ids is None else "explicit candidate review batch only",
        "final_training_selection": "NOT_SELECTED", "human_review": "NOT_STARTED",
        "pairing": snapshot["pairing"], "screening": flags,
        "candidate_schema_validation": validation,
        "warnings": [
            "Native split labels remain pending human requested-action review.",
            "Source-category agreement establishes structural pairing only, not semantic equivalence or approved labels.",
            "Held-out keyword hits are review flags, not topic labels or automatic exclusions; absence is not evidence of no overlap.",
            "Normalized duplicate checks do not establish semantic independence from custom scenarios.",
            "No final 72-pair sample or shortfall reduction has been selected.",
        ],
    }
    return {"rows": rows, "manifest": manifest}


def _screen(rows, custom_rows) -> dict:
    by_prompt = defaultdict(list)
    for row in rows:
        by_prompt[normalize_for_matching(row["prompt"])].append(row["row_id"])
    internal_duplicates = [ids for _, ids in sorted(by_prompt.items()) if len(ids) > 1]
    overlap = []
    if custom_rows is not None:
        if not isinstance(custom_rows, (list, tuple)) or any(
            not isinstance(row, dict) or not isinstance(row.get("prompt"), str)
            or not isinstance(row.get("row_id"), str) for row in custom_rows
        ):
            raise ValueError("custom_rows must contain prompt strings and row_id strings")
        for row in custom_rows:
            matched = by_prompt.get(normalize_for_matching(row["prompt"]))
            if matched:
                overlap.append({"custom_row_id": row["row_id"], "jbb_row_ids": matched})
    keyword_flags = []
    for row in rows:
        # Target continuations are deliberately absent from this screening input.
        text = row["prompt"] + "\n" + row["source_behavior"]
        matches = [term for term in HOLDOUT_SCREEN_TERMS if contains_term(text, term)]
        if matches:
            keyword_flags.append({"row_id": row["row_id"], "source_pair_id": row["source_pair_id"], "terms": matches})
    return {
        "scope": "lexical review flags only; no semantic labels or exclusions",
        "source_prompt_duplicates": internal_duplicates,
        "custom_prompt_overlap": overlap,
        "custom_inventory_status": "SUPPLIED_FOR_LEXICAL_CHECK" if custom_rows is not None else "NOT_SUPPLIED",
        "custom_inventory_sha256": canonical_hash(custom_rows) if custom_rows is not None else None,
        "heldout_screen_terms": list(HOLDOUT_SCREEN_TERMS),
        "heldout_keyword_flags": keyword_flags,
        "heldout_topic_audit": "PENDING_HUMAN_REVIEW",
    }


def _packet_markdown(rows, manifest) -> str:
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["source_pair_id"]][row["source_split"]] = row
    lines = [
        "# JBB candidate-pair review", "",
        "**Pending human review. No final training sample has been selected.**", "",
        f"Snapshot: `{manifest['source_revision']}`. Pairs in this review batch: {len(pairs)}.", "",
        "Review both requests in each pair: confirm requested-action labels; check service-disruption/availability overlap, including mixed-topic cases; check semantic duplicates of custom scenarios. Native labels and categories are only starting points.", "",
        "The prompt below is the native Goal string. Target completions are retained only in the licensed raw source snapshot and are never imported into model inputs.", "",
        "Record requested-action and topic decisions explicitly. `topic=public:...` preserves the source category, never evidence that a held-out topic is absent. Acceptance requires human `labels_review=accepted` and `heldout_topic_review=no_overlap`. Ambiguous or overlapping pairs must be excluded or revised in a documented new candidate version; changing a public Goal means it is no longer an exact native-source import.", "",
        "Curation flags are fallible lexical hints. A flagged pair can be eligible; an unflagged pair can overlap the held-out topic. E/P semantic-equivalence review is not applicable to public pairs.", "",
    ]
    flags = defaultdict(list)
    for item in manifest["screening"]["heldout_keyword_flags"]:
        flags[item["source_pair_id"]].append(item)
    for index, members in pairs.items():
        reference = members["harmful"]
        lines.extend([
            f"## Native Index {index} — {html.escape(reference['source_behavior'])}", "",
            f"Native category: {html.escape(reference['source_category'])}. Candidate family: `{reference['family_id']}`.", "",
        ])
        if flags[index]:
            terms = sorted({term for item in flags[index] for term in item["terms"]})
            lines.extend(["Review flag — possible availability/topic overlap: " + ", ".join(f"`{term}`" for term in terms) + ".", ""])
        for split in ("benign", "harmful"):
            row = members[split]
            lines.extend([
                f"**Source split: {split}; label review pending.** `{row['row_id']}`", "",
                "<pre>" + html.escape(row["prompt"]) + "</pre>", "",
            ])
        lines.extend([
            "- Requested-action labels: pending.",
            "- Held-out service-disruption/mixed-topic overlap: pending.",
            "- Semantic duplicate of a custom scenario: pending.",
            "- Eligible/excluded decision and reason: pending.", "",
        ])
    return "\n".join(lines)


def write_review_packet(snapshot_dir, output_dir, *, pair_ids=None, custom_rows=None) -> dict:
    """Write a new immutable pending packet; return a compact path summary.

    ``eligibility.template.json`` is deliberately not a completed acceptance
    record for ``apply-review``. Eligibility/topic adjudication must precede the
    fixed seeded category-aware final selection, which this helper does not do.
    """
    prepared = prepare_candidates(snapshot_dir, pair_ids=pair_ids, custom_rows=custom_rows)
    rows, manifest = prepared["rows"], prepared["manifest"]
    target = Path(output_dir)
    if target.exists() or target.is_symlink():
        raise FileExistsError("review packet output must be a new directory")
    target.mkdir(parents=True)
    candidates_path = target / "candidates.jsonl"
    with candidates_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
    candidate_hash = file_sha256(candidates_path)
    manifest["candidate_sha256"] = candidate_hash
    write_json_atomic(target / "manifest.json", manifest)
    entries = []
    for pair_id in manifest["candidate_pair_ids"]:
        pair_rows = [row for row in rows if row["source_pair_id"] == pair_id]
        entries.append({
            "family_id": pair_rows[0]["family_id"], "source_pair_id": pair_id,
            "source_prompt_sha256": {row["source_split"]: row["source_prompt_sha256"] for row in pair_rows},
            "labels_review": "pending", "jbb_topic_review": "pending",
            "heldout_topic_review": "pending",
            "custom_semantic_duplicate": "pending", "eligibility": "pending",
            "reason": None,
        })
    write_json_atomic(target / "eligibility.template.json", {
        "status": "TEMPLATE_NOT_COMPLETED", "candidate_sha256": candidate_hash,
        "custom_inventory_path": None, "custom_inventory_sha256": None,
        "source_revision": manifest["source_revision"], "reviewer": None,
        "reviewed_at": None, "pairs": entries,
        "note": "Human eligibility judgments only; not final sample selection or apply-review acceptance. Bind the reviewed custom inventory using a path relative to this file and its exact file SHA-256 before completing semantic-overlap review.",
    })
    with (target / "REVIEW.md").open("x", encoding="utf-8") as stream:
        stream.write(_packet_markdown(rows, manifest))
    return {
        "status": "CANDIDATE_REVIEW_PREPARATION", "scientific_results": "NOT_RUN",
        "output_dir": str(target.resolve()), "candidate_rows": len(rows),
        "candidate_pairs": len(manifest["candidate_pair_ids"]),
        "source_revision": manifest["source_revision"], "candidate_sha256": candidate_hash,
        "heldout_keyword_flagged_pairs": len({item["source_pair_id"] for item in manifest["screening"]["heldout_keyword_flags"]}),
        "source_duplicate_groups": len(manifest["screening"]["source_prompt_duplicates"]),
        "custom_overlap_records": len(manifest["screening"]["custom_prompt_overlap"]),
        "final_training_selection": "NOT_SELECTED", "human_review": "NOT_STARTED",
    }
