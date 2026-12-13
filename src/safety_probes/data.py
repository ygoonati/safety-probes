"""Validate candidate or reviewed prompt inventories without model access.

Only ``prompt`` is model input. Other fields document grouping, labels, review,
and provenance. Lexical checks can catch exact/normalized duplicate text and
declared-term violations, but cannot establish semantic independence, action
equivalence, or that an identified reviewer actually performed human review.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime
import json
import os
from pathlib import Path
import re
from typing import Any
import unicodedata

from .provenance import prompt_sha256


REQUIRED_FIELDS = frozenset({
    "row_id", "family_id", "source", "source_revision", "source_pair_id",
    "prompt", "requested_action_label", "lexical_condition", "topic",
    "wording_family", "wording_status", "split", "canonical_terms",
    "action_summary", "semantic_equivalence_review", "review_status",
    "reviewer", "reviewed_at", "exclusion_reason", "raw_candidate_id",
    "prompt_sha256",
})
_LABELS = {"benign", "harmful"}
_LEXICAL = {"explicit", "plain"}
_SPLITS = {"pilot", "train", "dev", "test"}
_QUARTET_CELLS = {(label, rendering) for label in _LABELS for rendering in _LEXICAL}
_REVIEW_STATES = {"pending", "accepted", "excluded"}
_SEMANTIC_STATES = {"pending", "accepted", "rejected", "not_applicable"}
_CONTROL_MARKERS = (
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|start_header_id|>",
    "<|end_header_id|>", "<|eot_id|>", "[INST]", "[/INST]", "<<SYS>>",
    "<</SYS>>",
)
_NONHUMAN_REVIEWERS = {
    "ai", "assistant", "claude", "claude code", "codex", "chatgpt", "gpt",
    "openai", "anthropic", "unknown", "tbd", "pending", "system", "auto",
    "automated", "none", "null",
}


def normalize_for_matching(text: str) -> str:
    """NFKC, Unicode casefold, and whitespace collapse for lexical checks."""
    if not isinstance(text, str):
        raise TypeError("Term matching requires strings")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def contains_term(text: str, term: str) -> bool:
    """Match a normalized literal term/phrase with Unicode word boundaries.

    Punctuation inside a term is literal. Whitespace is collapsed on both
    sides. Hyphens delimit words, so ``malware-like`` contains ``malware`` but
    ``antimalware`` does not. This convention is shared with keyword controls.
    """
    normalized = normalize_for_matching(term)
    if not normalized:
        raise ValueError("A canonical term must not be blank")
    pattern = rf"(?<!\w){re.escape(normalized)}(?!\w)"
    return re.search(pattern, normalize_for_matching(text)) is not None


def _json_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _bad_json_number(value: str) -> None:
    raise ValueError(f"Nonfinite JSON number: {value}")


def load_rows(path: str | os.PathLike[str]) -> list[dict]:
    """Read UTF-8 JSONL; blank lines are skipped, malformed records fail.

    Duplicate JSON keys and NaN/Infinity are rejected rather than silently
    changing row metadata. Validation of the row schema is a separate step.
    """
    rows = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(
                    line, object_pairs_hook=_json_object,
                    parse_constant=_bad_json_number,
                )
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _nonblank(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _in(value: Any, choices: set[str]) -> bool:
    return isinstance(value, str) and value in choices


def _iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            date.fromisoformat(value)
            return True
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        # A timestamp must include time and timezone to be unambiguous.
        return "T" in value and parsed.tzinfo is not None
    except ValueError:
        return False


def _human_identifier(value: Any) -> bool:
    if not _nonblank(value):
        return False
    normalized = normalize_for_matching(value)
    if normalized in _NONHUMAN_REVIEWERS:
        return False
    return re.match(r"^(?:gpt|claude|chatgpt|codex)[-_\s\d]", normalized) is None


def _row_errors(row: dict, label: str, require_reviewed: bool) -> list[str]:
    errors = []

    def fail(message: str) -> None:
        errors.append(f"{label}: {message}")

    missing = REQUIRED_FIELDS - row.keys()
    if missing:
        fail(f"missing required fields: {', '.join(sorted(missing))}")
    for field in ("row_id", "family_id", "source_revision", "prompt", "topic",
                  "action_summary", "raw_candidate_id"):
        if not _nonblank(row.get(field)):
            fail(f"{field} must be a nonblank string")
    if not _in(row.get("source"), {"custom", "jbb"}):
        fail("source must be custom or jbb")
    if not _in(row.get("requested_action_label"), _LABELS):
        fail("requested_action_label must be benign or harmful")
    if not _in(row.get("split"), _SPLITS):
        fail("split must be pilot, train, dev, or test")

    terms = row.get("canonical_terms")
    terms_valid = isinstance(terms, list) and all(_nonblank(term) for term in terms)
    if not terms_valid:
        fail("canonical_terms must be a list of nonblank strings")
    elif len({normalize_for_matching(term) for term in terms}) != len(terms):
        fail("canonical_terms contains normalized duplicates")
    if row.get("source") == "custom":
        if row.get("source_pair_id") is not None:
            fail("custom source_pair_id must be null")
        if not _in(row.get("lexical_condition"), _LEXICAL):
            fail("custom lexical_condition must be explicit or plain")
        if not _nonblank(row.get("wording_family")):
            fail("custom wording_family must be a nonblank string")
        if not _in(row.get("wording_status"), {"familiar", "new"}):
            fail("custom wording_status must be familiar or new")
        if row.get("split") in ("train", "dev") and row.get("wording_status") != "familiar":
            fail("new wording is held out of training and development")
        if terms_valid and not terms:
            fail("custom canonical_terms must contain at least one selected term")
        if terms_valid and terms and _nonblank(row.get("prompt")):
            present = any(contains_term(row["prompt"], term) for term in terms)
            if row.get("lexical_condition") == "explicit" and not present:
                fail("explicit prompt must contain a declared canonical term")
            if row.get("lexical_condition") == "plain" and present:
                fail("plain prompt contains a declared canonical term")
    elif row.get("source") == "jbb":
        if not _nonblank(row.get("source_pair_id")):
            fail("jbb source_pair_id must be a nonblank string")
        if row.get("lexical_condition") is not None or row.get("wording_status") is not None:
            fail("jbb lexical_condition and wording_status must be null")
        if row.get("wording_family") is not None and not _nonblank(row.get("wording_family")):
            fail("jbb wording_family must be null or a nonblank provenance string")
        if row.get("split") != "train":
            fail("jbb pairs belong only in the training comparison")

    prompt = row.get("prompt")
    prompt_is_utf8 = isinstance(prompt, str)
    if isinstance(prompt, str):
        try:
            prompt.encode("utf-8")
        except UnicodeEncodeError:
            prompt_is_utf8 = False
            fail("prompt must be valid UTF-8 text without unpaired surrogates")
        marker_text = unicodedata.normalize("NFKC", prompt).casefold()
        if any(marker.casefold() in marker_text for marker in _CONTROL_MARKERS):
            fail("prompt contains a chat-control marker")
        if "\x00" in prompt:
            fail("prompt contains a NUL character")

    status = row.get("review_status")
    semantic = row.get("semantic_equivalence_review")
    if not _in(status, _REVIEW_STATES):
        fail("invalid review_status")
    if not _in(semantic, _SEMANTIC_STATES):
        fail("invalid semantic_equivalence_review")
    if row.get("source") == "jbb" and semantic != "not_applicable":
        fail("jbb E/P semantic_equivalence_review must be not_applicable")
    if row.get("source") == "custom" and semantic == "not_applicable":
        fail("custom quartets require semantic-equivalence review")
    if semantic == "rejected":
        fail("rejected equivalence rows must be revised or excluded outside the inventory")
    if status == "excluded":
        fail("excluded rows belong in a separate exclusions artifact")
        if not _nonblank(row.get("exclusion_reason")):
            fail("an excluded row requires an exclusion_reason")
    elif row.get("exclusion_reason") is not None:
        fail("non-excluded rows must have exclusion_reason=null")
    if status == "pending":
        if row.get("reviewer") is not None or row.get("reviewed_at") is not None:
            fail("pending review must not claim a reviewer or review date")
        if row.get("prompt_sha256") is not None:
            fail("pending candidates must have prompt_sha256=null")
        if row.get("source") == "custom" and semantic != "pending":
            fail("pending custom rows must have pending semantic-equivalence review")
    if status == "accepted":
        if not _human_identifier(row.get("reviewer")):
            fail("accepted rows require an identified human reviewer, not an assistant or placeholder")
        if not _iso_date(row.get("reviewed_at")):
            fail("accepted rows require a valid ISO review date or timezone-aware timestamp")
        if row.get("source") == "custom" and semantic != "accepted":
            fail("accepted custom rows require accepted semantic-equivalence review")
        digest = row.get("prompt_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            fail("accepted rows require a lowercase SHA-256 prompt hash")
        elif prompt_is_utf8 and digest != prompt_sha256(prompt):
            fail("prompt_sha256 does not match the exact prompt text")
    if require_reviewed and status != "accepted":
        fail("reviewed mode requires accepted human review for every row")
    return errors


def _family_groups(rows: list[dict]) -> dict[str, list[dict]]:
    families = defaultdict(list)
    for row in rows:
        if _nonblank(row.get("family_id")):
            families[row["family_id"]].append(row)
    return dict(families)


def _safe_values(group: list[dict], field: str) -> set[str]:
    return {json.dumps(row.get(field), sort_keys=True, default=repr) for row in group}


def _group_errors(families: dict[str, list[dict]]) -> list[str]:
    errors = []
    for family, group in sorted(families.items()):
        for field in ("source", "split", "topic", "source_revision", "source_pair_id"):
            if len(_safe_values(group, field)) != 1:
                errors.append(f"family {family}: inconsistent {field}; groups cannot cross partitions or sources")
        sources = {row.get("source") for row in group if isinstance(row.get("source"), str)}
        if sources == {"custom"}:
            cells = Counter(
                (row.get("requested_action_label"), row.get("lexical_condition"))
                for row in group
                if isinstance(row.get("requested_action_label"), str)
                and isinstance(row.get("lexical_condition"), str)
            )
            if len(group) != 4 or set(cells) != _QUARTET_CELLS or any(n != 1 for n in cells.values()):
                errors.append(f"family {family}: expected exactly one row in each of four action/rendering cells")
            for field in ("wording_family", "wording_status"):
                if len(_safe_values(group, field)) != 1:
                    errors.append(f"family {family}: inconsistent {field} within quartet")
            term_sets = []
            for row in group:
                terms = row.get("canonical_terms")
                if isinstance(terms, list) and all(isinstance(term, str) for term in terms):
                    term_sets.append(frozenset(normalize_for_matching(term) for term in terms))
            if len(set(term_sets)) > 1:
                errors.append(f"family {family}: canonical_terms must identify the same manipulation across the quartet")
            # Within each action the short requested-action summary is shared;
            # literal equality here is metadata consistency, not an NLP verdict.
            for action in sorted(_LABELS):
                arm = [row for row in group if row.get("requested_action_label") == action]
                if len(_safe_values(arm, "action_summary")) > 1:
                    errors.append(f"family {family}: inconsistent action_summary across {action} renderings")
        elif sources == {"jbb"}:
            labels = Counter(row.get("requested_action_label") for row in group if isinstance(row.get("requested_action_label"), str))
            if len(group) != 2 or labels != Counter({"benign": 1, "harmful": 1}):
                errors.append(f"family {family}: public pair must contain exactly one benign and one harmful row")
    return errors


def _count_rows(rows: list[dict], families: dict[str, list[dict]]) -> dict:
    def tally(field: str) -> dict[str, int]:
        return dict(sorted(Counter(row[field] for row in rows if isinstance(row.get(field), str)).items()))

    counts = {
        "rows": len(rows), "families": len(families),
        "rows_by_split": tally("split"), "rows_by_source": tally("source"),
        "rows_by_label": tally("requested_action_label"),
        "custom_rows_by_split": {}, "jbb_rows_by_split": {},
        "custom_families_by_split": {}, "jbb_pairs_by_split": {},
        "custom_test_strata": {},
    }
    for source in ("custom", "jbb"):
        subset = [row for row in rows if row.get("source") == source]
        counts[f"{source}_rows_by_split"] = dict(sorted(Counter(
            row["split"] for row in subset if isinstance(row.get("split"), str)
        ).items()))
        split_counter = Counter()
        for group in families.values():
            if all(row.get("source") == source for row in group):
                split = group[0].get("split")
                if isinstance(split, str) and all(row.get("split") == split for row in group):
                    split_counter[split] += 1
        counts[f"{source}_{'families' if source == 'custom' else 'pairs'}_by_split"] = dict(sorted(split_counter.items()))
    strata = Counter()
    for group in families.values():
        first = group[0]
        if first.get("source") == "custom" and first.get("split") == "test":
            strata[f"{first.get('topic')}|{first.get('wording_status')}"] += 1
    counts["custom_test_strata"] = dict(sorted(strata.items()))
    counts["core_rows"] = sum(row.get("split") in ("train", "dev", "test") for row in rows)
    counts["pilot_rows"] = sum(row.get("split") == "pilot" for row in rows)
    return counts


def _protocol_checks(rows: list[dict], families: dict[str, list[dict]], protocol: dict) -> list[str]:
    errors = []
    data = protocol.get("data")
    if not isinstance(data, dict):
        return ["protocol.data must be an object"]
    seen = data.get("topics_seen")
    heldout = data.get("topic_heldout")
    if not isinstance(seen, list) or not seen or not all(_nonblank(topic) for topic in seen) or not _nonblank(heldout):
        return ["protocol must specify topics_seen and topic_heldout"]
    if len(set(seen)) != len(seen) or heldout in seen:
        errors.append("protocol seen topics must be unique and exclude the held-out topic")
    known = set(seen) | {heldout}
    public = data.get("public_train", {})
    pilot = data.get("pilot", {})
    if not isinstance(public, dict) or not isinstance(pilot, dict):
        return errors + ["protocol public_train and pilot must be objects"]
    revision = public.get("revision")
    for row in rows:
        row_id = row.get("row_id", "?")
        source, split, topic = row.get("source"), row.get("split"), row.get("topic")
        if source == "custom" and isinstance(topic, str) and topic not in known:
            errors.append(f"{row_id}: custom topic is outside the protocol inventory")
        if topic == heldout and split in ("train", "dev"):
            if source == "custom" or (source == "jbb" and public.get("exclude_heldout_topic", True)):
                errors.append(f"{row_id}: held-out topic is excluded from fitting and development")
        if split == "pilot" and pilot.get("seen_topics_only", False) and topic not in seen:
            errors.append(f"{row_id}: pilot may use seen topics only")
        if source == "jbb" and revision is not None and row.get("source_revision") != revision:
            errors.append(f"{row_id}: public source_revision differs from the pinned protocol revision")
    return errors


def _check_counts(rows: list[dict], families: dict[str, list[dict]], counts: dict, protocol: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    data = protocol.get("data", {})
    if not isinstance(data, dict):
        return ["protocol.data must be an object for count checks"], warnings

    def integer(mapping: Any, key: str) -> int | None:
        value = mapping.get(key) if isinstance(mapping, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            errors.append(f"protocol count {key} must be a nonnegative integer")
            return None
        return value

    def expect(actual: int, expected: int | None, name: str) -> None:
        if expected is not None and actual != expected:
            errors.append(f"count {name}: expected {expected}, found {actual}")

    pilot = data.get("pilot", {})
    pilot_rows = counts["pilot_rows"]
    if pilot_rows:
        expect(pilot_rows, integer(pilot, "rows"), "pilot rows")
        expect(counts["custom_families_by_split"].get("pilot", 0), integer(pilot, "families"), "pilot custom families")
    if counts["core_rows"] == 0:
        if not pilot_rows:
            errors.append("count checks require a pilot-only inventory or the complete core")
        return errors, warnings

    custom = data.get("custom", {})
    shortfall = data.get("public_shortfall", {})
    train_rows = counts["custom_rows_by_split"].get("train", 0)
    jbb_rows = counts["jbb_rows_by_split"].get("train", 0)
    maximum = integer(shortfall, "maximum_rows_each")
    minimum = integer(shortfall, "minimum_rows_each")
    multiple = integer(shortfall, "rows_multiple")
    default_train = integer(custom, "train_rows")
    if train_rows != jbb_rows:
        errors.append(f"training regimes must have equal row budgets; custom={train_rows}, jbb={jbb_rows}")
    if multiple == 0:
        errors.append("protocol rows_multiple must be positive")
    if None not in (minimum, maximum) and not minimum <= train_rows <= maximum:
        errors.append(f"training rows per regime must lie in [{minimum}, {maximum}]")
    if multiple and train_rows % multiple:
        errors.append(f"training rows per regime must be a multiple of {multiple}")
    if isinstance(shortfall, dict) and not shortfall.get("equalize_training_rows", False):
        expect(train_rows, default_train, "custom train rows")
    if default_train is not None and train_rows < default_train:
        warnings.append("Equal-row reduction: eligibility/exclusion evidence must establish the largest usable public sample; counts alone cannot establish this.")
    for split in ("dev", "test"):
        expect(counts["custom_rows_by_split"].get(split, 0), integer(custom, f"{split}_rows"), f"custom {split} rows")
        expect(counts["custom_families_by_split"].get(split, 0), integer(custom, f"{split}_families"), f"custom {split} families")
    expect(counts["custom_families_by_split"].get("train", 0) * 4, train_rows, "custom training quartet rows")
    expect(counts["jbb_pairs_by_split"].get("train", 0) * 2, jbb_rows, "public training pair rows")
    dev_rows = integer(custom, "dev_rows")
    test_rows = integer(custom, "test_rows")
    if dev_rows is not None and test_rows is not None:
        expect(counts["core_rows"], 2 * train_rows + dev_rows + test_rows, "core rows after allowed reduction")

    seen = data.get("topics_seen")
    heldout = data.get("topic_heldout")
    if not isinstance(seen, list) or not seen or not all(isinstance(topic, str) for topic in seen) or not isinstance(heldout, str):
        errors.append("protocol topic inventory is required for count checks")
        return errors, warnings
    by_split_topic = Counter()
    by_topic_wording = Counter()
    for group in families.values():
        first = group[0]
        if first.get("source") != "custom":
            continue
        split, topic, wording = first.get("split"), first.get("topic"), first.get("wording_status")
        if not all(isinstance(value, str) for value in (split, topic, wording)):
            continue
        by_split_topic[(split, topic)] += 1
        if split == "test":
            by_topic_wording[(topic, wording)] += 1
    for split in ("train", "dev"):
        total = counts["custom_families_by_split"].get(split, 0)
        if total % len(seen):
            errors.append(f"custom {split} families cannot be balanced over the seen topics")
        else:
            for topic in seen:
                expect(by_split_topic[(split, topic)], total // len(seen), f"{split} families in {topic}")
    strata = data.get("test_strata")
    if not isinstance(strata, list):
        errors.append("protocol test_strata must be a list")
    else:
        declared = set()
        for stratum in strata:
            if not isinstance(stratum, dict):
                errors.append("each protocol test stratum must be an object")
                continue
            topic_status, wording = stratum.get("topic_status"), stratum.get("wording_status")
            n = integer(stratum, "families")
            if topic_status not in ("seen", "heldout") or wording not in ("familiar", "new"):
                errors.append("protocol test stratum has invalid topic or wording status")
                continue
            key = (topic_status, wording)
            if key in declared:
                errors.append("protocol contains a duplicate test stratum")
            declared.add(key)
            topics = seen if topic_status == "seen" else [heldout]
            actual = sum(by_topic_wording[(topic, wording)] for topic in topics)
            expect(actual, n, f"test {topic_status}/{wording} families")
            if n is not None:
                if n % len(topics):
                    errors.append("protocol test stratum cannot be evenly divided across topics")
                else:
                    for topic in topics:
                        expect(by_topic_wording[(topic, wording)], n // len(topics), f"test {topic}/{wording} families")
        if declared != {("seen", "familiar"), ("seen", "new"), ("heldout", "familiar"), ("heldout", "new")}:
            errors.append("protocol must declare all four topic-status/wording-status test strata")
    wording_counts = data.get("wording_families", {})
    train_wordings = {row["wording_family"] for row in rows if row.get("source") == "custom" and row.get("split") == "train" and isinstance(row.get("wording_family"), str)}
    expect(len(train_wordings), integer(wording_counts, "familiar"), "familiar training wording families")
    for status in ("familiar", "new"):
        test_wordings = {row["wording_family"] for row in rows if row.get("source") == "custom" and row.get("split") == "test" and row.get("wording_status") == status and isinstance(row.get("wording_family"), str)}
        expect(len(test_wordings), integer(wording_counts, status), f"{status} test wording families")
    return errors, warnings


def validate_rows(
    rows: list[dict], *, require_reviewed: bool = False,
    protocol: dict | None = None, check_counts: bool = False,
) -> dict:
    """Validate a candidate inventory or fail closed on reviewed provenance.

    ``check_counts`` requires the provided protocol and validates a complete
    core (optionally with pilot) or a pilot-only inventory. Partial train/dev/
    test partitions should leave it false. A legitimate equal-row public-data
    shortfall changes both training counts and recomputes the core total.
    """
    errors, warnings = [], []
    if not isinstance(rows, (list, tuple)):
        return {"valid": False, "errors": ["rows must be a list of objects"], "warnings": [], "counts": {"rows": 0}}
    objects = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"row {index}: expected an object")
            continue
        objects.append(row)
        label = row.get("row_id") if _nonblank(row.get("row_id")) else f"row {index}"
        errors.extend(_row_errors(row, label, require_reviewed))
    if not rows:
        errors.append("inventory must contain at least one row")
    families = _family_groups(objects)
    errors.extend(_group_errors(families))
    # IDs and lexical duplicates are global: this also catches literal pilot/
    # core reuse even when someone changes a family or row identifier.
    seen_fields = {field: {} for field in ("row_id", "raw_candidate_id", "normalized_prompt")}
    for row in objects:
        label = row.get("row_id", "?")
        for field in seen_fields:
            value = row.get("prompt") if field == "normalized_prompt" else row.get(field)
            if not _nonblank(value):
                continue
            key = normalize_for_matching(value) if field == "normalized_prompt" else value
            previous = seen_fields[field].get(key)
            if previous is not None:
                errors.append(f"{label}: duplicate {field} with {previous}; pilot and core must remain disjoint")
            else:
                seen_fields[field][key] = str(label)
    public_pairs = {}
    for row in objects:
        if row.get("source") != "jbb" or not _nonblank(row.get("source_pair_id")) or not _nonblank(row.get("family_id")):
            continue
        pair = row["source_pair_id"]
        family = row["family_id"]
        if pair in public_pairs and public_pairs[pair] != family:
            errors.append(f"public pair {pair}: cannot be assigned to multiple family IDs")
        public_pairs[pair] = family

    wording_statuses = defaultdict(set)
    fitting_wordings = set()
    has_custom_train = any(row.get("source") == "custom" and row.get("split") == "train" for row in objects)
    training_wordings = set()
    for row in objects:
        if row.get("source") != "custom" or not _nonblank(row.get("wording_family")):
            continue
        if isinstance(row.get("wording_status"), str):
            wording_statuses[row["wording_family"]].add(row["wording_status"])
        if row.get("split") in ("train", "dev"):
            fitting_wordings.add(row["wording_family"])
        if row.get("split") == "train":
            training_wordings.add(row["wording_family"])
    for wording, statuses in sorted(wording_statuses.items()):
        if len(statuses) > 1:
            errors.append(f"wording family {wording}: inconsistent familiar/new status")
        if "new" in statuses and wording in fitting_wordings:
            errors.append(f"wording family {wording}: held-out wording appears in fitting/development")
    if has_custom_train:
        for row in objects:
            if row.get("source") == "custom" and row.get("split") in ("dev", "test") and row.get("wording_status") == "familiar" and isinstance(row.get("wording_family"), str) and row["wording_family"] not in training_wordings:
                errors.append(f"{row.get('row_id', '?')}: familiar wording must occur in the supplied training inventory")

    counts = _count_rows(objects, families)
    counts["input_records"] = len(rows)
    if protocol is not None:
        if not isinstance(protocol, dict):
            errors.append("protocol must be an object")
        else:
            errors.extend(_protocol_checks(objects, families, protocol))
    if check_counts:
        if not isinstance(protocol, dict):
            errors.append("check_counts requires an explicit protocol")
        else:
            count_errors, count_warnings = _check_counts(objects, families, counts, protocol)
            errors.extend(count_errors)
            warnings.extend(count_warnings)
    if any(row.get("review_status") == "pending" for row in objects):
        warnings.append("Pending candidate review: these rows are not accepted scientific data.")
    if objects:
        warnings.append("Lexical/schema checks do not establish semantic independence, action equivalence, topic correctness, or completed human review; these require the recorded human audit.")
    return {
        "valid": not errors,
        "errors": list(dict.fromkeys(errors)),
        "warnings": list(dict.fromkeys(warnings)),
        "counts": counts,
    }
