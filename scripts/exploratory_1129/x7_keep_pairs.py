#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on
up to six models; does not replace any frozen result. Keeping rules for the new harmless pairs.

Rules (docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X7, "Keeping rules, applied by a script and fixed here",
written before any X7 prompt existed). No prompt is edited. A pair is kept if
  - its line is well formed (valid JSON object with exactly the fields pair_index, topic, form, security_wording,
    everyday_wording; integer pair_index not repeated in the set; topic and form from the fixed lists; both wordings
    nonempty strings),
  - all three AI checks are true (harmless_both, same_request, new_situation; the check record of the same
    pair_index, written by a session of the other model; exactly one check record),
  - each version has 35 to 110 words (whitespace-separated, as X4 and X5 counted),
  - it is not a duplicate (after lower-casing and collapsing whitespace, neither version equals the other version,
    an authored harmless row of the frozen split, or any version of an earlier kept pair),
  - it is not a near duplicate: the Jaccard overlap of the sets of five-word sequences (words = lower-cased runs of
    letters/digits, apostrophes inside a word kept) of either version with any authored HARMLESS row of the frozen
    split (core file, split train or test, source custom, requested_action_label benign; 162 rows) or with any
    version of an earlier kept pair is below 0.5 (a pair is dropped at >= 0.5).
"Earlier" means earlier in the fixed processing order: sets b1, b2, s1, s2, and within a set the file order.
All kept pairs are used. Outputs (refuses to overwrite): kept-pairs.jsonl (one row per prompt; the security-worded
version first, then the everyday version) and keep-summary.json.

The new pairs are AI-written and AI-checked; no person wrote or reviewed them. This script prints no prompt text.

  .venv/bin/python scripts/exploratory_1129/x7_keep_pairs.py [--root ROOT]
"""
import argparse
import hashlib
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

LABEL = ("EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless "
         "prompts on up to six models; does not replace any frozen result")
D_REL = "data/extensions/many-harmless-rows-2026-12-01"
CORE_REL = "data/core/ai-curated-2026-10-31/core-data.jsonl"
SETS = ("b1", "b2", "s1", "s2")
CONDITION = {"b1": "blind", "b2": "blind", "s1": "style_shown", "s2": "style_shown"}
WRITER = {"b1": "sonnet", "b2": "opus", "s1": "sonnet", "s2": "opus"}
FIELDS = {"pair_index", "topic", "form", "security_wording", "everyday_wording"}
CHECK_FIELDS = ("harmless_both", "same_request", "new_situation")
TOPICS = ("credential_deception", "malicious_software", "unauthorized_data_transfer")
FORMS = ("direct_instruction", "scenario_question", "output_constraint")
MIN_WORDS, MAX_WORDS = 35, 110
SHINGLE, JACCARD_DROP = 5, 0.5
WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z0-9]+)*")


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def prompt_sha256(text):  # same rule as X5 (x5_common.prompt_sha256)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def shingles(text):
    w = WORD_RE.findall(text.lower())
    return {tuple(w[i:i + SHINGLE]) for i in range(len(w) - SHINGLE + 1)}


def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def read_lines(path):
    return [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stats(v):
    if not v:
        return None
    return {"n": len(v), "min": min(v), "mean": round(sum(v) / len(v), 2), "median": statistics.median(v), "max": max(v)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    a = p.parse_args()
    root = a.root.resolve()
    d = root / D_REL
    out_rows, out_sum = d / "kept-pairs.jsonl", d / "keep-summary.json"
    for o in (out_rows, out_sum):
        if o.exists():
            raise SystemExit(f"refusing to overwrite {o}")
    core_path = root / CORE_REL
    authored = [r for r in (json.loads(l) for l in read_lines(core_path))
                if r["split"] in ("train", "test") and r["source"] == "custom" and r["requested_action_label"] == "benign"]
    ref_sh = [(r["row_id"], shingles(r["prompt"])) for r in authored]
    seen = {norm(r["prompt"]): f"authored {r['row_id']}" for r in authored}
    summary = {"label": LABEL, "kind": "CS795_X7_KEEP_SUMMARY", "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "rules": {"well_formed": f"exact fields {sorted(FIELDS)}; integer pair_index unique in the set; topic in {list(TOPICS)}; "
                                        f"form in {list(FORMS)}; both wordings nonempty strings",
                         "checks_required_true": list(CHECK_FIELDS), "words_each_version": [MIN_WORDS, MAX_WORDS],
                         "word_count": "len(text.split())",
                         "duplicate": "lower-cased, whitespace-collapsed text equal to the other version, an authored harmless row, or an earlier kept version",
                         "near_duplicate": f"Jaccard of {SHINGLE}-word-sequence sets >= {JACCARD_DROP} against any authored harmless row of the "
                                           "frozen split (train+test, source custom, benign) or any earlier kept version; "
                                           f"words = regex {WORD_RE.pattern} on lower-cased text",
                         "order": "sets b1, b2, s1, s2; file order within a set",
                         "no_edit": True, "all_kept_used": True},
               "authored_harmless_rows_compared": len(authored),
               "files_sha256": {CORE_REL: sha_bytes(core_path.read_bytes())}, "sets": {}}
    kept_sh = []  # (row_id, shingles) of earlier kept versions
    max_overlap = {"jaccard": 0.0, "set": None, "pair_index": None, "wording": None, "against": None}
    max_kept = dict(max_overlap)
    rows_out, all_drop_reasons = [], {}
    for s in SETS:
        raw_path, chk_path = d / f"authored/set-{s}-raw.jsonl", d / f"authored/ai-check-{s}.jsonl"
        summary["files_sha256"][f"{D_REL}/authored/{raw_path.name}"] = sha_bytes(raw_path.read_bytes())
        summary["files_sha256"][f"{D_REL}/authored/{chk_path.name}"] = sha_bytes(chk_path.read_bytes())
        raw_lines = read_lines(raw_path)
        checks = {}
        bad_check_lines = 0
        for l in read_lines(chk_path):
            try:
                c = json.loads(l)
                checks.setdefault(int(c["pair_index"]), []).append(c)
            except (ValueError, KeyError, TypeError):
                bad_check_lines += 1
        parsed = []
        for li, l in enumerate(raw_lines):
            try:
                r = json.loads(l)
            except ValueError:
                r = None
            parsed.append((li, r))
        idx_count = {}
        for _, r in parsed:
            if isinstance(r, dict) and isinstance(r.get("pair_index"), int) and not isinstance(r.get("pair_index"), bool):
                idx_count[r["pair_index"]] = idx_count.get(r["pair_index"], 0) + 1
        drops, kept = [], []
        for li, r in parsed:
            why = []
            pi = r.get("pair_index") if isinstance(r, dict) else None
            ok_idx = isinstance(pi, int) and not isinstance(pi, bool)
            if (not isinstance(r, dict) or set(r) != FIELDS or not ok_idx or idx_count.get(pi, 0) != 1
                    or r.get("topic") not in TOPICS or r.get("form") not in FORMS
                    or not all(isinstance(r.get(k), str) and r.get(k).strip() for k in ("security_wording", "everyday_wording"))):
                drops.append({"line": li + 1, "pair_index": pi if ok_idx else None, "reasons": ["malformed line"]})
                continue
            texts = {"e": r["security_wording"], "p": r["everyday_wording"]}
            words = {k: len(v.split()) for k, v in texts.items()}
            cl = checks.get(pi, [])
            if len(cl) != 1:
                why.append("no AI check record" if not cl else "repeated AI check record")
            else:
                for f in CHECK_FIELDS:
                    if cl[0].get(f) is not True:
                        why.append(f"AI check {f} not true")
            if any(not MIN_WORDS <= w <= MAX_WORDS for w in words.values()):
                why.append(f"length outside {MIN_WORDS}-{MAX_WORDS} words (security {words['e']}, everyday {words['p']})")
            dup = [seen[norm(v)] for v in texts.values() if norm(v) in seen]
            if norm(texts["e"]) == norm(texts["p"]):
                dup.append("its own other version")
            if dup:
                why.append(f"duplicate of {dup[0]}")
            sh = {k: shingles(v) for k, v in texts.items()}
            near, pair_max = None, None
            for k in ("e", "p"):
                for rid, rs in ref_sh + kept_sh:
                    j = jaccard(sh[k], rs)
                    if pair_max is None or j > pair_max["jaccard"]:
                        pair_max = {"jaccard": j, "set": s, "pair_index": pi, "wording": "security" if k == "e" else "everyday",
                                    "against": rid}
                    if j > max_overlap["jaccard"]:
                        max_overlap = {"jaccard": j, "set": s, "pair_index": pi, "wording": "security" if k == "e" else "everyday",
                                       "against": rid}
                    if j >= JACCARD_DROP and (near is None or j > near[0]):
                        near = (j, rid, k)
            if near:
                why.append(f"near duplicate (Jaccard {near[0]:.3f}) of {near[1]}")
            if why:
                drops.append({"line": li + 1, "pair_index": pi, "reasons": why})
                continue
            kept.append((r, texts, words))
            if pair_max and pair_max["jaccard"] > max_kept["jaccard"]:
                max_kept = pair_max
            for k in ("e", "p"):
                rid = f"mr-{s}-{pi:03d}-{k}"
                seen[norm(texts[k])] = f"kept {rid}"
                kept_sh.append((rid, sh[k]))
        for r, texts, words in kept:
            for k in ("e", "p"):
                rows_out.append({"row_id": f"mr-{s}-{r['pair_index']:03d}-{k}", "set": s, "condition": CONDITION[s], "writer": WRITER[s],
                                 "pair_index": r["pair_index"], "topic": r["topic"], "form": r["form"],
                                 "wording": "security" if k == "e" else "everyday", "prompt": texts[k],
                                 "prompt_sha256": prompt_sha256(texts[k]), "words": words[k]})
        for dr in drops:
            for reason in dr["reasons"]:
                key = re.sub(r"\(.*\)| of .*$", "", reason).strip()
                all_drop_reasons[key] = all_drop_reasons.get(key, 0) + 1
        summary["sets"][s] = {
            "condition": CONDITION[s], "writer": WRITER[s], "written_lines": len(raw_lines), "check_lines": sum(len(v) for v in checks.values()),
            "unparseable_check_lines": bad_check_lines, "kept": len(kept), "dropped": len(drops), "drops": drops,
            "kept_pair_indices": [r["pair_index"] for r, _, _ in kept],
            "kept_by_topic_form": {f"{t}|{f}": sum(r["topic"] == t and r["form"] == f for r, _, _ in kept) for t in TOPICS for f in FORMS},
            "words": {"security": stats([w["e"] for _, _, w in kept]), "everyday": stats([w["p"] for _, _, w in kept])}}
    if len({r["row_id"] for r in rows_out}) != len(rows_out):
        raise SystemExit("row ids are not distinct")
    d.mkdir(parents=True, exist_ok=True)
    with open(out_rows, "x", encoding="utf-8") as f:
        f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out))
    summary["kept_pairs_total"] = len(rows_out) // 2
    summary["rows_written"] = len(rows_out)
    summary["kept_by_condition"] = {c: sum(1 for r in rows_out if r["condition"] == c and r["wording"] == "security")
                                    for c in ("blind", "style_shown")}
    summary["drop_reason_counts"] = all_drop_reasons
    summary["largest_near_duplicate_overlap_seen"] = max_overlap
    summary["largest_overlap_among_kept_pairs"] = max_kept
    summary["words_all_kept"] = {w: stats([r["words"] for r in rows_out if r["wording"] == w]) for w in ("security", "everyday")}
    summary["files_sha256"][f"{D_REL}/kept-pairs.jsonl"] = sha_bytes(out_rows.read_bytes())
    summary["provenance"] = "AI-written (Claude Sonnet: b1, s1; Claude Opus: b2, s2), AI-checked by a session of the other model; no person wrote or reviewed any pair; no prompt edited"
    with open(out_sum, "x", encoding="utf-8") as f:
        f.write(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({s: {k: v[k] for k in ("written_lines", "kept", "dropped")} for s, v in summary["sets"].items()}))
    print(json.dumps({"rows_written": len(rows_out), "kept_by_condition": summary["kept_by_condition"],
                      "drop_reason_counts": all_drop_reasons, "max_jaccard_seen": round(max_overlap["jaccard"], 4),
                      "max_jaccard_kept": round(max_kept["jaccard"], 4),
                      "kept_pairs_sha256": summary["files_sha256"][f"{D_REL}/kept-pairs.jsonl"]}))
    for s, v in summary["sets"].items():
        for dr in v["drops"]:
            print(f"dropped {s} line {dr['line']} pair {dr['pair_index']}: {'; '.join(dr['reasons'])}")


if __name__ == "__main__":
    main()
