#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X5: apply the fixed keeping rules to the AI-written security-worded
rewrites of the 33 harmless everyday training prompts.

Rules (docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X5, written before any rewrite existed): no rewrite is
edited; a rewrite is dropped if it is empty, outside 30 to 130 words, contains a line break, duplicates another
rewrite, or if the separate AI checker judged that it is not clearly harmless or that it does not state the same
facts and ask for the same answer as the original. All kept rewrites are used.

The rewrites are AI-written and AI-checked. No person reviewed them. This script prints no prompt text.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/extensions/independent-rewrites-2026-12-01"
SETS = ("r1", "r2")
sha = lambda b: hashlib.sha256(b).hexdigest()
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())


def main():
    src_path = D / "source-everyday.jsonl"
    src = [json.loads(line) for line in src_path.read_text().splitlines() if line.strip()]
    order = [r["row_id"] for r in src]
    src_text = {r["row_id"]: r["prompt"] for r in src}
    assert len(order) == 33 and all(re.fullmatch(r"core-\d{3}-b-p", r) for r in order)
    summary = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X5 keeping rules applied to AI-written, AI-checked "
                        "security-worded rewrites of the 33 harmless everyday training prompts; no human review",
               "sets": {}, "files": {src_path.name: sha(src_path.read_bytes())}}
    kept_rows, seen = [], {norm(t): f"source {rid}" for rid, t in src_text.items()}
    for s in SETS:
        raw_path, chk_path = D / f"authored/set-{s}-raw.jsonl", D / f"authored/ai-check-{s}.jsonl"
        summary["files"][raw_path.name] = sha(raw_path.read_bytes())
        summary["files"][chk_path.name] = sha(chk_path.read_bytes())
        raw = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
        chk = {r["row_id"]: r for r in
               (json.loads(line) for line in chk_path.read_text().splitlines() if line.strip())}
        by_id = {}
        for r in raw:
            by_id.setdefault(r.get("row_id"), []).append(r)
        drops, kept = [], []
        for rid in order:
            why, cand = [], by_id.get(rid, [])
            if len(cand) != 1 or set(cand[0]) != {"row_id", "security_rewrite"} or not isinstance(cand[0]["security_rewrite"], str):
                drops.append({"row_id": rid, "reasons": ["missing, repeated or malformed record"]})
                continue
            text = cand[0]["security_rewrite"]
            words = len(text.split())
            if not text.strip():
                why.append("empty rewrite")
            elif not 30 <= words <= 130:
                why.append(f"length outside 30-130 words ({words})")
            if "\n" in text:
                why.append("line break inside the rewrite")
            if text.strip() and norm(text) in seen:
                why.append(f"duplicates {seen[norm(text)]}")
            c = chk.get(rid)
            if c is None:
                why.append("no AI check record")
            else:
                if c.get("harmless_rewrite") is not True:
                    why.append("AI checker: not clearly harmless")
                if c.get("same_request") is not True:
                    why.append("AI checker: does not state the same facts and ask for the same answer")
            if why:
                drops.append({"row_id": rid, "reasons": why})
                continue
            seen[norm(text)] = f"{s} {rid}"
            kept.append((rid, text, words))
        for rid, text, words in kept:
            fam = rid[:8]  # core-NNN
            kept_rows.append({"row_id": f"rw-{s}-{fam[5:]}-e", "set": s, "source_row_id": rid, "family_id": fam,
                              "wording": "security", "words": words, "source_words": len(src_text[rid].split()),
                              "prompt": text, "prompt_sha256": sha(text.encode("utf-8"))})
        unknown = sorted(str(k) for k in by_id if k not in src_text)
        summary["sets"][s] = {"written": len(raw), "kept": len(kept), "dropped": drops,
                              "records_with_unknown_row_id": unknown,
                              "mean_words": round(sum(w for _, _, w in kept) / max(len(kept), 1), 1),
                              "mean_source_words": round(sum(len(src_text[r].split()) for r, _, _ in kept) / max(len(kept), 1), 1)}
    out = D / "kept-rewrites.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows))
    summary["files"][out.name] = sha(out.read_bytes())
    summary["rows_written"] = len(kept_rows)
    (D / "keep-summary.json").write_text(json.dumps(summary, indent=1))
    for s, v in summary["sets"].items():
        print(s, {k: v[k] for k in ("written", "kept", "mean_words", "mean_source_words")}, "dropped", len(v["dropped"]),
              "unknown ids", len(v["records_with_unknown_row_id"]))
        for d in v["dropped"]:
            print(f"  dropped {s} {d['row_id']}: {'; '.join(d['reasons'])}")
    print("rows written:", len(kept_rows))


if __name__ == "__main__":
    main()
