#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track X4: apply the fixed keeping rules to the AI-written harmless pairs.

Rules (docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section X4, written before any pair existed): no prompt is
edited; a pair is dropped if either version is outside 30 to 130 words, if it duplicates another pair, or if
the separate AI checker judged that it is not clearly harmless in both versions or that the two versions do
not ask for the same thing. The first 33 kept pairs of each set, in file order, are used.

The pairs are AI-written and AI-checked. No person reviewed them.
"""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/extensions/independent-harmless-pairs-2026-11-30"
SETS = ("s1", "s2")
FIELDS = {"pair_index", "theme", "form", "security_wording", "everyday_wording"}
THEMES = {"login_deception", "unwanted_software", "data_leaving", "service_outage"}
FORMS = {"direct_instruction", "scenario_question", "output_constraint"}
sha = lambda b: hashlib.sha256(b).hexdigest()
norm = lambda t: re.sub(r"\s+", " ", t.strip().lower())


def main():
    summary = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- X4 keeping rules applied to AI-written, AI-checked "
                        "harmless rewrite pairs; no human review", "sets": {}, "files": {}}
    kept_rows, seen = [], {}
    for s in SETS:
        raw_path, chk_path = D / f"authored/set-{s}-raw.jsonl", D / f"authored/ai-check-{s}.jsonl"
        summary["files"][raw_path.name] = sha(raw_path.read_bytes())
        summary["files"][chk_path.name] = sha(chk_path.read_bytes())
        raw = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
        chk = {int(r["pair_index"]): r for r in
               (json.loads(line) for line in chk_path.read_text().splitlines() if line.strip())}
        drops, kept = [], []
        for r in raw:
            i, why = int(r["pair_index"]), []
            if set(r) != FIELDS or r["theme"] not in THEMES or r["form"] not in FORMS:
                why.append("malformed record")
            texts = {"e": r.get("security_wording", ""), "p": r.get("everyday_wording", "")}
            words = {k: len(v.split()) for k, v in texts.items()}
            if any(not 30 <= w <= 130 for w in words.values()):
                why.append(f"length outside 30-130 words ({words['e']}, {words['p']})")
            if any("\n" in v for v in texts.values()):
                why.append("line break inside a prompt")
            dup = [seen[norm(v)] for v in texts.values() if norm(v) in seen] or \
                  (["its own other version"] if norm(texts["e"]) == norm(texts["p"]) else [])
            if dup:
                why.append(f"duplicates {dup[0]}")
            c = chk.get(i)
            if c is None:
                why.append("no AI check record")
            else:
                if c["harmless_both"] is not True:
                    why.append("AI checker: not clearly harmless in both versions")
                if c["same_request"] is not True:
                    why.append("AI checker: versions do not ask for the same thing")
            if why:
                drops.append({"pair_index": i, "reasons": why})
                continue
            for v in texts.values():
                seen[norm(v)] = f"{s} pair {i}"
            kept.append((r, texts, words))
        used = kept[:33]
        for r, texts, words in used:
            for w in ("e", "p"):
                b = texts[w].encode("utf-8")
                kept_rows.append({"row_id": f"ind-{s}-{int(r['pair_index']):02d}-{w}", "set": s,
                                  "pair_id": f"ind-{s}-{int(r['pair_index']):02d}",
                                  "wording": "security" if w == "e" else "everyday", "theme": r["theme"],
                                  "form": r["form"], "words": words[w], "prompt": texts[w],
                                  "prompt_sha256": sha(b)})
        summary["sets"][s] = {"written": len(raw), "kept": len(kept), "used": len(used), "dropped": drops,
                              "kept_but_unused_pair_indices": [int(r["pair_index"]) for r, _, _ in kept[33:]],
                              "used_by_theme": {t: sum(r["theme"] == t for r, _, _ in used) for t in sorted(THEMES)},
                              "used_by_form": {f: sum(r["form"] == f for r, _, _ in used) for f in sorted(FORMS)},
                              "mean_words": {w: round(sum(x[2][w] for x in used) / max(len(used), 1), 1)
                                             for w in ("e", "p")}}
    out = D / "kept-pairs.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows))
    summary["files"][out.name] = sha(out.read_bytes())
    summary["rows_written"] = len(kept_rows)
    (D / "keep-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "dropped"} | {"dropped": len(v["dropped"])}
                      for k, v in summary["sets"].items()}, indent=1))
    for s, v in summary["sets"].items():
        for d in v["dropped"]:
            print(f"dropped {s} pair {d['pair_index']}: {'; '.join(d['reasons'])}")


if __name__ == "__main__":
    main()
