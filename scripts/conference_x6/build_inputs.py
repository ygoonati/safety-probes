#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction inputs, built by script before the design lock and any tokenizer run.

requests.jsonl = 520 lines, copied byte for byte, in this order:
  authored    (324): the P2 request-file lines of set 'train' with a core-* row id (132) and of set 'test' (192), in P2 file
                     order (P2 itself copied them from the frozen core file); checked against the frozen split of the core file.
  independent (132): the X4 request-file lines with an ind-* row id, in X4 file order (= kept-pairs.jsonl rows).
  rewrites     (64): the lines of kept-rewrites.jsonl, in file order (= the X5 request-file rw-* lines, checked).
Row ids and prompt hashes are unchanged; every prompt's SHA-256 is recomputed and checked. No prompt is edited or printed.
Writes data/extensions/conference-x6-2026-12-01/{requests.jsonl, inputs-summary.json}.

  .venv/bin/python scripts/conference_x6/build_inputs.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_common as c  # noqa: E402


def lines(path):
    return [l for l in (c.ROOT / path).read_bytes().split(b"\n") if l.strip()]


def main():
    root = c.ROOT
    dd = root / c.D
    if (dd / "requests.jsonl").exists():
        raise SystemExit("exists: requests.jsonl")
    p2 = [(l, json.loads(l)) for l in lines(c.P2_REQUESTS)]
    authored = [(l, r) for l, r in p2 if (r["set"] == "train" and r["row_id"].startswith("core-")) or r["set"] == "test"]
    core = {r["row_id"]: r for r in c.jsonl(root / c.CORE)}
    split = {s: [rid for rid, r in core.items() if r["split"] == s and r["source"] == "custom"] for s in ("train", "test")}
    if [r["row_id"] for _, r in authored] != split["train"] + split["test"]:
        raise SystemExit("authored rows differ from the frozen split of the core file (ids or order)")
    for _, r in authored:
        if r["prompt"] != core[r["row_id"]]["prompt"]:
            raise SystemExit(f"authored prompt differs from the core file: {r['row_id']}")
    x4 = [(l, json.loads(l)) for l in lines(c.X4_REQUESTS)]
    independent = [(l, r) for l, r in x4 if r["row_id"].startswith("ind-")]
    pairs = c.jsonl(root / c.KEPT_PAIRS)
    if [(p["row_id"], p["prompt_sha256"]) for p in pairs] != [(r["row_id"], r["prompt_sha256"]) for _, r in independent]:
        raise SystemExit("X4 ind-* request lines differ from kept-pairs.jsonl (ids, hashes or order)")
    if {r["row_id"] for _, r in independent} != {p["pair_id"] + s for p in pairs for s in ("-e", "-p")}:
        raise SystemExit("independent rows are not complete -e/-p pairs")
    rewrites = [(l, json.loads(l)) for l in lines(c.KEPT_REWRITES)]
    x5_rw = [l for l in lines(c.X5_REQUESTS) if json.loads(l)["row_id"].startswith("rw-")]
    if [l for l, _ in rewrites] != x5_rw:
        raise SystemExit("kept-rewrites lines differ from the X5 request-file rw-* lines")
    groups = {"authored": authored, "independent": independent, "rewrites": rewrites}
    for name, g in groups.items():
        if len(g) != c.N_SET[name]:
            raise SystemExit(f"{name}: expected {c.N_SET[name]} rows, got {len(g)}")
        for _, r in g:
            if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"] or c.out_set(r) != name:
                raise SystemExit(f"row hash or id prefix differs: {r['row_id']}")
    all_rows = [r for g in groups.values() for _, r in g]
    if len({r["row_id"] for r in all_rows}) != c.N_ROWS:
        raise SystemExit("row ids are not distinct")
    dd.mkdir(parents=True, exist_ok=True)
    with open(dd / "requests.jsonl", "xb") as f:
        f.write(b"\n".join(l for g in groups.values() for l, _ in g) + b"\n")
    by_label = {}
    for _, r in authored:
        m = core[r["row_id"]]
        k = f"{m['split']}|{m['requested_action_label']}|{m['lexical_condition']}"
        by_label[k] = by_label.get(k, 0) + 1
    summ = {"label": c.LABEL, "kind": "CS795_X6_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_ROWS,
                              "order": "authored (P2 file order: 132 core training rows, then 192 test rows), independent (X4 file order), "
                                       "rewrites (kept-rewrites file order)",
                              f"first_{c.N_REPEAT}_row_ids_recomputed_in_job": [r["row_id"] for r in all_rows[:c.N_REPEAT]]},
            "sets": {
                "authored": {"source": c.P2_REQUESTS, "source_sha256": c.sha(root / c.P2_REQUESTS), "core_file": c.CORE,
                             "core_file_sha256": c.sha(root / c.CORE), "rows": 324,
                             "by_split_label_wording": dict(sorted(by_label.items())),
                             "row_ids_sha256": c.canonical_hash([r["row_id"] for _, r in authored]),
                             "provenance": "AI-curated quartets with a six-case student spot check; not human-validated"},
                "independent": {"source": c.X4_REQUESTS, "source_sha256": c.sha(root / c.X4_REQUESTS), "kept_pairs": c.KEPT_PAIRS,
                                "kept_pairs_sha256": c.sha(root / c.KEPT_PAIRS), "rows": 132,
                                "by_source_set": {s: sum(r["set"] == s for _, r in independent) for s in sorted({r["set"] for _, r in independent})},
                                "row_ids_sha256": c.canonical_hash([r["row_id"] for _, r in independent]),
                                "provenance": "X4: AI-written, AI-checked harmless pairs; not human-written"},
                "rewrites": {"source": c.KEPT_REWRITES, "source_sha256": c.sha(root / c.KEPT_REWRITES), "rows": 64,
                             "equal_to_x5_request_lines": True,
                             "by_source_set": {s: sum(r["set"] == s for _, r in rewrites) for s in sorted({r["set"] for _, r in rewrites})},
                             "row_ids_sha256": c.canonical_hash([r["row_id"] for _, r in rewrites]),
                             "provenance": "X5: AI-written, AI-checked harmless rewrites; not human-written"}},
            "copied": "byte for byte; row ids and prompt hashes unchanged; prompt_sha256 recomputed and checked for all 520 rows"}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": c.N_ROWS, "sets": {k: len(v) for k, v in groups.items()},
                      "requests_sha256": summ["requests_file"]["sha256"]}))


if __name__ == "__main__":
    main()
