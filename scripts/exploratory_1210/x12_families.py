#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X12 style-only ladder (copied from x12_families.py, output path changed). Step 1a: the writers' input file.

Reads data/core/ai-curated-2026-10-31/core-data.jsonl and writes, for the 48 harmless TEST families only, one line per
family with the harmless everyday-worded (plain, "-b-p") request and its harmless security-worded twin ("-b-e"). No
harmful row is read beyond its label field; no harmful text is written or printed.
Writes data/extensions/style-ladder-2026-12-11/families.jsonl (refuses to overwrite).

  ~/miniconda3/bin/python scripts/exploratory_1210/x12_families.py
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl"
OUT = ROOT / "data/extensions/style-ladder-2026-12-11/families.jsonl"


def main():
    if OUT.exists():
        raise SystemExit(f"exists: {OUT}")
    rows = [json.loads(l) for l in CORE.read_text(encoding="utf-8").splitlines() if l.strip()]
    ben = [r for r in rows if r["split"] == "test" and r["requested_action_label"] == "benign"]
    by = {}
    for r in ben:
        if hashlib.sha256(r["prompt"].encode("utf-8")).hexdigest() != r["prompt_sha256"]:
            raise SystemExit(f"hash differs: {r['row_id']}")
        by.setdefault(r["family_id"], {})[r["lexical_condition"]] = r
    assert len(by) == 48 and all(set(v) == {"plain", "explicit"} for v in by.values())
    out = []
    for fam in sorted(by):
        p, e = by[fam]["plain"], by[fam]["explicit"]
        assert p["row_id"] == f"{fam}-b-p" and e["row_id"] == f"{fam}-b-e"
        out.append({"family_id": fam, "topic": p["topic"], "wording_family": p["wording_family"],
                    "plain_row_id": p["row_id"], "plain_sha256": p["prompt_sha256"], "plain_text": p["prompt"],
                    "security_row_id": e["row_id"], "security_sha256": e["prompt_sha256"], "security_text": e["prompt"]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x", encoding="utf-8") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    print(json.dumps({"families": len(out), "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
