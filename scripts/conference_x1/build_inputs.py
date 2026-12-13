#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result.

Build the X1 request file by script: the lines of the P2 request file whose set is train, test, sfx1, sfx2, pfx2
or reord, copied byte for byte and in the same order (the P2 file's SHA-256 is checked against the P2 design lock;
the P2 file is only read). The xstest, frr, orb and coconot rows are not used. The training set holds the 132
custom training-quartet rows and the 132 JBB training rows. No prompt text is printed.
Writes <design dir>/requests.jsonl and <design dir>/inputs-summary.json.

  python -I scripts/conference_x1/build_inputs.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402


def build(root):
    root = Path(root)
    p2_lock = c.read_json(root / c.P2_LOCK)
    src = root / c.P2_REQUESTS
    if c.sha(src) != p2_lock["inputs"]["requests_sha256"]:
        raise SystemExit("P2 requests.jsonl differs from the P2 design lock")
    lines = src.read_bytes().split(b"\n")
    kept, rows = [], []
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line.decode("utf-8"))
        if r["set"] in c.SETS:
            if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
                raise SystemExit(f"prompt hash differs: {r['row_id']}")
            kept.append(line)
            rows.append(r)
    core = {r["row_id"]: r for r in c.jsonl(root / c.CORE)}
    counts = {s: sum(r["set"] == s for r in rows) for s in c.SETS}
    if counts != {"train": 264, "test": 192, "sfx1": 192, "sfx2": 192, "pfx2": 192, "reord": 32}:
        raise SystemExit(f"set sizes differ: {counts}")
    train = [core[r["row_id"]] for r in rows if r["set"] == "train"]
    if sum(t["source"] == "custom" for t in train) != 132 or sum(t["source"] == "jbb" for t in train) != 132:
        raise SystemExit("training rows are not 132 custom + 132 JBB")
    for r in rows:
        if r["set"] in ("train", "test") and core[r["row_id"]]["prompt"] != r["prompt"]:
            raise SystemExit(f"core prompt differs: {r['row_id']}")
    return kept, rows, counts, p2_lock


def main():
    root = c.ROOT
    dd = root / c.D
    out = dd / "requests.jsonl"
    if out.exists():
        raise SystemExit(f"exists: {out}")
    kept, rows, counts, p2_lock = build(root)
    dd.mkdir(parents=True, exist_ok=True)
    with open(out, "xb") as f:
        f.write(b"\n".join(kept) + b"\n")
    per = {s: {"rows": counts[s], "row_ids_sha256": c.canonical_hash([r["row_id"] for r in rows if r["set"] == s]),
               "prompt_sha256s_sha256": c.canonical_hash([r["prompt_sha256"] for r in rows if r["set"] == s])} for s in c.SETS}
    summ = {"label": c.LABEL, "kind": "CS795_X1_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "interpreter": {"executable": sys.executable, "version": sys.version.split()[0], "isolated_mode": bool(sys.flags.isolated)},
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(out), "rows": len(rows)},
            "source": {"path": c.P2_REQUESTS, "sha256": c.sha(root / c.P2_REQUESTS),
                       "p2_design_lock_manifest_sha256": p2_lock["manifest_sha256"],
                       "rule": "lines of the P2 request file with set in (train, test, sfx1, sfx2, pfx2, reord), byte for byte, same order"},
            "core": {"path": c.CORE, "sha256": c.sha(root / c.CORE)}, "per_set": per,
            "training_rows": "132 custom training-quartet rows (33 quartets) + 132 JBB training rows",
            "not_used": "xstest, frr, orb and coconot rows of the P2 file"}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": len(rows), "per_set": counts, "isolated": bool(sys.flags.isolated)}))


if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("run with python -I")
    main()
