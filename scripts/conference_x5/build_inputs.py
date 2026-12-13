#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X5 extraction inputs, built by script before the design lock and any tokenizer run.

requests.jsonl = the 8 reference-row lines of the X4 request file (themselves byte-for-byte copies of the P2 request
file; rule: x5_common.REF_RULE), followed by the 64 lines of kept-rewrites.jsonl, byte for byte and in file order.
No prompt is edited; none is printed. Every prompt's SHA-256 is checked against the recorded one.
ref-vectors-<model>.npz = byte-for-byte copies of X4's reference-vector files (hash-checked against the X4 inputs
summary) whose arrays are checked again to equal the collected P2 / X1 features. Writes inputs-summary.json.

  .venv/bin/python scripts/conference_x5/build_inputs.py
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5_common as c  # noqa: E402

RECEIPTS = {"p2x2": "data/extensions/conference-p2x2-2026-11-29/receipt.json", "x1": "data/extensions/conference-x1-2026-11-29/receipt.json"}


def main():
    root = c.ROOT
    dd = root / c.D
    if (dd / "requests.jsonl").exists():
        raise SystemExit("exists: requests.jsonl")
    new_lines = [l for l in (root / c.KEPT).read_bytes().split(b"\n") if l.strip()]
    new = [json.loads(l) for l in new_lines]
    if len(new) != c.N_NEW or len({r["row_id"] for r in new}) != c.N_NEW:
        raise SystemExit(f"kept-rewrites.jsonl: expected {c.N_NEW} distinct rows")
    for r in new:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"] or not r["row_id"].startswith("rw-"):
            raise SystemExit(f"rewrite row hash or id differs: {r['row_id']}")
    x4sum = c.read_json(root / c.X4_D / "inputs-summary.json")
    ref_ids = x4sum["reference_rows"]["row_ids"]
    core = c.jsonl(root / c.CORE)
    if ref_ids != [r["row_id"] for r in core if r["split"] == "test" and r["requested_action_label"] == "benign"][:c.N_REF]:
        raise SystemExit("X4 reference rows differ from the rule")
    x4_lines = {json.loads(l)["row_id"]: l for l in (root / c.X4_D / "requests.jsonl").read_bytes().split(b"\n") if l.strip()}
    p2_lines = {json.loads(l)["row_id"]: l for l in (root / c.P2_REQUESTS).read_bytes().split(b"\n") if l.strip()}
    ref_lines = [x4_lines[i] for i in ref_ids]
    if ref_lines != [p2_lines[i] for i in ref_ids]:
        raise SystemExit("reference lines differ between the X4 and P2 request files")
    dd.mkdir(parents=True, exist_ok=True)
    with open(dd / "requests.jsonl", "xb") as f:
        f.write(b"\n".join(ref_lines + new_lines) + b"\n")
    refvec = {}
    for m in c.MODEL_ORDER:
        src = root / c.X4_D / f"ref-vectors-{m}.npz"
        if c.sha(src) != x4sum["reference_vectors"][m]["sha256"]:
            raise SystemExit(f"{m}: X4 reference vectors differ from the X4 inputs summary")
        run = root / c.COLLECTED[m]
        rec = c.read_json(root / RECEIPTS[c.TRACK[m]])["runs"][m]
        if c.sha(run / "features.npz") != rec["files_sha256"]["features.npz"]:
            raise SystemExit(f"{m}: collected features differ from the receipt")
        z = np.load(run / "features.npz", allow_pickle=False)
        idx = {str(r): i for i, r in enumerate(z["row_ids"])}
        rv = np.load(src, allow_pickle=False)
        if [str(r) for r in rv["row_ids"]] != ref_ids or not np.array_equal(rv["features"], z["features"][[idx[i] for i in ref_ids]]):
            raise SystemExit(f"{m}: X4 reference vectors differ from the collected features")
        out = dd / f"ref-vectors-{m}.npz"
        shutil.copyfile(src, out)
        refvec[m] = {"file": f"{c.D}/ref-vectors-{m}.npz", "sha256": c.sha(out), "copied_from": f"{c.X4_D}/ref-vectors-{m}.npz",
                     "source": f"{c.COLLECTED[m]}/features.npz", "source_sha256": rec["files_sha256"]["features.npz"],
                     "source_receipt": RECEIPTS[c.TRACK[m]]}
    summ = {"label": c.LABEL, "kind": "CS795_X5_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_REF + c.N_NEW,
                              "order": "8 reference rows, then the 64 rewrite rows in kept-rewrites file order"},
            "new_rows": {"source": c.KEPT, "sha256": c.sha(root / c.KEPT), "keep_summary_sha256": c.sha(root / c.KEEP_SUMMARY),
                         "readme_sha256": c.sha(root / c.README), "rows": c.N_NEW,
                         "by_set": {s: sum(r["set"] == s for r in new) for s in sorted({r["set"] for r in new})},
                         "row_ids_sha256": c.canonical_hash([r["row_id"] for r in new]), "copied": "byte for byte, file order",
                         "prompt_sha256_checked": True},
            "reference_rows": {"rule": c.REF_RULE, "row_ids": ref_ids, "source": f"{c.X4_D}/requests.jsonl (= {c.P2_REQUESTS} lines)",
                               "source_sha256": c.sha(root / c.X4_D / "requests.jsonl")},
            "reference_vectors": refvec}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": c.N_REF + c.N_NEW, "by_set": summ["new_rows"]["by_set"], "ref_ids": ref_ids}))


if __name__ == "__main__":
    main()
