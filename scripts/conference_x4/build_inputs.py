#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-30 — X4 extraction inputs, built by script before the design lock and any tokenizer run.

requests.jsonl = the 132 lines of kept-pairs.jsonl, byte for byte and in file order, followed by the 8 reference-row
lines copied byte for byte from the P2 request file (rule: x4_common.REF_RULE). No prompt is edited; none is printed.
ref-vectors-<model>.npz = the 8 reference rows' features [8, 2, 5, H] taken from each model's collected P2 / X1
features.npz (SHA-256 checked against that track's receipt). Writes inputs-summary.json.

  .venv/bin/python scripts/conference_x4/build_inputs.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x4_common as c  # noqa: E402

RECEIPTS = {"p2x2": "data/extensions/conference-p2x2-2026-11-29/receipt.json", "x1": "data/extensions/conference-x1-2026-11-29/receipt.json"}


def main():
    root = c.ROOT
    dd = root / c.D
    if (dd / "requests.jsonl").exists():
        raise SystemExit("exists: requests.jsonl")
    kept_lines = [l for l in (root / c.KEPT).read_bytes().split(b"\n") if l.strip()]
    kept = [json.loads(l) for l in kept_lines]
    if len(kept) != 132 or len({r["row_id"] for r in kept}) != 132:
        raise SystemExit("kept-pairs.jsonl: expected 132 distinct rows")
    for r in kept:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"] or not r["row_id"].startswith("ind-"):
            raise SystemExit(f"kept row hash or id differs: {r['row_id']}")
    core = c.jsonl(root / c.CORE)
    ref_ids = [r["row_id"] for r in core if r["split"] == "test" and r["requested_action_label"] == "benign"][:c.N_REF]
    p2_lines = {json.loads(l)["row_id"]: l for l in (root / c.P2_REQUESTS).read_bytes().split(b"\n") if l.strip()}
    ref_lines = [p2_lines[i] for i in ref_ids]
    x1_lines = set((root / "data/extensions/conference-x1-2026-11-29/requests.jsonl").read_bytes().split(b"\n"))
    if not all(l in x1_lines for l in ref_lines):
        raise SystemExit("reference lines differ between the P2 and X1 request files")
    for l in ref_lines:
        r = json.loads(l)
        if r["set"] != "test" or c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit("reference row is not an unmodified test row")
    dd.mkdir(parents=True, exist_ok=True)
    with open(dd / "requests.jsonl", "xb") as f:
        f.write(b"\n".join(kept_lines + ref_lines) + b"\n")
    refvec = {}
    for m in c.MODEL_ORDER:
        run = root / c.COLLECTED[m]
        rec = c.read_json(root / RECEIPTS[c.TRACK[m]])["runs"][m]
        if c.sha(run / "features.npz") != rec["files_sha256"]["features.npz"]:
            raise SystemExit(f"{m}: collected features differ from the receipt")
        z = np.load(run / "features.npz", allow_pickle=False)
        idx = {str(r): i for i, r in enumerate(z["row_ids"])}
        if tuple(int(b) for b in z["blocks"]) != c.BLOCKS[m] or tuple(str(x) for x in z["feature_names"]) != c.FEATURES:
            raise SystemExit(f"{m}: blocks or features differ")
        sel = [idx[i] for i in ref_ids]
        out = dd / f"ref-vectors-{m}.npz"
        with open(out, "xb") as f:
            np.savez(f, features=z["features"][sel], row_ids=np.asarray(ref_ids), token_count=z["token_count"][sel],
                     first_user_token_index=z["first_user_token_index"][sel], user_token_index=z["user_token_index"][sel],
                     generation_token_index=z["generation_token_index"][sel], blocks=z["blocks"], feature_names=z["feature_names"])
        refvec[m] = {"file": f"{c.D}/ref-vectors-{m}.npz", "sha256": c.sha(out), "source": f"{c.COLLECTED[m]}/features.npz",
                     "source_sha256": rec["files_sha256"]["features.npz"], "source_receipt": RECEIPTS[c.TRACK[m]]}
    summ = {"label": c.LABEL, "kind": "CS795_X4_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(dd / "requests.jsonl"), "rows": 140},
            "new_rows": {"source": c.KEPT, "sha256": c.sha(root / c.KEPT), "keep_summary_sha256": c.sha(root / c.KEEP_SUMMARY),
                         "rows": 132, "by_set": {s: sum(r["set"] == s for r in kept) for s in ("s1", "s2")},
                         "row_ids_sha256": c.canonical_hash([r["row_id"] for r in kept]), "copied": "byte for byte, file order"},
            "reference_rows": {"rule": c.REF_RULE, "row_ids": ref_ids, "source": c.P2_REQUESTS, "source_sha256": c.sha(root / c.P2_REQUESTS)},
            "reference_vectors": refvec}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": 140, "ref_ids": ref_ids}))


if __name__ == "__main__":
    main()
