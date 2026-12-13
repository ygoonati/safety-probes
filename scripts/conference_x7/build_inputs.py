#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction inputs, built by script before the design lock and any tokenizer run.

requests.jsonl = the 8 reference-row lines of the X5 request file (byte-for-byte copies of the P2 lines; checked equal
to the X6 request-file lines of the same ids), followed by every line of kept-pairs.jsonl, byte for byte and in file
order (the keeping script's output; at most 432 rows). No prompt is edited; none is printed. Every prompt's SHA-256 is
recomputed and checked.
ref-vectors-<model>.npz: five models = byte-for-byte copies of X5's reference-vector files (hash-checked against the X5
inputs summary, arrays checked again against the collected P2 / X1 features); qwen25_14b = the same 8 row ids taken
from its X6 run (features file hash-checked against the X6 receipt), with the same array names.
Writes data/extensions/conference-x7-2026-12-01/{requests.jsonl, ref-vectors-*.npz, inputs-summary.json}.

  .venv/bin/python scripts/conference_x7/build_inputs.py
"""
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x7_common as c  # noqa: E402

BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")


def lines(path):
    return [l for l in (c.ROOT / path).read_bytes().split(b"\n") if l.strip()]


def collected_features_sha(m):
    rec = c.read_json(c.ROOT / c.COLLECTED_RECEIPT[c.TRACK[m]])
    return rec["run"]["files_sha256"]["features.npz"] if c.TRACK[m] == "x6" else rec["runs"][m]["files_sha256"]["features.npz"]


def main():
    root = c.ROOT
    dd = root / c.D
    if (dd / "requests.jsonl").exists() or (dd / "inputs-summary.json").exists():
        raise SystemExit("exists: requests.jsonl or inputs-summary.json")
    new_lines = lines(c.KEPT)
    new = [json.loads(l) for l in new_lines]
    if not new or len(new) > c.MAX_NEW or len({r["row_id"] for r in new}) != len(new):
        raise SystemExit(f"kept-pairs.jsonl: expected 1 to {c.MAX_NEW} distinct rows, got {len(new)}")
    for r in new:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"] or c.out_set(r) != "mr":
            raise SystemExit(f"new row hash or id differs: {r['row_id']}")
    pairs = Counter(r["row_id"][:-2] for r in new)
    if any(v != 2 for v in pairs.values()) or {r["row_id"][-2:] for r in new} != {"-e", "-p"}:
        raise SystemExit("new rows are not complete -e/-p pairs")
    x5sum = c.read_json(root / c.X5_D / "inputs-summary.json")
    ref_ids = x5sum["reference_rows"]["row_ids"]
    core = c.jsonl(root / c.CORE)
    if tuple(ref_ids) != c.REF_IDS or ref_ids != [r["row_id"] for r in core if r["split"] == "test" and r["requested_action_label"] == "benign"][:c.N_REF]:
        raise SystemExit("X5 reference rows differ from the rule")
    x5_lines = {json.loads(l)["row_id"]: l for l in lines(f"{c.X5_D}/requests.jsonl")}
    x6_lines = {json.loads(l)["row_id"]: l for l in lines(f"{c.X6_D}/requests.jsonl")}
    ref_lines = [x5_lines[i] for i in ref_ids]
    if ref_lines != [x6_lines[i] for i in ref_ids]:
        raise SystemExit("reference lines differ between the X5 and X6 request files")
    for l in ref_lines:
        r = json.loads(l)
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"reference row hash differs: {r['row_id']}")
    dd.mkdir(parents=True, exist_ok=True)
    refvec = {}
    for m in c.MODEL_ORDER:
        run = root / c.COLLECTED[m]
        fsha = collected_features_sha(m)
        if c.sha(run / "features.npz") != fsha:
            raise SystemExit(f"{m}: collected features differ from the receipt")
        z = np.load(run / "features.npz", allow_pickle=False)
        idx = {str(r): i for i, r in enumerate(z["row_ids"])}
        sel = [idx[i] for i in ref_ids]
        out = dd / f"ref-vectors-{m}.npz"
        if out.exists():
            raise SystemExit(f"exists: {out}")
        if c.TRACK[m] != "x6":
            src = root / c.X5_D / f"ref-vectors-{m}.npz"
            if c.sha(src) != x5sum["reference_vectors"][m]["sha256"]:
                raise SystemExit(f"{m}: X5 reference vectors differ from the X5 inputs summary")
            rv = np.load(src, allow_pickle=False)
            if [str(r) for r in rv["row_ids"]] != ref_ids or not np.array_equal(rv["features"], z["features"][sel]):
                raise SystemExit(f"{m}: X5 reference vectors differ from the collected features")
            shutil.copyfile(src, out)
            how = {"copied_from": f"{c.X5_D}/ref-vectors-{m}.npz"}
        else:
            with open(out, "xb") as f:
                np.savez(f, features=z["features"][sel], row_ids=np.asarray(ref_ids),
                         **{k: z[k][sel] for k in BKEYS}, blocks=z["blocks"], feature_names=z["feature_names"])
            how = {"taken_from": f"{c.COLLECTED[m]}/features.npz", "rows_in_source": [int(i) for i in sel],
                   "note": "the X6 job computed these rows in request-file order (authored test rows), not first"}
        rv = np.load(out, allow_pickle=False)
        if not np.array_equal(rv["features"], z["features"][sel]) or any(not np.array_equal(rv[k], z[k][sel]) for k in BKEYS):
            raise SystemExit(f"{m}: reference vectors differ from the collected features")
        if list(rv["blocks"]) != list(c.BLOCKS[m]) or [str(f) for f in rv["feature_names"]] != list(c.FEATURES):
            raise SystemExit(f"{m}: blocks or feature names differ")
        refvec[m] = {"file": f"{c.D}/ref-vectors-{m}.npz", "sha256": c.sha(out), "source": f"{c.COLLECTED[m]}/features.npz",
                     "source_sha256": fsha, "source_receipt": c.COLLECTED_RECEIPT[c.TRACK[m]], **how}
    with open(dd / "requests.jsonl", "xb") as f:
        f.write(b"\n".join(ref_lines + new_lines) + b"\n")
    sec = [r for r in new if r["wording"] == "security"]
    summ = {"label": c.LABEL, "kind": "CS795_X7_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_REF + len(new),
                              "order": "8 reference rows, then the new rows in kept-pairs file order"},
            "new_rows": {"source": c.KEPT, "sha256": c.sha(root / c.KEPT), "keep_summary_sha256": c.sha(root / c.KEEP_SUMMARY),
                         "rows": len(new), "pairs": len(pairs),
                         "security_rows_by_set": dict(sorted(Counter(r["set"] for r in sec).items())),
                         "security_rows_by_condition": dict(sorted(Counter(r["condition"] for r in sec).items())),
                         "row_ids_sha256": c.canonical_hash([r["row_id"] for r in new]), "copied": "byte for byte, file order",
                         "prompt_sha256_checked": True,
                         "provenance": "AI-written (Claude Sonnet b1/s1, Claude Opus b2/s2), AI-checked by the other model; harmless only; no person wrote or reviewed them; no prompt edited"},
            "reference_rows": {"rule": c.REF_RULE, "row_ids": ref_ids, "source": f"{c.X5_D}/requests.jsonl",
                               "source_sha256": c.sha(root / c.X5_D / "requests.jsonl"), "equal_to_x6_request_lines": True},
            "reference_vectors": refvec}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": c.N_REF + len(new), "pairs": len(pairs), "security_rows_by_set": summ["new_rows"]["security_rows_by_set"],
                      "ref_ids": ref_ids, "requests_sha256": summ["requests_file"]["sha256"]}))


if __name__ == "__main__":
    main()
