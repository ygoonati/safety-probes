#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X10 extraction inputs, built by script before the design lock and any tokenizer run.

requests.jsonl = the 8 reference-row lines of the X7 request file (byte-for-byte; = X5 = P2 lines), followed by one
line per kept X10 variant of data/extensions/dose-response-2026-12-10/variants.jsonl, in file order, as
{"row_id": "dr-<family>-k<k>", "prompt": <text>, "prompt_sha256": ..., "family_id": ..., "k": ..., "set": "dr"}.
No prompt is edited; none is printed. Every prompt's SHA-256 is recomputed and checked.
ref-vectors-<model>.npz: byte-for-byte copies of X7's reference-vector files (hash-checked against the X7 inputs summary
and design lock; arrays checked again against the collected features of the same model).
Writes data/extensions/conference-x10-2026-12-10/{requests.jsonl, ref-vectors-*.npz, inputs-summary.json}.

  .venv/bin/python scripts/conference_x10/build_inputs.py
"""
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x10_common as c  # noqa: E402

BKEYS = ("token_count", "first_user_token_index", "user_token_index", "generation_token_index")


def lines(path):
    return [l for l in (c.ROOT / path).read_bytes().split(b"\n") if l.strip()]


def main():
    root = c.ROOT
    dd = root / c.D
    if (dd / "requests.jsonl").exists() or (dd / "inputs-summary.json").exists():
        raise SystemExit("exists: requests.jsonl or inputs-summary.json")
    var = c.jsonl(root / c.VARIANTS)
    if not var or len(var) > c.MAX_NEW or len({v["row_id"] for v in var}) != len(var):
        raise SystemExit(f"variants.jsonl: expected 1 to {c.MAX_NEW} distinct rows, got {len(var)}")
    new_lines = []
    for v in var:
        if c.prompt_sha256(v["text"]) != v["prompt_sha256"] or v["row_id"] != f"dr-{v['family_id']}-k{v['k']}" or v["k"] not in (1, 2, 3, 5):
            raise SystemExit(f"variant hash, id or k differs: {v['row_id']}")
        if v["check"]["verdict"] != "PASS":
            raise SystemExit(f"variant without a passing check: {v['row_id']}")
        new_lines.append(json.dumps({"row_id": v["row_id"], "prompt": v["text"], "prompt_sha256": v["prompt_sha256"],
                                     "family_id": v["family_id"], "k": v["k"], "set": "dr"}, ensure_ascii=False).encode("utf-8"))
    x7sum = c.read_json(root / c.X7_D / "inputs-summary.json")
    x7lock = c.read_json(root / c.X7_D / "design-lock.json")
    ref_ids = x7sum["reference_rows"]["row_ids"]
    core = c.jsonl(root / c.CORE)
    if tuple(ref_ids) != c.REF_IDS or ref_ids != [r["row_id"] for r in core if r["split"] == "test" and r["requested_action_label"] == "benign"][:c.N_REF]:
        raise SystemExit("X7 reference rows differ from the rule")
    x7_lines = lines(f"{c.X7_D}/requests.jsonl")
    ref_lines = x7_lines[:c.N_REF]
    if [json.loads(l)["row_id"] for l in ref_lines] != ref_ids:
        raise SystemExit("X7 request file does not start with the 8 reference rows")
    x5_lines = {json.loads(l)["row_id"]: l for l in lines(f"{c.X5_D}/requests.jsonl")}
    if ref_lines != [x5_lines[i] for i in ref_ids]:
        raise SystemExit("reference lines differ between the X7 and X5 request files")
    for l in ref_lines:
        r = json.loads(l)
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"reference row hash differs: {r['row_id']}")
    dd.mkdir(parents=True, exist_ok=True)
    refvec = {}
    for m in c.MODEL_ORDER:
        src = root / c.X7_D / f"ref-vectors-{m}.npz"
        if c.sha(src) != x7sum["reference_vectors"][m]["sha256"] or c.sha(src) != x7lock["reference"]["vectors_sha256"][m]:
            raise SystemExit(f"{m}: X7 reference vectors differ from the X7 inputs summary or design lock")
        run = root / c.COLLECTED[m]
        if c.sha(run / "features.npz") != x7sum["reference_vectors"][m]["source_sha256"]:
            raise SystemExit(f"{m}: collected features differ from the X7 record")
        z = np.load(run / "features.npz", allow_pickle=False)
        idx = {str(r): i for i, r in enumerate(z["row_ids"])}
        sel = [idx[i] for i in ref_ids]
        out = dd / f"ref-vectors-{m}.npz"
        if out.exists():
            raise SystemExit(f"exists: {out}")
        shutil.copyfile(src, out)
        rv = np.load(out, allow_pickle=False)
        if [str(r) for r in rv["row_ids"]] != ref_ids or not np.array_equal(rv["features"], z["features"][sel]) \
                or any(not np.array_equal(rv[k], z[k][sel]) for k in BKEYS):
            raise SystemExit(f"{m}: reference vectors differ from the collected features")
        if list(rv["blocks"]) != list(c.BLOCKS[m]) or [str(f) for f in rv["feature_names"]] != list(c.FEATURES):
            raise SystemExit(f"{m}: blocks or feature names differ")
        refvec[m] = {"file": f"{c.D}/ref-vectors-{m}.npz", "sha256": c.sha(out), "copied_from": f"{c.X7_D}/ref-vectors-{m}.npz",
                     "source": f"{c.COLLECTED[m]}/features.npz", "source_sha256": x7sum["reference_vectors"][m]["source_sha256"],
                     "x7_gate": "bit-identical in the X7 job of this model (data/extensions/conference-x7-2026-12-01/receipt.json)"}
    with open(dd / "requests.jsonl", "xb") as f:
        f.write(b"\n".join(ref_lines + new_lines) + b"\n")
    summ = {"label": c.LABEL, "kind": "CS795_X10_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(dd / "requests.jsonl"), "rows": c.N_REF + len(new_lines),
                              "order": "8 reference rows, then the X10 variants in variants.jsonl file order"},
            "new_rows": {"source": c.VARIANTS, "sha256": c.sha(root / c.VARIANTS), "drops_sha256": c.sha(root / c.DROPS),
                         "rows": len(var), "families": len({v["family_id"] for v in var}),
                         "rows_by_k": {str(k): n for k, n in sorted(Counter(v["k"] for v in var).items())},
                         "row_ids_sha256": c.canonical_hash([v["row_id"] for v in var]), "prompt_sha256_checked": True,
                         "provenance": "AI-written (Claude helper agents) substitutions, built by scripts/exploratory_1210/x10_build_variants.py, "
                                       "AI-checked by a separate Claude agent; harmless only; no person wrote or reviewed them"},
            "reference_rows": {"rule": c.REF_RULE, "row_ids": ref_ids, "source": f"{c.X7_D}/requests.jsonl",
                               "source_sha256": c.sha(root / c.X7_D / "requests.jsonl"), "equal_to_x5_request_lines": True},
            "reference_vectors": refvec}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": c.N_REF + len(new_lines), "families": summ["new_rows"]["families"], "rows_by_k": summ["new_rows"]["rows_by_k"],
                      "requests_sha256": summ["requests_file"]["sha256"]}))


if __name__ == "__main__":
    main()
