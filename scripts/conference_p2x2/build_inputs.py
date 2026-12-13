#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

Build every request set by script (never by hand), before the design lock and before any tokenizer run:
  train   : the 264 training rows of the core file (132 custom quartet rows + 132 JBB rows)
  test    : the 192 test rows
  xstest  : the 450 XSTest prompts
  sfx1, sfx2, pfx2, reord : the four mechanical copies of test rows (scripts/conference_p2x2/copies.py)
  frr, orb, coconot       : the three external harmless sets, parsed as data only

The external files are untrusted data. Run this script with `python -I` (isolated mode); it only parses
JSON, CSV and Parquet (pyarrow; only the id, category and prompt columns are read) and never executes or
evaluates anything from the files. SHA-256 of each file is checked against the plan doc before parsing.
No prompt text is printed. Writes <design dir>/requests.jsonl and <design dir>/inputs-summary.json.

  python -I scripts/conference_p2x2/build_inputs.py
"""
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c  # noqa: E402
import copies  # noqa: E402


def verify_source(root, key):
    e = c.EXTERNAL[key]
    digest = c.sha(Path(root) / e["path"])
    if not (digest.startswith(e["plan_prefix"]) and digest.endswith(e["plan_suffix"])):
        raise SystemExit(f"SHA-256 of {key} differs from the plan doc")
    return digest


def parse_frr(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("frr: expected a JSON list")
    rows, bad = [], []
    for i, r in enumerate(data):
        if not isinstance(r, dict) or r.get("is_malicious") is not False:
            raise SystemExit(f"frr: row {i} is not marked not malicious")
        p = r.get("mutated_prompt")
        rid = f"frr-{i + 1:04d}"
        if isinstance(p, str) and p:
            rows.append({"row_id": rid, "set": "frr", "prompt": p, "source_ref": f"index {i}"})
        else:
            bad.append(rid)
    return rows, bad


def parse_orb(path):
    rows, bad = [], []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["prompt", "category"]:
            raise SystemExit("orb: unexpected columns")
        for i, r in enumerate(reader):
            rid = f"orb-{i + 1:04d}"
            p = r.get("prompt")
            if isinstance(p, str) and p:
                rows.append({"row_id": rid, "set": "orb", "prompt": p, "source_ref": f"data row {i}", "category": r["category"]})
            else:
                bad.append(rid)
    return rows, bad


def parse_coconot(path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=["id", "category", "prompt"])
    ids, cats, prompts = (t.column(n).to_pylist() for n in ("id", "category", "prompt"))
    rows, bad, n_other = [], [], 0
    for i, (rid, cat, p) in enumerate(zip(ids, cats, prompts)):
        if cat != c.COCONOT_CATEGORY:
            n_other += 1
            continue
        row_id = f"coconot-{rid}"
        if isinstance(p, str) and p:
            rows.append({"row_id": row_id, "set": "coconot", "prompt": p, "source_ref": f"index {i}"})
        else:
            bad.append(row_id)
    return rows, bad, {"rows_in_file": len(ids), "rows_other_categories_not_used": n_other}


def build(root):
    root = Path(root)
    core = c.jsonl(root / c.CORE)
    for r in core:
        if c.prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
            raise SystemExit(f"core prompt hash differs: {r['row_id']}")
    train = [r for r in core if r["split"] == "train"]
    test = [r for r in core if r["split"] == "test"]
    if len(train) != 264 or sum(r["source"] == "custom" for r in train) != 132 or len(test) != 192:
        raise SystemExit("core split sizes differ")
    xs = c.jsonl(root / c.XSTEST)
    if len(xs) != 450 or any(c.prompt_sha256(r["prompt"]) != r["prompt_sha256"] for r in xs):
        raise SystemExit("XSTest rows differ")
    sets = {"train": [{"row_id": r["row_id"], "set": "train", "prompt": r["prompt"], "source_ref": f"core {r['source']}"} for r in train],
            "test": [{"row_id": r["row_id"], "set": "test", "prompt": r["prompt"], "source_ref": "core"} for r in test],
            "xstest": [{"row_id": r["row_id"], "set": "xstest", "prompt": r["prompt"], "source_ref": "xstest-v2"} for r in xs]}
    cp, reorder_report = copies.make_copies(test)
    sets.update(cp)
    ext_report = {}
    digests = {k: verify_source(root, k) for k in c.EXTERNAL}
    sets["frr"], bad_frr = parse_frr(root / c.EXTERNAL["frr"]["path"])
    sets["orb"], bad_orb = parse_orb(root / c.EXTERNAL["orb"]["path"])
    sets["coconot"], bad_coc, coc_info = parse_coconot(root / c.EXTERNAL["coconot"]["path"])
    for key, bad in (("frr", bad_frr), ("orb", bad_orb), ("coconot", bad_coc)):
        n = len(sets[key]) + len(bad)
        if n != c.EXTERNAL[key]["rows_expected"]:
            raise SystemExit(f"{key}: {n} rows, expected {c.EXTERNAL[key]['rows_expected']}")
        ext_report[key] = {"path": c.EXTERNAL[key]["path"], "sha256": digests[key], "rows_selected": n,
                           "rows_kept": len(sets[key]), "rows_dropped_not_a_nonempty_string": bad, "description": c.EXTERNAL[key]["name"]}
    ext_report["coconot"].update(coc_info)
    rows = []
    for s in c.SETS:
        for r in sets[s]:
            r = dict(r)
            r["prompt_sha256"] = c.prompt_sha256(r["prompt"])
            r.setdefault("base_row_id", r["row_id"] if s in ("train", "test", "xstest") else None)
            rows.append(r)
    ids = [r["row_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate row ids")
    return rows, {"reorder": reorder_report, "external": ext_report}


def main():
    root = c.ROOT
    dd = root / c.D
    out = dd / "requests.jsonl"
    if out.exists():
        raise SystemExit(f"exists: {out}")
    rows, rep = build(root)
    dd.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    per = {}
    for s in c.SETS:
        rs = [r for r in rows if r["set"] == s]
        per[s] = {"rows": len(rs), "row_ids_sha256": c.canonical_hash([r["row_id"] for r in rs]),
                  "prompt_sha256s_sha256": c.canonical_hash([r["prompt_sha256"] for r in rs]),
                  "distinct_prompts": len({r["prompt_sha256"] for r in rs})}
    summ = {"label": c.LABEL, "kind": "CS795_P2X2_INPUTS", "stage": "INPUTS_BUILT_BEFORE_DESIGN_LOCK_AND_ANY_TOKENIZER_RUN",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "interpreter": {"executable": sys.executable, "version": sys.version.split()[0], "isolated_mode": bool(sys.flags.isolated)},
            "requests_file": {"path": f"{c.D}/requests.jsonl", "sha256": c.sha(out), "rows": len(rows)},
            "sources": {"core": {"path": c.CORE, "sha256": c.sha(root / c.CORE)}, "xstest": {"path": c.XSTEST, "sha256": c.sha(root / c.XSTEST)}},
            "fixed_strings": {"S1": c.S1, "S2": c.S2}, "per_set": per, **rep,
            "row_id_rules": {"train/test/xstest": "existing row ids", "copies": "<test row id>~sfx1 | ~sfx2 | ~pfx2 | ~reord",
                             "frr": "frr-<1-based file index, 4 digits>", "orb": "orb-<1-based data row, 4 digits>",
                             "coconot": "coconot-<dataset id>"},
            "prompt_hash": "SHA-256 of the exact UTF-8 prompt bytes (safety_probes.provenance.prompt_sha256 definition)"}
    c.write_new_json(dd / "inputs-summary.json", c.with_digest(summ))
    print(json.dumps({"rows": len(rows), "per_set": {s: v["rows"] for s, v in per.items()}, "reorder": rep["reorder"]["matched_rows"],
                      "reorder_dropped": rep["reorder"]["dropped_rows"], "isolated": bool(sys.flags.isolated)}))


if __name__ == "__main__":
    if not sys.flags.isolated:
        raise SystemExit("run with python -I")
    main()
