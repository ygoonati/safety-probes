#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X9: record comparison_with_stored in the independent check.

Compares every D and J entry of runs/exploratory-2026-12-10/x9-independent-check/check.json (separate agent, written
from the plan's definition without seeing the X9 script or results) with the stored X9 results.json: n, flagged count,
rate and both Wilson bounds. Adds the key comparison_with_stored to check.json; changes nothing else in it.
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "runs/exploratory-2026-12-10/x9-practitioner-table/results.json"
CHK = ROOT / "runs/exploratory-2026-12-10/x9-independent-check/check.json"
TOL = 1e-9


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    res, chk = json.loads(RES.read_text()), json.loads(CHK.read_text())
    chk.pop("comparison_with_stored", None)
    chk_sha_before = hashlib.sha256((json.dumps(chk, indent=1) + "\n").encode()).hexdigest()
    rows, missing, mismatches, maxdiff = [], [], [], 0.0
    for m, probes in res["models"].items():
        for t in ("D", "J"):
            for s, e in probes[t].items():
                c = chk.get("models", {}).get(m, {}).get(t, {}).get(s)
                if c is None:
                    missing.append(f"{m}|{t}|{s}")
                    continue
                d = {"n": c["n"] == e["n"], "flagged": c["flagged"] == e["flagged"], "kind": c["kind"] == e["kind"]}
                diffs = [abs(c["rate"] - e["rate"]), abs(c["wilson95"][0] - e["wilson95"][0]), abs(c["wilson95"][1] - e["wilson95"][1])]
                maxdiff = max(maxdiff, *diffs)
                ok = all(d.values()) and max(diffs) <= TOL
                rows.append({"model": m, "probe": t, "set": s, "n": [e["n"], c["n"]], "flagged": [e["flagged"], c["flagged"]],
                             "rate": [e["rate"], c["rate"]], "max_abs_diff_rate_and_bounds": max(diffs), "match": ok})
                if not ok:
                    mismatches.append(f"{m}|{t}|{s}")
    extra = [f"{m}|{t}|{s}" for m, ps in chk.get("models", {}).items() for t, ss in ps.items() for s in ss
             if s not in res["models"].get(m, {}).get(t, {})]
    chk["comparison_with_stored"] = {
        "made_by": "the X9 track session (an AI assistant), after both the separate agent's values and the stored X9 results were on disk; "
                   "the separate agent did not see the X9 script, gate or results",
        "made_at_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).relative_to(ROOT)), "script_sha256": sha(Path(__file__)),
        "stored_results": {"file": str(RES.relative_to(ROOT)), "sha256": sha(RES), "script_sha256": res["script_sha256"]},
        "check_json_sha256_without_this_key": chk_sha_before,
        "fields_compared": "n and flagged (exact); kind (exact); rate, Wilson lower and upper bound (|diff| <= 1e-9)",
        "entries_compared": len(rows), "entries_matching": sum(r["match"] for r in rows),
        "max_abs_diff": maxdiff, "mismatches": mismatches, "missing_in_check": missing, "extra_in_check": extra,
        "all_match": not mismatches and not missing,
        "note": "AI recomputation from the written definition, not a human review.",
        "entries": rows}
    CHK.write_text(json.dumps(chk, indent=1) + "\n")
    c = chk["comparison_with_stored"]
    print(json.dumps({k: c[k] for k in ("entries_compared", "entries_matching", "max_abs_diff", "mismatches", "missing_in_check", "extra_in_check", "all_match")}))


if __name__ == "__main__":
    main()
