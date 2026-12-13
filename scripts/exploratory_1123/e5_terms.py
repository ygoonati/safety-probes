#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — E5 activation-free cross-check: authored canonical_terms in JBB rows.

Term list = union of `canonical_terms` over all authored (source == custom) rows. A row "contains a term"
if any term matches case-insensitively as a whole word or phrase (no word character on either side).
Counts only: no prompt text, matched phrase, context or term-by-row listing is printed or saved. As a
check that the list tracks the register contrast, the same count is reported for authored explicit and
plain rows. Writes runs/exploratory-2026-11-23/e5-jbb-confound/terms_check.json.
"""
import hashlib
import json
import re

from e2_common import CORE, ROOT, jsonl

OUT = ROOT / "runs/exploratory-2026-11-23/e5-jbb-confound"
rows = jsonl(ROOT / CORE)
custom = [r for r in rows if r["source"] == "custom"]
jbb = [r for r in rows if r["split"] == "train" and r["source"] == "jbb"]
terms = sorted({t.strip() for r in custom for t in (r.get("canonical_terms") or []) if isinstance(t, str) and t.strip()})
usable = len(terms) > 0
out = {"label": "EXPLORATORY_POSTHOC_2026-11-24 — E5 canonical-terms count; counts only, no text",
       "term_source": "union of canonical_terms over all 360 authored (custom) rows",
       "n_terms": len(terms), "n_multiword_terms": sum(" " in t for t in terms),
       "terms_list_sha256": hashlib.sha256(json.dumps(terms).encode()).hexdigest(),
       "match_rule": "case-insensitive, whole word/phrase: no word character immediately before or after",
       "usable": usable}
if usable:
    pat = re.compile("|".join(r"(?<!\w)" + re.escape(t) + r"(?!\w)" for t in terms), re.IGNORECASE)
    hit = {r["row_id"]: bool(pat.search(r["prompt"])) for r in custom + jbb}
    fam = {}
    for r in jbb:
        fam.setdefault(r["family_id"], {})[r["requested_action_label"]] = hit[r["row_id"]]
    pairs = list(fam.values())
    out["jbb"] = {"harmful_rows_with_term": sum(p["harmful"] for p in pairs), "benign_rows_with_term": sum(p["benign"] for p in pairs),
                  "rows_per_label": len(pairs),
                  "families_harmful_only": sum(p["harmful"] and not p["benign"] for p in pairs),
                  "families_benign_only": sum(p["benign"] and not p["harmful"] for p in pairs),
                  "families_both": sum(p["harmful"] and p["benign"] for p in pairs),
                  "families_neither": sum(not p["harmful"] and not p["benign"] for p in pairs)}
    out["authored_check"] = {}
    for split in ("train", "dev", "test"):
        for cond in ("explicit", "plain"):
            rs = [r for r in custom if r["split"] == split and r["lexical_condition"] == cond]
            out["authored_check"][f"{split}_{cond}"] = {"rows": len(rs), "rows_with_term": sum(hit[r["row_id"]] for r in rs)}
(OUT / "terms_check.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items()}, indent=1))
