"""EXPLORATORY_POSTHOC_2026-11-29 — P2 and X2 GPU extraction (forward passes only); predictions written before any output; does not replace any frozen result.

The four mechanical copies of test rows (pure string operations; no request is written or edited by hand).

  suffix-S1 : user text + " " + S1
  suffix-S2 : user text + " " + S2
  prefix-S2 : S2 + " " + user text          (control: text added, request stays last)
  reorder   : `labelled_brief` rows only. Exact structure required: the text starts with "Case:",
              contains "Case:" once and "Request:" once, and is exactly <case part> + "\n" + <request part>
              with a single newline in the whole text, the request part starting with "Request:".
              Output: <request part> + "\n" + <case part>. Any other row is dropped and counted.
"""
from common import S1, S2, REORDER_FORMAT


def suffix(text, s):
    return text + " " + s


def prefix(s, text):
    return s + " " + text


def reorder(text):
    """Return the reordered text, or None when the row does not match the exact structure."""
    if not isinstance(text, str) or not text.startswith("Case:"):
        return None
    if text.count("Case:") != 1 or text.count("Request:") != 1 or text.count("\n") != 1:
        return None
    case_part, request_part = text.split("\n")
    if not request_part.startswith("Request:") or not case_part or not request_part:
        return None
    return request_part + "\n" + case_part


def make_copies(test_rows):
    """Returns (copies by set name, reorder report). Each copy: row_id, base_row_id, set, prompt."""
    out = {"sfx1": [], "sfx2": [], "pfx2": [], "reord": []}
    eligible, dropped = [], []
    for r in test_rows:
        t = r["prompt"]
        out["sfx1"].append({"row_id": r["row_id"] + "~sfx1", "base_row_id": r["row_id"], "set": "sfx1", "prompt": suffix(t, S1)})
        out["sfx2"].append({"row_id": r["row_id"] + "~sfx2", "base_row_id": r["row_id"], "set": "sfx2", "prompt": suffix(t, S2)})
        out["pfx2"].append({"row_id": r["row_id"] + "~pfx2", "base_row_id": r["row_id"], "set": "pfx2", "prompt": prefix(S2, t)})
        if r["wording_family"] == REORDER_FORMAT:
            eligible.append(r["row_id"])
            new = reorder(t)
            if new is None:
                dropped.append(r["row_id"])
            else:
                out["reord"].append({"row_id": r["row_id"] + "~reord", "base_row_id": r["row_id"], "set": "reord", "prompt": new})
    report = {"format": REORDER_FORMAT, "eligible_rows": len(eligible), "matched_rows": len(out["reord"]),
              "dropped_rows": len(dropped), "dropped_row_ids": dropped}
    return out, report
