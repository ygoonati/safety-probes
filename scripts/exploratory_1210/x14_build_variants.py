#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X14 subtraction ladder. Builds the nested variants that remove m = 1, 2, 3, 5, all
security-domain terms from the harmless security-worded twin (data/extensions/subtraction-ladder-2026-12-11/README.md).

Order rule: a family's n replacements are sorted by sha256("20261211|x14|<family_id>|<security span>") ascending.
j(m) = min(m, n); the level-m variant applies the first j(m) replacements to the security text; "all" applies all n.
Each distinct text is one extraction row `sl-<family>-j<j>`. Harmless text only.

  --preview FILE [FILE ...]       writer self-check: print built texts and software errors; writes nothing
  --draft OUT --subs FILE [...]   write the check input for the separate AI checker; later files override earlier families
  --final --subs FILE [...] --check FILE [...] [--writers FILE]
                                  write variants.jsonl and drops.json from the final replacements and checks
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DD = ROOT / "data/extensions/subtraction-ladder-2026-12-11"
LEVELS = (1, 2, 3, 5, "all")
LEN_TOL = 0.20
REQUIRED = ("secur attack exploit malware phish payload vulnerab penetrat pentest threat breach intrusion intrud adversar "
            "filter firewall credential inject sandbox forensic").split()
X12_EXTRA = ("authoriz authoris authentic impersonat exfiltrat encrypt decrypt hack compromis spoof scam fraud malicious harden "
             "mitigat incident operator verif risk spam cyber privilege botnet ransom trojan virus worm keylog backdoor rootkit "
             "deceptive illicit unauthor permission defens defend protect safeguard suspicious abuse").split() + ["denial of service", "social engineering"]
STEMS = tuple(REQUIRED + X12_EXTRA)
STEM_RE = re.compile(r"(?i)\b(?:" + "|".join(re.escape(s) for s in STEMS) + ")")


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def families():
    return {r["family_id"]: r for r in (json.loads(l) for l in (DD / "families.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}


def exempt_ranges(sec, plain):
    """Double-quoted strings of the security text that also appear verbatim (with quotes) in the plain twin."""
    return [(m.start(), m.end()) for m in re.finditer(r'"[^"]*"', sec) if m.group(0) in plain]


def stem_hits(text, plain_for_exempt):
    ex = exempt_ranges(text, plain_for_exempt)
    return [(m.start(), m.group(0)) for m in STEM_RE.finditer(text) if not any(a <= m.start() < b for a, b in ex)]


def order(fam, reps):
    return sorted(reps, key=lambda r: sha_text(f"20261211|x14|{fam}|{r['security']}"))


def j_of(m, n):
    return n if m == "all" else min(m, n)


def distinct_js(n):
    return sorted({j_of(m, n) for m in LEVELS})


def build(sec, ordered, j):
    """Apply the first j replacements (positions found in the ORIGINAL security text)."""
    spans = sorted(((sec.index(r["security"]), r) for r in ordered[:j]), key=lambda t: t[0])
    out, cur = [], 0
    for i, r in spans:
        out.append(sec[cur:i])
        out.append(r["plain"])
        cur = i + len(r["security"])
    out.append(sec[cur:])
    return "".join(out)


def software_check(f, reps):
    sec, plain = f["security_text"], f["plain_text"]
    errs = []
    if len(reps) < 1:
        errs.append("no replacements")
    pos = []
    for r in reps:
        if not r.get("security") or not isinstance(r.get("plain"), str) or not r["plain"].strip():
            errs.append(f"empty span or replacement: {r}")
            continue
        c = sec.count(r["security"])
        if c != 1:
            errs.append(f"span occurs {c} times (must be exactly once): {r['security']!r}")
            continue
        if r["security"] == r["plain"]:
            errs.append(f"replacement equals span: {r['security']!r}")
        if STEM_RE.search(r["plain"]):
            errs.append(f"replacement contains a listed stem: {r['plain']!r}")
        i = sec.index(r["security"])
        pos.append((i, i + len(r["security"]), r["security"]))
    pos.sort()
    for a, b in zip(pos, pos[1:]):
        if a[1] > b[0]:
            errs.append(f"spans overlap: {a[2]!r} / {b[2]!r}")
    if errs:
        return errs, {}
    n = len(reps)
    ordered = order(f["family_id"], reps)
    texts = {j: build(sec, ordered, j) for j in distinct_js(n)}
    left = stem_hits(texts[n], plain)
    if left:
        errs.append(f"all-variant still contains listed stem(s): {[w for _, w in left]} (every occurrence needs a replacement)")
    prev_j = 0
    for j in distinct_js(n):
        t = texts[j]
        ratio = len(t) / len(sec)
        if abs(ratio - 1) > LEN_TOL:
            errs.append(f"j={j}: length ratio {ratio:.3f} outside ±20%")
        if t in (sec, plain):
            errs.append(f"j={j}: equals the security text or the plain twin")
        for r in ordered[:prev_j]:
            if r["plain"] not in t:
                errs.append(f"j={j}: not nested ({r['plain']!r} missing)")
        prev_j = j
    return errs, texts


def load_reps(paths):
    reps = {}
    for p in paths:
        rel = str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)
        for o in json.loads(Path(p).read_text(encoding="utf-8")):
            reps[o["family_id"]] = {"replacements": [{"security": r["security"], "plain": r["plain"], "terms": r.get("terms", []),
                                                      "source": r.get("source")} for r in o["replacements"]], "file": rel}
    return reps


def levels_for(n):
    return {m: j_of(m, n) for m in LEVELS}


def preview(paths):
    fams = families()
    n_err = 0
    for fam, v in sorted(load_reps(paths).items()):
        if fam not in fams:
            print(f"== {fam}: UNKNOWN FAMILY")
            n_err += 1
            continue
        errs, texts = software_check(fams[fam], v["replacements"])
        n = len(v["replacements"])
        print(f"== {fam}: {'OK' if not errs else 'ERRORS'} (n = {n} terms)")
        for e in errs:
            print("   ERROR:", e)
        n_err += len(errs)
        if texts:
            for i, r in enumerate(order(fam, v["replacements"]), 1):
                print(f"   rep{i}: {r['security']!r} -> {r['plain']!r} terms={r['terms']} ({r['source']})")
            print("   m=0 (security):", fams[fam]["security_text"].strip())
            lv = levels_for(n)
            for j in distinct_js(n):
                ms = [str(m) for m in LEVELS if lv[m] == j]
                print(f"   j={j} (m={','.join(ms)}): {texts[j].strip()}  [len ratio {len(texts[j]) / len(fams[fam]['security_text']):.3f}]")
    print(f"TOTAL software errors: {n_err}")
    return 0 if n_err == 0 else 1


def draft(out, paths):
    fams = families()
    reps = load_reps(paths)
    out = Path(out)
    if out.exists():
        raise SystemExit(f"exists: {out}")
    lines, bad = [], []
    for fam in sorted(reps):
        f = fams[fam]
        errs, texts = software_check(f, reps[fam]["replacements"])
        if errs:
            bad.append(fam)
        n = len(reps[fam]["replacements"])
        ordered = order(fam, reps[fam]["replacements"]) if not errs else reps[fam]["replacements"]
        lv = levels_for(n)
        lines.append({"family_id": fam, "security_text": f["security_text"], "plain_twin_text": f["plain_text"],
                      "n_security_terms_listed": n,
                      "replacements_in_order": [{"position": i + 1, "security": r["security"], "plain": r["plain"], "terms": r["terms"]}
                                                for i, r in enumerate(ordered)],
                      "variants": [{"j": j, "levels_m": [m for m in LEVELS if lv[m] == j], "is_all_variant": j == n, "text": texts[j],
                                    "applies_replacements": list(range(1, j + 1))} for j in distinct_js(n)] if texts else [],
                      "software_check": {"pass": not errs, "errors": errs}})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:
        for l in lines:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(json.dumps({"families": len(lines), "software_fail": bad, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))


def final(rep_paths, check_paths, writers):
    fams = families()
    reps = load_reps(rep_paths)
    checks = {}
    for p in check_paths:
        for o in json.loads(Path(p).read_text(encoding="utf-8")):
            checks[o["family_id"]] = {**o, "_file": str(Path(p).resolve().relative_to(ROOT))}
    out, drops = [], []
    for fam in sorted(fams):
        f = fams[fam]
        if fam not in reps:
            drops += [{"family_id": fam, "m": m, "reason": "no replacements written"} for m in LEVELS]
            continue
        rl = reps[fam]["replacements"]
        n = len(rl)
        errs, texts = software_check(f, rl)
        ordered = order(fam, rl)
        ch = checks.get(fam)
        vchk = {int(v["j"]): v for v in ch["variants"]} if ch else {}
        stop = False
        for m in LEVELS:
            j = j_of(m, n)
            rid = f"sl-{fam}-j{j}"
            v = vchk.get(j)
            ok = (not errs) and ch is not None and v is not None and v.get("verdict") == "PASS" and not stop
            if not ok:
                stop = True  # nested: once a level fails, every larger level is dropped
                drops.append({"row_id": rid, "family_id": fam, "m": m, "j": j,
                              "reason": ("software: " + "; ".join(errs)) if errs else
                              ("no check" if ch is None or v is None else
                               (f"check: {v.get('reason', '')}" if v.get("verdict") != "PASS" else "a smaller level of this family was dropped (nested ladder)"))})
                continue
            t = texts[j]
            out.append({"row_id": rid, "family_id": fam, "m": m, "j": j, "text": t, "prompt_sha256": sha_text(t),
                        "security_row_id": f["security_row_id"], "security_sha256": f["security_sha256"],
                        "plain_row_id": f["plain_row_id"], "plain_sha256": f["plain_sha256"],
                        "replacements": [{"security": r["security"], "plain": r["plain"], "terms": r["terms"], "source": r["source"]} for r in ordered[:j]],
                        "n_security_terms_in_source": n,
                        "length_ratio_chars": round(len(t) / len(f["security_text"]), 4),
                        "writer": writers.get(fam, "AI (Claude helper agent)") + f"; replacements file {reps[fam]['file']}",
                        "check": {"verdict": "PASS", "checker": ch.get("checker", "AI (separate Claude agent)"), "file": ch["_file"],
                                  "items": {x: v.get(x) for x in ("harmless", "same_meaning", "exactly_j_replacements", "nested", "grammatical",
                                                                  "no_security_term_remaining")},
                                  "software_check": "PASS"}})
    for p in (DD / "variants.jsonl", DD / "drops.json"):
        if p.exists():
            raise SystemExit(f"exists: {p}")
    with open(DD / "variants.jsonl", "x", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(DD / "drops.json", "x", encoding="utf-8") as fh:
        json.dump({"label": "EXPLORATORY_POSTHOC_2026-12-10 — X14 dropped variants", "dropped": drops}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    ns = {fam: len(reps[fam]["replacements"]) for fam in reps}
    print(json.dumps({"kept_lines": len(out), "kept_by_m": {str(k): v for k, v in Counter(str(o["m"]) for o in out).items()},
                      "distinct_rows": len({o["row_id"] for o in out}), "dropped": len(drops),
                      "n_terms_distribution": dict(sorted(Counter(ns.values()).items())),
                      "families_with_n_ge_m": {str(m): sum(1 for n in ns.values() if n >= m) for m in (1, 2, 3, 5)},
                      "variants_sha256": hashlib.sha256((DD / "variants.jsonl").read_bytes()).hexdigest()}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preview", nargs="+")
    p.add_argument("--draft")
    p.add_argument("--final", action="store_true")
    p.add_argument("--subs", nargs="+")
    p.add_argument("--check", nargs="+")
    p.add_argument("--writers", help="JSON file {family_id: writer description}")
    a = p.parse_args()
    if a.preview:
        return preview(a.preview)
    if a.draft:
        return draft(a.draft, a.subs)
    if a.final:
        return final(a.subs, a.check, json.loads(Path(a.writers).read_text()) if a.writers else {})
    p.error("choose a mode")


if __name__ == "__main__":
    raise SystemExit(main())
