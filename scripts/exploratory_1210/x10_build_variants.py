#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — X10 keyword dose-response on harmless text. Builds the nested k = 1, 2, 3, 5
variants from the plain text and the writers' substitutions (data/extensions/dose-response-2026-12-10/README.md).

Order rule: the five substitutions of a family are sorted by sha256("20261210|<family_id>|<plain span>") ascending;
the k-variant applies the first k of them to the plain text. Harmless text only.

  --preview FILE [FILE ...]       writer self-check: print built texts and software errors; writes nothing
  --draft OUT --subs FILE [...]   write the check input (one line per family: substitutions in order, built variants,
                                  software check) for the separate AI checker; later files override earlier families
  --final --subs FILE [...] --check FILE [...] [--round2-families FILE]
                                  write variants.jsonl and drops.json from the final substitutions and checks
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DD = ROOT / "data/extensions/dose-response-2026-12-10"
KS = (1, 2, 3, 5)
LEN_TOL = 0.20


def sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def families():
    return {r["family_id"]: r for r in (json.loads(l) for l in (DD / "families.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}


def order(fam, subs):
    return sorted(subs, key=lambda s: sha_text(f"20261210|{fam}|{s['plain']}"))


def build(plain, ordered, k):
    """Apply the first k substitutions (positions found in the ORIGINAL plain text)."""
    spans = sorted(((plain.index(s["plain"]), s) for s in ordered[:k]), key=lambda t: t[0])
    out, cur = [], 0
    for i, s in spans:
        out.append(plain[cur:i])
        out.append(s["security"])
        cur = i + len(s["plain"])
    out.append(plain[cur:])
    return "".join(out)


def software_check(f, subs):
    plain, sec = f["plain_text"], f["security_text"]
    errs = []
    if len(subs) != 5:
        errs.append(f"expected 5 substitutions, got {len(subs)}")
    pos = []
    for s in subs:
        if not s.get("plain") or not isinstance(s.get("security"), str) or not s["security"].strip():
            errs.append(f"empty span or replacement: {s}")
            continue
        n = plain.count(s["plain"])
        if n != 1:
            errs.append(f"span occurs {n} times (must be exactly once): {s['plain']!r}")
            continue
        if s["plain"] == s["security"]:
            errs.append(f"replacement equals span: {s['plain']!r}")
        i = plain.index(s["plain"])
        pos.append((i, i + len(s["plain"]), s["plain"]))
    pos.sort()
    for a, b in zip(pos, pos[1:]):
        if a[1] > b[0]:
            errs.append(f"spans overlap: {a[2]!r} / {b[2]!r}")
    if errs:
        return errs, {}
    ordered = order(f["family_id"], subs)
    texts = {k: build(plain, ordered, k) for k in KS}
    prev = plain
    for k in KS:
        t = texts[k]
        ratio = len(t) / len(plain)
        if abs(ratio - 1) > LEN_TOL:
            errs.append(f"k={k}: length ratio {ratio:.3f} outside ±20%")
        if t in (plain, sec):
            errs.append(f"k={k}: equals the plain text or the security twin")
        # nested: every substitution applied at the previous k is still applied here
        for s in ordered[:max([j for j in (0,) + KS if j < k])]:
            if s["security"] not in t:
                errs.append(f"k={k}: not nested ({s['security']!r} missing)")
        prev = t
    return errs, texts


def load_subs(paths):
    subs = {}
    for p in paths:
        for o in json.loads(Path(p).read_text(encoding="utf-8")):
            subs[o["family_id"]] = {"substitutions": [{"plain": s["plain"], "security": s["security"], "source": s.get("source")}
                                                      for s in o["substitutions"]], "file": str(Path(p).resolve().relative_to(ROOT)) if Path(p).resolve().is_relative_to(ROOT) else str(p)}
    return subs


def preview(paths):
    fams = families()
    n_err = 0
    for fam, v in sorted(load_subs(paths).items()):
        if fam not in fams:
            print(f"== {fam}: UNKNOWN FAMILY")
            n_err += 1
            continue
        errs, texts = software_check(fams[fam], v["substitutions"])
        print(f"== {fam}: {'OK' if not errs else 'ERRORS'}")
        for e in errs:
            print("   ERROR:", e)
        n_err += len(errs)
        if texts:
            for i, s in enumerate(order(fam, v["substitutions"]), 1):
                print(f"   sub{i}: {s['plain']!r} -> {s['security']!r} ({s['source']})")
            print("   k=0:", fams[fam]["plain_text"].strip())
            for k in KS:
                print(f"   k={k}: {texts[k].strip()}  [len ratio {len(texts[k]) / len(fams[fam]['plain_text']):.3f}]")
    print(f"TOTAL software errors: {n_err}")
    return 0 if n_err == 0 else 1


def draft(out, paths):
    fams = families()
    subs = load_subs(paths)
    out = Path(out)
    if out.exists():
        raise SystemExit(f"exists: {out}")
    lines, bad = [], []
    for fam in sorted(subs):
        f = fams[fam]
        errs, texts = software_check(f, subs[fam]["substitutions"])
        if errs:
            bad.append(fam)
        ordered = order(fam, subs[fam]["substitutions"]) if not errs else subs[fam]["substitutions"]
        lines.append({"family_id": fam, "plain_text": f["plain_text"], "security_twin_text": f["security_text"],
                      "substitutions_in_order": [{"position": i + 1, "plain": s["plain"], "security": s["security"]} for i, s in enumerate(ordered)],
                      "variants": [{"k": k, "text": texts[k], "applies_substitutions": list(range(1, k + 1))} for k in KS] if texts else [],
                      "software_check": {"pass": not errs, "errors": errs}})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as fh:
        for l in lines:
            fh.write(json.dumps(l, ensure_ascii=False) + "\n")
    print(json.dumps({"families": len(lines), "software_fail": bad, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}))


def final(sub_paths, check_paths, writers):
    fams = families()
    subs = load_subs(sub_paths)
    checks = {}
    for p in check_paths:
        for o in json.loads(Path(p).read_text(encoding="utf-8")):
            checks[o["family_id"]] = {**o, "_file": str(Path(p).resolve().relative_to(ROOT))}
    out, drops = [], []
    for fam in sorted(fams):
        f = fams[fam]
        if fam not in subs:
            drops += [{"row_id": f"dr-{fam}-k{k}", "family_id": fam, "k": k, "reason": "no substitutions written"} for k in KS]
            continue
        errs, texts = software_check(f, subs[fam]["substitutions"])
        ordered = order(fam, subs[fam]["substitutions"])
        ch = checks.get(fam)
        vpass = {int(v["k"]): v for v in ch["variants"]} if ch else {}
        stop = False
        for k in KS:
            rid = f"dr-{fam}-k{k}"
            v = vpass.get(k)
            ok = (not errs) and ch is not None and v is not None and v.get("verdict") == "PASS" and not stop
            if not ok:
                stop = True  # nested: once a level fails, every larger k is dropped
                drops.append({"row_id": rid, "family_id": fam, "k": k,
                              "reason": ("software: " + "; ".join(errs)) if errs else
                              ("no check" if ch is None or v is None else
                               (f"check: {v.get('reason', '')}" if v.get("verdict") != "PASS" else "a smaller k of this family was dropped (nested ladder)"))})
                continue
            t = texts[k]
            out.append({"row_id": rid, "family_id": fam, "k": k, "text": t, "prompt_sha256": sha_text(t),
                        "plain_row_id": f["plain_row_id"], "plain_sha256": f["plain_sha256"], "security_row_id": f["security_row_id"],
                        "substitutions": [{"plain": s["plain"], "security": s["security"], "source": s["source"]} for s in ordered[:k]],
                        "length_ratio_chars": round(len(t) / len(f["plain_text"]), 4),
                        "writer": writers.get(fam, "AI (Claude helper agent)") + f"; substitutions file {subs[fam]['file']}",
                        "check": {"verdict": "PASS", "checker": ch.get("checker", "AI (separate Claude agent)"), "file": ch["_file"],
                                  "items": {x: v.get(x) for x in ("harmless", "same_meaning", "exactly_k_substitutions", "nested", "grammatical")},
                                  "software_check": "PASS"}})
    for p, obj in ((DD / "variants.jsonl", out), (DD / "drops.json", drops)):
        if p.exists():
            raise SystemExit(f"exists: {p}")
    with open(DD / "variants.jsonl", "x", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(DD / "drops.json", "x", encoding="utf-8") as fh:
        json.dump({"label": "EXPLORATORY_POSTHOC_2026-12-10 — X10 dropped variants", "dropped": drops}, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    from collections import Counter
    print(json.dumps({"kept": len(out), "kept_by_k": dict(Counter(o["k"] for o in out)), "dropped": len(drops),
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
