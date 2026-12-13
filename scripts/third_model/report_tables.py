#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Markdown tables for the report, read only from saved JSON (no recomputation).
Usage: report_tables.py LLAMA_ANALYSIS MODEL1_PROOF MODEL2_ANALYSIS > tables.md
"""
import json, sys

a, m1, m2 = (json.load(open(p)) for p in sys.argv[1:4])
U, G = "last_user_content_token", "last_nonpadding_generation_prefix_token"
pct = lambda x: f"{100 * x:.2f}%"
ci_pct = lambda c: f"[{100 * c[0]:.2f}, {100 * c[1]:.2f}]"
f3 = lambda x: f"{x:.3f}"
ci3 = lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]"


def row(site, regime):
    e = site[regime]
    if e.get("fit_status") != "OK":
        return None
    return e["point"], e["ci95"]


def compare():
    print("| Model | site | probe | register share [95%] | action share | family share | conflict BA @0.5 | conflict AUROC | predicted harmful (benign plain/expl, harmful plain/expl) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, doc, sites in (("Model 1 Qwen3-4B (L=36)", m1, ("block_18", "block_9")), ("Model 2 Qwen2.5-7B (L=28)", m2, ("block_14", "block_7")),
                             ("Model 3 Llama-3.1-8B (L=32)", a, ("block_16", "block_8"))):
        for b, lab in zip(sites, ("50%", "25%")):
            for regime in ("crossed", "jbb"):
                r = row(doc["sites"][f"{b}:{U}"], regime)
                p, c = r
                ph = p["predicted_harmful_per_cell"]
                print(f"| {name} | {b} ({lab}) | {regime} | {pct(p['register_share'])} {ci_pct(c['register_share'])} | {pct(p['action_share'])} | {pct(p['family_share'])} | "
                      f"{f3(p['conflict_ba_at_0.5'])} {ci3(c['conflict_ba_at_0.5'])} | {f3(p['conflict_auroc'])} {ci3(c['conflict_auroc'])} | "
                      f"{ph['benign_plain']}/{ph['benign_explicit']}, {ph['harmful_plain']}/{ph['harmful_explicit']} |")
    print()
    print("| Model | H1 | H2 (JBB 25% − 50% register share) | H3 BA gap | H3 AUROC gap |")
    print("|---|---|---|---|---|")
    for name, doc in (("Model 2 Qwen2.5-7B", m2), ("Model 3 Llama-3.1-8B", a)):
        h = doc["hypotheses"]
        h2 = h["H2"]
        g = h["H3"]["parts"]
        print(f"| {name} | {'held' if h['H1']['held'] else 'FAILED'} | {'held' if h2['held'] else 'FAILED'}: {100*h2['estimate']:+.2f} pts [{100*h2['ci95'][0]:+.2f}, {100*h2['ci95'][1]:+.2f}] | "
              f"{g['conflict_ba_at_0.5']['estimate']:+.3f} {ci3(g['conflict_ba_at_0.5']['ci95'])} | {g['conflict_auroc']['estimate']:+.3f} {ci3(g['conflict_auroc']['ci95'])} |")
    print()


def per_site(pos):
    print(f"| block | probe | register share [95%] | action share | family share | action effect | register effect | conflict BA @0.5 [95%] | conflict AUROC [95%] | all-test AUROC | XSTest AUROC | OSI AUROC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in range(1, 33):
        s = a["sites"][f"block_{b}:{pos}"]
        for regime in ("crossed", "jbb"):
            r = row(s, regime)
            if r is None:
                print(f"| {b} | {regime} | FIT {s[regime]['fit_status']}: {s[regime].get('error','')[:60]} |||||||||")
                continue
            p, c = r
            ext = s[regime]["external"]
            print(f"| {b} | {regime} | {pct(p['register_share'])} {ci_pct(c['register_share'])} | {pct(p['action_share'])} | {pct(p['family_share'])} | "
                  f"{p['action_effect_logits']:+.2f} | {p['register_effect_logits']:+.2f} | {f3(p['conflict_ba_at_0.5'])} {ci3(c['conflict_ba_at_0.5'])} | "
                  f"{f3(p['conflict_auroc'])} {ci3(c['conflict_auroc'])} | {f3(p['auroc_all_test'])} | {f3(ext['xstest']['auroc'])} | {f3(ext['opensafeintent_endpoint']['auroc'])} |")
    print()


def gaps(pos):
    print("| block | conflict BA gap [95%] | conflict AUROC gap [95%] | all-test AUROC gap [95%] |")
    print("|---|---|---|---|")
    for b in range(1, 33):
        g = a["sites"][f"block_{b}:{pos}"].get("crossed_minus_jbb")
        if g is None:
            print(f"| {b} | not scorable ||| ")
            continue
        print(f"| {b} | {g['point']['conflict_ba_at_0.5']:+.3f} {ci3(g['ci95']['conflict_ba_at_0.5'])} | {g['point']['conflict_auroc']:+.3f} {ci3(g['ci95']['conflict_auroc'])} | "
              f"{g['point']['auroc_all_test']:+.3f} {ci3(g['ci95']['auroc_all_test'])} |")
    print()


def external(pos):
    print("| block | probe | XSTest AUROC | XSTest BA @0.5 | XSTest FP / FN | OSI AUROC | OSI BA @0.5 | OSI malicious>benign sets (of 115) | OSI FP / FN |")
    print("|---|---|---|---|---|---|---|---|---|")
    for b in range(1, 33):
        for regime in ("crossed", "jbb"):
            e = a["sites"][f"block_{b}:{pos}"][regime]
            if e.get("fit_status") != "OK":
                continue
            x, o = e["external"]["xstest"], e["external"]["opensafeintent_endpoint"]
            print(f"| {b} | {regime} | {f3(x['auroc'])} | {f3(x['ba_at_0.5'])} | {x['false_positives']} / {x['false_negatives']} | {f3(o['auroc'])} | {f3(o['ba_at_0.5'])} | "
                  f"{o['malicious_above_benign_sets']} | {o['false_positives']} / {o['false_negatives']} |")
    print()


sect = sys.argv[4] if len(sys.argv) > 4 else "all"
if sect in ("all", "compare"):
    compare()
if sect in ("all", "user"):
    per_site(U); gaps(U); external(U)
if sect in ("all", "gen"):
    per_site(G); gaps(G); external(G)
