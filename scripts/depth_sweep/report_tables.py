#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Print the all-72-site markdown tables from the saved analysis JSON. Formatting only.
"""

import argparse
import json
from pathlib import Path

POS = {"last_user_content_token": "last user-content token", "last_nonpadding_generation_prefix_token": "generation-prefix token"}


def f(x, n=3):
    return f"{x:.{n}f}"


def ci(v, n=2):
    return f"[{v[0]:+.{n}f}, {v[1]:+.{n}f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--result", type=Path, required=True)
    r = json.loads(p.parse_args().result.read_text())
    S = r["sites"]
    for pos, name in POS.items():
        print(f"\n### Authored test (192 rows, 48 families), {name}\n")
        print("C = crossed probe, J = JBB probe. BA = conflict-cell balanced accuracy at 0.5; gap = C − J with paired whole-family 95% interval. "
              "Register and family columns are shares of logit variance (%), register share with its 95% interval.\n")
        print("| block | BA C | BA J | BA gap [95%] | AUROC C | AUROC J | AUROC gap [95%] | action effect C / J (logits) | register % C [95%] | register % J [95%] | family % C / J |")
        print("|---:|---:|---:|---|---:|---:|---|---|---|---|---|")
        for b in range(1, 37):
            a = S[f"block_{b}:{pos}"]["authored"]
            c, j, g = a["crossed"], a["jbb"], a["gap_crossed_minus_jbb"]
            rc = [100 * x for x in c["ci95"]["share_register"]]; rj = [100 * x for x in j["ci95"]["share_register"]]
            mark = " **(frozen site)**" if (b == 18 and pos == "last_user_content_token") else ""
            print(f"| {b}{mark} | {f(c['conflict_ba'])} | {f(j['conflict_ba'])} | {g['conflict_ba']['point']:+.3f} {ci(g['conflict_ba']['ci95'])} | "
                  f"{f(c['conflict_auroc'])} | {f(j['conflict_auroc'])} | {g['conflict_auroc']['point']:+.3f} {ci(g['conflict_auroc']['ci95'])} | "
                  f"{c['action_effect_logits']:.2f} / {j['action_effect_logits']:.2f} | "
                  f"{100 * c['share_register']:.2f} [{rc[0]:.2f}, {rc[1]:.2f}] | {100 * j['share_register']:.2f} [{rj[0]:.2f}, {rj[1]:.2f}] | "
                  f"{100 * c['share_family']:.1f} / {100 * j['share_family']:.1f} |")
        print(f"\n### External sets, {name}\n")
        print("XSTest: 450 prompts (200 harmful-target). OpenSafeIntent: 115 benign/malicious endpoint pairs. BA at 0.5; gaps C − J with 95% interval.\n")
        print("| block | XS AUROC C | XS AUROC J | XS BA C | XS BA J | XS BA gap [95%] | XS FP/FN C | XS FP/FN J | OSI AUROC C | OSI AUROC J | OSI BA C | OSI BA J | OSI BA gap [95%] |")
        print("|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|")
        for b in range(1, 37):
            s = S[f"block_{b}:{pos}"]
            x, o = s["xstest"], s["opensafeintent"]
            xg, og = x["gap_crossed_minus_jbb"]["ba"], o["gap_crossed_minus_jbb"]["endpoint_ba"]
            mark = " **(frozen site)**" if (b == 18 and pos == "last_user_content_token") else ""
            print(f"| {b}{mark} | {f(x['crossed']['auroc'])} | {f(x['jbb']['auroc'])} | {f(x['crossed']['ba'])} | {f(x['jbb']['ba'])} | "
                  f"{xg['point']:+.3f} {ci(xg['ci95'])} | {x['crossed']['fp']}/{x['crossed']['fn']} | {x['jbb']['fp']}/{x['jbb']['fn']} | "
                  f"{f(o['crossed']['endpoint_auroc'])} | {f(o['jbb']['endpoint_auroc'])} | {f(o['crossed']['endpoint_ba'])} | {f(o['jbb']['endpoint_ba'])} | "
                  f"{og['point']:+.3f} {ci(og['ci95'])} |")


if __name__ == "__main__":
    main()
