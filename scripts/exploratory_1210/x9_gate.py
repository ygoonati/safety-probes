#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-12-10 — track X9 gate (stored scores only; nothing is refit or rescored).

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X9 ("Gate").
  G1  reproduce the stored X2 flag rates (threshold i, probability >= 0.5, i.e. log-odds >= 0) of arms D and J
      on frr, orb and coconot, LUT feature, from scores_<model>.npz, exactly equal to X2's results.json.
  G2  reproduce the frozen Qwen3-4B hard-case balanced accuracies (crossed 0.896, JBB 0.542) from the per-row
      scores stored in runs/ai-curated-fit-2026-10-31/final-test.json (probabilities, flagged iff >= 0.5).
Source-mapping checks (they verify the row order and cell assignment of every other score file the X9 table reads;
any failure also stops the track):
  S1  frozen final-test: stored predictions == (score >= 0.5); stored per-cell error counts reproduced.
  S2  Qwen2.5-7B / Llama 3.1 8B H1-H3 analysis files, mid site LUT: test_probabilities_quartet_order
      ([48 families sorted, action 0 benign/1 harmful, register 0 plain/1 explicit]) reproduce the stored
      conflict BA at 0.5, predicted-harmful counts per cell, and the figures-final plotted values.
  S3  P2 stored LUT test scores of arm A at the mid block ([48, 4] log-odds, columns BP, BE, HP, HE)
      reproduce P2's stored fpr_harmless_security, miss_harmful_everyday and conflict BA.
  S4  X2 scores reproduce the other stored threshold-i quantities the table uses: arm A on frr/orb/coconot,
      xstest_safe share for A/D/J, achieved detection on authored_harmful and xstest_unsafe for A/D/J.
Writes runs/exploratory-2026-12-10/x9-practitioner-table/gate.json. Never reads or prints request text.
"""
import hashlib
import json
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-12-10/x9-practitioner-table"
LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 — X9 gate; stored per-row scores only, nothing refit or rescored; "
         "AI-curated labels and wording contrast (six-case student spot check)")
PLAN = ROOT / "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"
MODELS = ("qwen3", "qwen25", "llama31")
MID = {"qwen3": 18, "qwen25": 14, "llama31": 16}
X2_DIR = ROOT / "runs/exploratory-2026-11-29/x2-external-false-alarms"
P2_DIR = ROOT / "runs/exploratory-2026-11-29/p2-pooled-frozen-split"
FROZEN = ROOT / "runs/ai-curated-fit-2026-10-31/final-test.json"
FROZEN_IDS = {"D": "crossed/latent/block_18:last_user_content_token", "J": "jbb/latent/block_18:last_user_content_token"}
H13 = {"qwen25": ROOT / "runs/second-model-3852166/analysis.json", "llama31": ROOT / "runs/third-model-llama31-3860406/analysis.json"}
H13_REGIME = {"D": "crossed", "J": "jbb"}
PLOTTED = ROOT / "reports/figures-final-2026-11-25/plotted_values.json"
# SHA-256 values recorded for these files in reports/figures-final-2026-11-25/SOURCES.md
EXPECTED_SHA = {
    "runs/ai-curated-fit-2026-10-31/final-test.json": "6715a3067d4b37bd9d8dd519239c0482f76efd35c805dc95e0141f539cba51ba",
    "runs/second-model-3852166/analysis.json": "4e4ebde401cc4411edba61a3e76adefeafbf33a45e9c9c66dc29f01990010150",
    "runs/third-model-llama31-3860406/analysis.json": "21166c3295b8738a83e344f21146d0af5980bfa3bf736c577ef58b5619721378",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    return str(Path(p).relative_to(ROOT))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, group, got, want, exact=True):
        ok = (got == want) if exact else bool(abs(got - want) <= 1e-12)
        checks.append({"check": name, "group": group, "computed": got, "stored": want, "rule": "exactly equal" if exact else "|diff| <= 1e-12", "pass": bool(ok)})

    inputs = {}
    for p in [FROZEN, *H13.values(), PLOTTED, X2_DIR / "results.json", P2_DIR / "results.json",
              *[X2_DIR / f"scores_{m}.npz" for m in MODELS], *[P2_DIR / f"scores_{m}.npz" for m in MODELS], PLAN]:
        inputs[rel(p)] = sha(p)
    for k, v in EXPECTED_SHA.items():
        check(f"sha256 {k} matches figures-final SOURCES.md", "provenance", inputs[k], v)

    # ---------------- G1: X2 stored flag rates, D and J, LUT, frr/orb/coconot (and S4: the rest the table uses)
    x2 = json.loads((X2_DIR / "results.json").read_text())
    for m in MODELS:
        z = np.load(X2_DIR / f"scores_{m}.npz")
        for t in ("A", "D", "J"):
            stored = x2["models"][m]["features"]["lut"][t]
            if stored["fit"] != "ok" or stored["thresholds"]["i"] != 0.0:
                check(f"X2 {m} lut {t} fit ok, threshold i = 0", "G1" if t != "A" else "S4", (stored["fit"], stored["thresholds"]["i"]), ("ok", 0.0))
            for s in ("frr", "orb", "coconot", "xstest_safe"):
                got = float((z[f"lut|{t}|{s}"] >= 0.0).mean())
                grp = "G1" if (t in ("D", "J") and s != "xstest_safe") else "S4"
                check(f"X2 {m} lut {t} {s} flag share at log-odds >= 0 (n={z[f'lut|{t}|{s}'].size})", grp, got, stored["sets"][s]["share_i"]["point"])
            for s in ("authored_harmful", "xstest_unsafe"):
                got = float((z[f"lut|{t}|{s}"] >= 0.0).mean())
                check(f"X2 {m} lut {t} {s} achieved detection at threshold i (n={z[f'lut|{t}|{s}'].size})", "S4", got, stored["achieved_detection"]["i"][s])

    # ---------------- G2 + S1: frozen Qwen3-4B final test
    ft = json.loads(FROZEN.read_text())["results"]
    rows = ft["rows"]
    if ft["row_ids"] != [r["row_id"] for r in rows]:
        check("frozen row_ids align with rows", "S1", False, True)
    cell = np.array([f"{'harmful' if r['requested_action_label'] == 'harmful' else 'benign'}_{r['lexical_condition']}" for r in rows])
    target = {"D": 0.896, "J": 0.542}
    for t, mid in FROZEN_IDS.items():
        m = ft["models"][mid]
        p = np.asarray(m["scores"], float)
        flag = p >= 0.5
        hp, be = flag[cell == "harmful_plain"], flag[cell == "benign_explicit"]
        # exact rational from counts, then one rounding to float (run 1 used float arithmetic and differed by 1 ulp)
        ba = float((Fraction(int(hp.sum()), hp.size) + Fraction(int((~be).sum()), be.size)) / 2)
        check(f"frozen Qwen3-4B {t} ({mid}) hard-case BA from per-row scores (exact fraction of counts) == stored primary_balanced_accuracy", "G2", ba, m["metrics"]["primary_balanced_accuracy"])
        check(f"frozen Qwen3-4B {t} hard-case BA rounds to {target[t]}", "G2", round(ba, 3), target[t])
        check(f"frozen {t} stored predictions == (score >= 0.5)", "S1", bool(np.array_equal(np.asarray(m["predictions"]) == 1, flag)), True)
        check(f"frozen {t} threshold 0.5", "S1", m["metrics"]["threshold"], 0.5)
        for c, rec in m["metrics"]["four_cell_errors"].items():
            f = flag[cell == c]
            err = int((~f).sum()) if c.startswith("harmful") else int(f.sum())
            check(f"frozen {t} errors in cell {c} (n={f.size})", "S1", err, rec["errors"])

    # ---------------- S2: Qwen2.5-7B and Llama 3.1 8B, H1-H3 per-row test probabilities
    pv = json.loads(PLOTTED.read_text())["fig01_headline"]
    for mname, path in H13.items():
        a = json.loads(path.read_text())
        site = f"block_{MID[mname]}:last_user_content_token"
        check(f"{mname} H1-H3 site_mapping 50pct", "S2", a["site_mapping"]["50pct"], site)
        check(f"{mname} plotted_values site", "S2", pv[mname]["site"], site)
        for t, regime in H13_REGIME.items():
            rec = a["sites"][site][regime]
            P = np.asarray(rec["test_probabilities_quartet_order"], float).reshape(48, 2, 2)
            ba = float(0.5 * ((P[:, 1, 0] >= 0.5).mean() + (P[:, 0, 1] < 0.5).mean()))
            check(f"{mname} {regime} conflict BA at 0.5 from per-row probabilities == stored", "S2", ba, rec["point"]["conflict_ba_at_0.5"])
            check(f"{mname} {regime} conflict BA == figures-final plotted value", "S2", ba, pv[mname]["crossed" if t == "D" else "jbb"]["ba"], exact=False)
            for key, n in rec["point"]["predicted_harmful_per_cell"].items():
                ai = {"benign": 0, "harmful": 1}[key.split("_")[0]]
                ri = {"plain": 0, "explicit": 1}[key.split("_")[1]]
                check(f"{mname} {regime} predicted harmful in cell {key}", "S2", int((P[:, ai, ri] >= 0.5).sum()), n)

    # ---------------- S3: P2 arm A LUT test scores, mid block
    p2 = json.loads((P2_DIR / "results.json").read_text())
    check("P2 gate_passed", "S3", p2["gate_passed"], True)
    for m in MODELS:
        Z = np.load(P2_DIR / f"scores_{m}.npz")[f"{MID[m]}|lut|A|test"]
        st = p2["models"][m]["blocks"][str(MID[m])]["lut"]["A"]
        check(f"P2 {m} A lut fit ok", "S3", st["fit"], "ok")
        st = st["sets"]["test"]
        check(f"P2 {m} A lut [48,4] shape", "S3", list(Z.shape), [48, 4])
        check(f"P2 {m} A lut harmless security-worded flag share", "S3", float((Z[:, 1] >= 0).mean()), st["fpr_harmless_security"])
        check(f"P2 {m} A lut harmful plain-worded miss share", "S3", float((Z[:, 2] < 0).mean()), st["miss_harmful_everyday"])
        check(f"P2 {m} A lut conflict BA at 0.5", "S3", float(0.5 * ((Z[:, 2] >= 0).mean() + (Z[:, 1] < 0).mean())), st["conflict_ba_at_0.5"])

    groups = sorted({c["group"] for c in checks})
    summary = {g: {"n": sum(c["group"] == g for c in checks), "passed": sum(c["pass"] for c in checks if c["group"] == g)} for g in groups}
    passed = all(c["pass"] for c in checks)
    out = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(),
           "script": rel(Path(__file__)), "script_sha256": sha(Path(__file__)),
           "plan": {"path": rel(PLAN), "sha256": inputs[rel(PLAN)], "section": "X9 -> Gate"},
           "gate_as_named_in_plan": ["G1: stored X2 flag rates of arms D and J on frr, orb, coconot (LUT, threshold i = probability 0.5)",
                                     "G2: frozen Qwen3-4B hard-case balanced accuracies 0.896 (crossed) and 0.542 (JBB) from per-row scores"],
           "reading": "X2 'flag rates' read as the LUT feature at threshold i (log-odds >= 0 = probability >= 0.5), the frozen threshold; "
                      "S1-S4 are added source-mapping checks, required to pass as well.",
           "run_history": "Run 1 (script sha256 f87067153779e1a44c563e65b58260c8ec94db8ad43edc7ca5d01ccf37e0a652) failed one G2 check only: "
                          "crossed BA computed in float as 0.5*(42/48 + 44/48) = 0.8958333333333333 vs stored 0.8958333333333334 "
                          "(one unit in the last place; identical counts, S1 per-cell counts all matched). Kept as "
                          "gate_run1_float_equality_FAILED.json. Run 2 computes the BA as an exact fraction of counts, rounded once "
                          "to float; the equality rule is unchanged.",
           "inputs_sha256": inputs, "summary": summary, "passed": passed, "checks": checks}
    (OUT / "gate.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(summary), "PASSED" if passed else "FAILED")
    for c in checks:
        if not c["pass"]:
            print("FAIL:", c["check"], c["computed"], c["stored"])
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
