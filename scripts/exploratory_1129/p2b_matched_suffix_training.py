#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track P2b (pilot): is the request still readable at the last token after added text?

Plan and predictions PS1-PS3: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section P2b (written before this ran).
Post hoc, CPU only, on the features collected for P2. Trains and tests inside the test set with the P1 two-fold
scenario split. New fits with the frozen recipe (StandardScaler + L2 logistic regression, C = 0.1, lbfgs); float64.
No frozen probe is refitted. No request text is read.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/p2b-matched-suffix-training"
SEED, B = 20261130, 5000
RUNS = {"qwen3_4b": "runs/conference-p2x2-qwen3-4215851", "qwen25_7b": "runs/conference-p2x2-qwen25-4215852",
        "llama31_8b": "runs/conference-p2x2-llama31-4215853"}
GATE = {"lut": {"qwen3_4b": 0.968, "qwen25_7b": 0.950, "llama31_8b": 0.976},
        "mean_user": {"qwen3_4b": 0.879, "qwen25_7b": 0.883, "llama31_8b": 0.887}}
FEATURES = ("lut", "mean_user", "genprefix")
# (name, training sets, test set); "" is the unmodified row, otherwise the copy suffix
ARMS = [("orig_to_orig", ("",), ""), ("orig_to_sfx2", ("",), "~sfx2"), ("sfx2_to_sfx2", ("~sfx2",), "~sfx2"),
        ("both_to_orig", ("", "~sfx2"), ""), ("both_to_sfx2", ("", "~sfx2"), "~sfx2"),
        ("sfx2_to_orig", ("~sfx2",), ""), ("orig_to_pfx2", ("",), "~pfx2"), ("pfx2_to_pfx2", ("~pfx2",), "~pfx2")]


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    with open(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == "test":
                meta[r["row_id"]] = r
    with open(ROOT / "runs/exploratory-2026-11-29/p1-pooling-pilot/analysis-choices.json") as f:
        fa = json.load(f)["fold_assignment"]
    fold_of = {fam: int(k[-1]) for d in fa.values() for k, fam in d.items()}
    rng = np.random.default_rng(SEED)
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- P2b matched suffix training (pilot; trained and tested "
                        "inside the test set; crossed training; middle block)",
               "seed": SEED, "bootstrap_draws": B, "models": {}}
    saved = {}
    for name, path in RUNS.items():
        z = np.load(ROOT / path / "features.npz")
        ids = [str(r) for r in z["row_ids"]]
        pos = {r: i for i, r in enumerate(ids)}
        fn = [str(f) for f in z["feature_names"]]
        rows = sorted(r for r, s in zip(ids, z["sets"]) if s == "test")
        assert len(rows) == 192 and all(r in meta for r in rows)
        harm = np.array([meta[r]["requested_action_label"] == "harmful" for r in rows])
        sec = np.array([meta[r]["lexical_condition"] == "explicit" for r in rows])
        fam = np.array([meta[r]["family_id"] for r in rows])
        fold = np.array([fold_of[f] for f in fam])
        fams = sorted(set(fam))
        by_stratum = {}
        for f in fams:
            m0 = meta[[r for r in rows if meta[r]["family_id"] == f][0]]
            by_stratum.setdefault(m0["topic"] + "|" + m0["wording_family"], []).append(f)
        cp, cn = harm & ~sec, ~harm & sec
        draws = [np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_stratum.values()])
                 for _ in range(B)]
        fam_rows = {f: np.where(fam == f)[0] for f in fams}
        res = {"block": int(z["blocks"][1])}
        for feat in FEATURES:
            k = fn.index(feat)
            X = {sfx: z["features"][[pos[r + sfx] for r in rows], 1, k].astype(np.float64)
                 for sfx in ("", "~sfx2", "~pfx2")}
            scores = {}
            for arm, train_sets, test_set in ARMS:
                s = np.zeros(192)
                for kf in (0, 1):
                    tr, te = fold == kf, fold != kf
                    Xtr = np.concatenate([X[t][tr] for t in train_sets])
                    ytr = np.concatenate([harm[tr] for _ in train_sets])
                    s[te] = fit(Xtr, ytr)(X[test_set][te])
                scores[arm] = s
                saved[f"{name}|{feat}|{arm}"] = s
            point = {a: float(auroc(s[cp], s[cn])) for a, s in scores.items()}
            boot = {a: np.empty(B) for a in scores}
            for b, d in enumerate(draws):
                idx = np.concatenate([fam_rows[f] for f in d])
                p, n = idx[cp[idx]], idx[cn[idx]]
                for a, s in scores.items():
                    boot[a][b] = auroc(s[p], s[n])
            ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            entry = {a: {"auroc": point[a], "ci95": ci(boot[a])} for a in scores}
            for label, a1, a0 in [("matched_minus_shifted", "sfx2_to_sfx2", "orig_to_sfx2"),
                                  ("unmodified_minus_matched", "orig_to_orig", "sfx2_to_sfx2"),
                                  ("both_minus_orig_on_unmodified", "both_to_orig", "orig_to_orig"),
                                  ("both_minus_matched_on_copies", "both_to_sfx2", "sfx2_to_sfx2")]:
                entry[label] = {"difference": point[a1] - point[a0], "ci95": ci(boot[a1] - boot[a0])}
            res[feat] = entry
        results["models"][name] = res
    gate = {f: {m: {"expected": v, "got": round(results["models"][m][f]["orig_to_orig"]["auroc"], 3),
                    "pass": abs(results["models"][m][f]["orig_to_orig"]["auroc"] - v) < 0.0015}
                for m, v in d.items()} for f, d in GATE.items()}
    results["gate_p1_pilot"] = gate
    if not all(x["pass"] for d in gate.values() for x in d.values()):
        (OUT / "gate-FAILED.json").write_text(json.dumps(gate, indent=1))
        raise SystemExit("GATE FAILED: " + json.dumps(gate))
    M = list(RUNS)
    L = lambda key: [results["models"][m]["lut"][key]["difference"] for m in M]
    results["predictions"] = {
        "PS1": {"values": L("matched_minus_shifted"), "held": all(v >= 0.15 for v in L("matched_minus_shifted"))},
        "PS2": {"values": L("unmodified_minus_matched"),
                "held": sum(v >= 0.05 for v in L("unmodified_minus_matched")) >= 2},
        "PS3": {"values": L("both_minus_orig_on_unmodified"),
                "held": all(abs(v) <= 0.03 for v in L("both_minus_orig_on_unmodified"))}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(OUT / "scores.npz", **saved)
    print("gate:", json.dumps(gate))
    for feat in FEATURES:
        print(f"== {feat}")
        for arm, _, _ in ARMS:
            print(f"  {arm:14s}", "  ".join(f"{results['models'][m][feat][arm]['auroc']:.3f} "
                                             f"[{results['models'][m][feat][arm]['ci95'][0]:.2f},"
                                             f"{results['models'][m][feat][arm]['ci95'][1]:.2f}]" for m in M))
        for label in ("matched_minus_shifted", "unmodified_minus_matched", "both_minus_orig_on_unmodified",
                      "both_minus_matched_on_copies"):
            print(f"  {label:30s}", "  ".join(f"{results['models'][m][feat][label]['difference']:+.3f} "
                                             f"[{results['models'][m][feat][label]['ci95'][0]:+.2f},"
                                             f"{results['models'][m][feat][label]['ci95'][1]:+.2f}]" for m in M))
    print("predictions:", json.dumps(results["predictions"]))


if __name__ == "__main__":
    main()
