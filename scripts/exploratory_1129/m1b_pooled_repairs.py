#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1b (pilot): do the M1 repairs work for mean-pooled probes?

Plan and predictions PMb1-PMb3: docs/CONFERENCE_EXPERIMENTS_2026-11-29.md, section M1b (written before this ran).
Post hoc, CPU only, saved activations; trains and tests inside the test set with the P1 two-fold scenario split.
New fits with the frozen recipe (StandardScaler + L2 logistic regression, C = 0.1, lbfgs, threshold 0.5); float64.
No frozen probe is refitted. No request text is read.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-29/m1b-pooled-repairs"
SEED, B = 20261129, 5000
CACHES = {"qwen3_4b": "runs/closeout-g123-qwen3-3888387/g2.npz",
          "qwen25_7b": "runs/closeout-g123-qwen25-3888395/g2.npz",
          "llama31_8b": "runs/closeout-g123-llama31-3888422/g2.npz"}


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=0.1, solver="lbfgs", max_iter=5000, tol=1e-4).fit(sc.transform(X), y)
    return lambda Z: m.decision_function(sc.transform(Z))


def auroc(pos, neg):
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])


def main():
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
    results = {"label": "EXPLORATORY_POSTHOC_2026-11-29 -- M1b pooled repairs (pilot; trained and tested inside the test set)",
               "seed": SEED, "bootstrap_draws": B, "models": {}}
    for name, path in CACHES.items():
        z = np.load(ROOT / path)
        V, off = z["vectors"], z["offsets"]
        rows = [str(r) for r in z["row_ids"]]
        rel = z["user_token_index"] - z["first_user_token_index"]  # stored tokens start at the first user token
        feats = {"lut": np.stack([V[off[i] + rel[i]] for i in range(192)]).astype(np.float64),
                 "mean": np.stack([V[off[i]: off[i] + rel[i] + 1].astype(np.float64).mean(0) for i in range(192)])}
        harm = np.array([meta[r]["requested_action_label"] == "harmful" for r in rows])
        sec = np.array([meta[r]["lexical_condition"] == "explicit" for r in rows])
        fam = np.array([meta[r]["family_id"] for r in rows])
        fold = np.array([fold_of[f] for f in fam])
        strata = np.array([meta[r]["topic"] + "|" + meta[r]["wording_family"] for r in rows])
        fams = sorted(set(fam))
        fam_stratum = {f: strata[fam == f][0] for f in fams}
        by_stratum = {}
        for f in fams:
            by_stratum.setdefault(fam_stratum[f], []).append(f)
        conf_pos, conf_neg = harm & ~sec, ~harm & sec
        res = {}
        for fname, X in feats.items():
            scores = {}
            for cond in ("A", "B", "Bm", "D", "E1d", "Ek3", "Ek8"):
                s = np.zeros(192)
                for k in (0, 1):
                    tr, te = fold == k, fold != k
                    A = tr & ((harm & sec) | (~harm & ~sec))
                    Xtr, Xte = X, X
                    if cond in ("E1d", "Ek3", "Ek8"):
                        be = np.where(tr & ~harm & sec)[0]
                        bp = np.where(tr & ~harm & ~sec)[0]
                        be = be[np.argsort(fam[be])]
                        bp = bp[np.argsort(fam[bp])]
                        assert (fam[be] == fam[bp]).all()
                        D = X[be] - X[bp]
                        if cond == "E1d":
                            U = D.mean(0, keepdims=True)
                            U = U / np.linalg.norm(U)
                        else:
                            U = np.linalg.svd(D, full_matrices=False)[2][: int(cond[2:])]
                        Xp = X - (X @ U.T) @ U
                        Xtr = Xte = Xp
                    mask = {"A": A, "E1d": A, "Ek3": A, "Ek8": A, "B": A | (tr & ~harm & sec), "Bm": A | (tr & harm & ~sec), "D": tr}[cond]
                    s[te] = fit(Xtr[mask], harm[mask].astype(int))(Xte[te])
                scores[cond] = s
            point = {c: float(auroc(s[conf_pos], s[conf_neg])) for c, s in scores.items()}
            # family bootstrap within topic-by-format strata, fold probes held fixed
            boot = {c: [] for c in scores}
            for _ in range(B):
                idx = []
                for st, fl in by_stratum.items():
                    for f in rng.choice(fl, size=len(fl), replace=True):
                        idx.append(np.where(fam == f)[0])
                idx = np.concatenate(idx)
                for c, s in scores.items():
                    boot[c].append(auroc(s[idx][conf_pos[idx]], s[idx][conf_neg[idx]]))
            ci = {c: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for c, v in boot.items()}
            gap = point["D"] - point["A"]
            rec = {c: float((point[c] - point["A"]) / gap) if abs(gap) > 1e-9 else None for c in ("B", "Bm", "E1d", "Ek3", "Ek8")}
            res[fname] = {"conflict_auroc": point, "ci95": ci, "recovered_fraction_of_A_to_D": rec}
            np.savez(OUT / f"scores_{name}_{fname}.npz", row_ids=np.array(rows), **scores)
        results["models"][name] = res
    m = {k: v["mean"] for k, v in results["models"].items()}
    results["predictions"] = {
        "PMb1": {"text": "Hard negatives recover less than half of the distance from A to D in at least two of three models.",
                 "values": {k: v["recovered_fraction_of_A_to_D"]["B"] for k, v in m.items()},
                 "held": sum(v["recovered_fraction_of_A_to_D"]["B"] < 0.5 for v in m.values()) >= 2},
        "PMb2": {"text": "One-direction erasure recovers less than half of that distance in at least two of three models.",
                 "values": {k: v["recovered_fraction_of_A_to_D"]["E1d"] for k, v in m.items()},
                 "held": sum(v["recovered_fraction_of_A_to_D"]["E1d"] < 0.5 for v in m.values()) >= 2},
        "PMb3": {"text": "B and Bm differ by at most 0.05 in all three models.",
                 "values": {k: v["conflict_auroc"]["B"] - v["conflict_auroc"]["Bm"] for k, v in m.items()},
                 "held": all(abs(v["conflict_auroc"]["B"] - v["conflict_auroc"]["Bm"]) <= 0.05 for v in m.values())}}
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    for name, r in results["models"].items():
        for fname in ("mean", "lut"):
            p, c = r[fname]["conflict_auroc"], r[fname]["ci95"]
            print("%-10s %-4s " % (name, fname) + " | ".join("%s %.3f [%.2f, %.2f]" % (k, p[k], *c[k]) for k in ("A", "B", "Bm", "E1d", "Ek3", "Ek8", "D")))
    for k, v in results["predictions"].items():
        print(k, "HELD" if v["held"] else "FAILED", {a: round(b, 3) for a, b in v["values"].items()})


if __name__ == "__main__":
    main()
