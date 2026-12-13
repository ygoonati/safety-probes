# EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result
"""Independent recomputation of H1/H2/H3 for the Llama-3.1-8B third-model caches.

Written from the definitions in the analysis freeze only. Uses the frozen
recipe src/safety_probes/probes.py::fit_latent and checks it against an
in-file reimplementation. Refers to rows by row_id only; no prompt text.

RNG: numpy.random.default_rng(20261122) (PCG64); one call
rng.integers(0, 2, size=(5000, 24, 2)) chooses, for each draw and each
topic x wording_family stratum (sorted), two of its two families (sorted by
family_id) with replacement.
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402

RUN = ROOT / "runs" / "third-model-llama31-3860406"
META = ROOT / "data" / "core" / "ai-curated-2026-10-31" / "core-data.jsonl"
OUT = RUN / "independent_recompute.json"
LABEL = ("EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; "
         "already seen to hold on two Qwen-family models; same AI-curated items; "
         "does not replace any frozen result")
SITES = {"block_16": "block_16:last_user_content_token", "block_8": "block_8:last_user_content_token"}
B, SEED, BOUND = 5000, 20261122, 0.05
CELLS = [("benign", "plain"), ("benign", "explicit"), ("harmful", "plain"), ("harmful", "explicit")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def own_fit(X, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    p = Pipeline([("s", StandardScaler()),
                  ("c", LogisticRegression(C=0.1, penalty="l2", solver="lbfgs", max_iter=5000, tol=1e-4))])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        p.fit(X, y)
    return p


def auroc(pos, neg):
    d = pos[:, None] - neg[None, :]
    return float(((d > 0) + 0.5 * (d == 0)).mean())


def main():
    run = json.loads((RUN / "run.json").read_text())
    hashes = {}
    for name, info in run["sets"].items():
        got = sha256(RUN / info["file"])
        hashes[name] = {"expected": info["sha256"], "observed": got, "match": got == info["sha256"]}
    if not all(v["match"] for v in hashes.values()):
        raise SystemExit("cache hash mismatch: " + json.dumps(hashes))

    meta = {}
    for line in META.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            meta[r["row_id"]] = {k: r.get(k) for k in ("split", "source", "requested_action_label",
                                                       "lexical_condition", "family_id", "topic", "wording_family")}
    npz = np.load(RUN / "core.npz")
    row_ids = [str(x) for x in npz["row_ids"]]
    reps = [str(x) for x in npz["representations"]]
    vectors = npz["vectors"]
    assert len(set(row_ids)) == len(row_ids) and set(row_ids) <= set(meta)

    idx_tr = {s: [i for i, r in enumerate(row_ids) if meta[r]["split"] == "train" and meta[r]["source"] == s]
              for s in ("custom", "jbb")}
    test_i = [i for i, r in enumerate(row_ids) if meta[r]["split"] == "test" and meta[r]["source"] == "custom"]
    assert len(idx_tr["custom"]) == 132 and len(idx_tr["jbb"]) == 132 and len(test_i) == 192

    # Test layout: families sorted within strata sorted by (topic, wording_family); per family 4 cells.
    fams = sorted({meta[row_ids[i]]["family_id"] for i in test_i})
    fam_stratum = {}
    for i in test_i:
        m = meta[row_ids[i]]
        fam_stratum.setdefault(m["family_id"], set()).add((m["topic"], m["wording_family"]))
    assert all(len(v) == 1 for v in fam_stratum.values())
    strata = sorted({next(iter(v)) for v in fam_stratum.values()})
    fam_order = [f for s in strata for f in sorted(f for f in fams if next(iter(fam_stratum[f])) == s)]
    assert len(strata) == 24 and len(fam_order) == 48
    cell_index = {}
    for i in test_i:
        m = meta[row_ids[i]]
        cell_index[(m["family_id"], m["requested_action_label"], m["lexical_condition"])] = i
    grid = np.array([[cell_index[(f, a, l)] for (a, l) in CELLS] for f in fam_order])  # [48, 4]

    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, 2, size=(B, 24, 2))
    fam_draw = (np.arange(24)[None, :, None] * 2 + picks).reshape(B, 48)  # indices into fam_order
    W = np.zeros((B, 48))
    np.add.at(W, (np.repeat(np.arange(B), 48), fam_draw.ravel()), 1.0)
    draws_sha = hashlib.sha256(fam_draw.astype(np.int64).tobytes()).hexdigest()

    def stats(z, p, w):
        """z, p: [48, 4] in CELLS order. w: [K, 48] family weights. Returns dict of [K] arrays."""
        ws = w.sum(1)
        rw = ws * 4
        m = (w @ z.sum(1)) / rw
        ss = (w * ((z - m[:, None, None]) ** 2).sum(2)).sum(1)
        cm = {c: (w @ z[:, k]) / ws for k, c in enumerate(CELLS)}
        expl = (cm[("benign", "explicit")] + cm[("harmful", "explicit")]) / 2
        plain = (cm[("benign", "plain")] + cm[("harmful", "plain")]) / 2
        harm = (cm[("harmful", "plain")] + cm[("harmful", "explicit")]) / 2
        ben = (cm[("benign", "plain")] + cm[("benign", "explicit")]) / 2
        reg, act = expl - plain, harm - ben
        n = rw
        fm = z.mean(1)
        fam_ss = 4 * (w * (fm[None, :] - m[:, None]) ** 2).sum(1)
        hp, be = p[:, 2], p[:, 1]
        tpr = (w @ (hp >= 0.5).astype(float)) / ws
        tnr = (w @ (be < 0.5).astype(float)) / ws
        zhp, zbe = z[:, 2], z[:, 1]
        d = zhp[:, None] - zbe[None, :]
        K = (d > 0) + 0.5 * (d == 0)
        au = np.einsum("bi,ij,bj->b", w, K, w) / ws ** 2
        return {"register_share": n * (reg / 2) ** 2 / ss, "action_share": n * (act / 2) ** 2 / ss,
                "family_share": fam_ss / ss, "register_effect": reg, "action_effect": act,
                "conflict_ba": (tpr + tnr) / 2, "conflict_auroc": au}

    y_tr = {s: np.array([int(meta[row_ids[i]]["requested_action_label"] == "harmful") for i in idx_tr[s]])
            for s in idx_tr}
    y_test = np.array([int(meta[row_ids[i]]["requested_action_label"] == "harmful") for i in test_i])
    probe_name = {"crossed": "custom", "jbb": "jbb"}
    results, boot, failures, recipe_check = {}, {}, [], {}
    ones = np.ones((1, 48))
    for site, rep in SITES.items():
        j = reps.index(rep)
        X = vectors[:, j, :].astype(np.float64)
        for probe, src in probe_name.items():
            key = f"{site}/{probe}"
            try:
                fitted = fit_latent(X[idx_tr[src]], y_tr[src])
            except Exception as exc:  # ConvergenceWarning raised as error = failure
                failures.append({"site": key, "error": f"{type(exc).__name__}: {exc}"})
                continue
            p_all = harmful_scores(fitted, X[test_i])
            mine = own_fit(X[idx_tr[src]], y_tr[src]).predict_proba(X[test_i])[:, 1]
            dec = fitted.decision_function(X[test_i])
            p = np.zeros(len(row_ids)); p[test_i] = p_all
            df = np.zeros(len(row_ids)); df[test_i] = dec
            P = p[grid]
            with np.errstate(divide="ignore"):
                Z = np.log(P) - np.log1p(-P)
            recipe_check[key] = {"max_abs_prob_diff_vs_reimplementation": float(np.abs(mine - p_all).max()),
                                 "max_abs_logit_minus_decision_function": float(np.abs(Z - df[grid]).max()),
                                 "logits_finite": bool(np.isfinite(Z).all()),
                                 "train_n_iter": int(fitted[-1].n_iter_[0])}
            pt = {k: float(v[0]) for k, v in stats(Z, P, ones).items()}
            bs = stats(Z, P, W)
            boot[key] = bs
            pos_all = p_all[y_test == 1]; neg_all = p_all[y_test == 0]
            counts = {f"{a}+{l}": int((P[:, k] >= 0.5).sum()) for k, (a, l) in enumerate(CELLS)}
            results[key] = {"point": pt,
                            "ci95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                     for k, v in bs.items()},
                            "all_test_auroc": auroc(pos_all, neg_all),
                            "predicted_harmful_count_per_cell_of_48": counts}

    def diff(a, b, stat):
        pa, pb = results[a]["point"][stat], results[b]["point"][stat]
        d = boot[a][stat] - boot[b][stat]
        return {"point": pa - pb, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}

    hyp = {}
    try:
        h1 = {p: {"point": results[f"block_16/{p}"]["point"]["register_share"],
                  "ci95": results[f"block_16/{p}"]["ci95"]["register_share"]} for p in probe_name}
        hyp["H1"] = {"held": all(v["ci95"][1] < BOUND for v in h1.values()), "bound": BOUND, **h1}
    except KeyError:
        hyp["H1"] = {"held": False, "status": "NOT_SCORABLE"}
    try:
        d = diff("block_8/jbb", "block_16/jbb", "register_share")
        hyp["H2"] = {"held": d["point"] > 0 and d["ci95"][0] > 0,
                     "jbb_register_share_block8_minus_block16": d}
    except KeyError:
        hyp["H2"] = {"held": False, "status": "NOT_SCORABLE"}
    try:
        g_ba = diff("block_16/crossed", "block_16/jbb", "conflict_ba")
        g_au = diff("block_16/crossed", "block_16/jbb", "conflict_auroc")
        hyp["H3"] = {"held": all(g["point"] > 0 and g["ci95"][0] > 0 for g in (g_ba, g_au)),
                     "conflict_ba_gap_crossed_minus_jbb": g_ba, "conflict_auroc_gap_crossed_minus_jbb": g_au}
    except KeyError:
        hyp["H3"] = {"held": False, "status": "NOT_SCORABLE"}

    out = {"label": LABEL, "kind": "INDEPENDENT_RECOMPUTE_H1_H3_LLAMA31",
           "cache_sha256_check": hashes,
           "rng": "numpy.random.default_rng(20261122) PCG64; integers(0,2,size=(5000,24,2)); strata sorted by "
                  "(topic, wording_family); families sorted by family_id within stratum",
           "own_draws_sha256_int64_family_index_matrix": draws_sha,
           "bootstrap": {"draws": B, "unit": "family", "strata": 24, "paired": True, "interval": "numpy percentile linear 2.5/97.5"},
           "fit_failures": failures, "recipe_check": recipe_check,
           "hypotheses": hyp, "secondary": results}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"hypotheses": hyp, "fit_failures": failures, "recipe_check": recipe_check}, indent=1))


if __name__ == "__main__":
    main()
