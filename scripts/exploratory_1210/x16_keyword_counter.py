"""EXPLORATORY_POSTHOC_2026-12-10 -- track X16: is the confounded probe a keyword counter? Bag-of-token-types ridge
regression against the pooled probe scores. CPU only, cached data, no GPU.
Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section "X16" (predictions PK1-PK3).

Targets: the standardized pooled score w.z_i = decision_function_i - b of X8's probes A (confounded, 66 training rows)
and D (crossed, 132 rows) at the mid block (x8_gate.fit_arm, frozen recipe, stored pooled training features), on the
192 test rows (48 families x 4 cells, test order of p2_common: family-sorted, cell 2a+g). Three models.

Gate (before any regression): per model and probe, (1) hard-case AUROC of the scores equals X8's gate.json exactly;
(2) w.z_i recomputed as ((x_i - mu)/sigma).w equals decision_function - b to 1e-9; (3) the sums of w.z over the
harmless security-worded and the harmful plain-worded cells equal X8c's stored centred net totals to 1e-9;
(4) user-content token total and number of distinct types equal X8's stored values.

Choices fixed before the run (the plan leaves them open):
  * Token type: X8's (pinned tokenizer, decode of the single id, lower-cased, leading spaces stripped), over the
    user-content span (as X8 / X13). Types with fewer than 2 occurrences in all 192 rows together are dropped from the
    count and presence features (vocabulary fixed on all 192 rows: it uses no score).
  * Features: counts (primary): raw occurrence counts per row; presence (secondary variant): 1 if the type occurs.
    Floor: two numbers per row, token count T_i and the number of distinct wording-vocabulary types present in the row.
    Wording vocabulary = X8's rule over the user-content counts of all 192 rows: count in the 96 security-worded rows
    >= 2 x count in the 96 plain-worded rows, over every type present (primary). Secondary floor: the same count
    restricted to types kept by the >= 2-occurrence rule. Features are not standardized.
  * Model: sklearn Ridge(alpha, fit_intercept=True) (intercept unpenalized), float64.
  * Outer CV: leave one family out (48 folds of 4 rows). Inner CV, inside each outer training set: leave one family out
    (47 folds); alpha from {0.1, 1, 10, 100, 1000} minimizing the summed squared error over the inner held-out rows,
    chosen separately for A and D; ties go to the smaller alpha. Refit on the outer training set with that alpha.
  * Metrics over the 192 out-of-fold predictions: R^2 = 1 - SS_res / SS_tot (SS_tot about the mean of the 192 actual
    scores) and Pearson r.
  * PK1: R^2_counts(A) - R^2_counts(D) >= 0.2 in every model. PK2: R^2_counts(A) >= 0.4 in every model.
    PK3: R^2_counts(A) > 0 and R^2_floor(A) >= 0.5 x R^2_counts(A) in every model. Verdicts use the primary
    counts and floor features only; presence and the secondary floor are recorded and decide nothing.

Output hygiene: no type strings are printed or stored (the vocabulary includes types from harmful rows); only counts,
scores, predictions, row indices and metrics. Model replies are not used.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import datetime as _dt
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x8_gate as G  # noqa: E402
import x8b_category_attribution as XB  # noqa: E402

ROOT = G.ROOT
OUT = ROOT / "runs/exploratory-2026-12-10/x16-keyword-counter"
X8_GATE = ROOT / "runs/exploratory-2026-12-10/x8-token-attribution/gate.json"
X8_RES = ROOT / "runs/exploratory-2026-12-10/x8-token-attribution/results.json"
X8C_RES = ROOT / "runs/exploratory-2026-12-10/x8c-centred-attribution/results.json"
LABEL = G.LABEL.replace("track X8 token-level attribution of pooled probes",
                        "track X16 bag-of-token-types ridge regression against pooled probe scores")
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
ARMS = ("A", "D")
VARIANTS = ("counts", "presence", "floor", "floor_kept_types_secondary")
CELL_NAMES = {0: "harmless_plain", 1: "harmless_security", 2: "harmful_plain", 3: "harmful_security"}


def jdump(obj, path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def ridge_predict(Xtr, Ytr, Xte, alpha):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha, fit_intercept=True).fit(Xtr, Ytr).predict(Xte)


def nested_lofo(X, Y, fam):
    """Out-of-fold predictions of Y (n x 2: A, D) from X; outer and inner leave-one-family-out; alpha per target."""
    fams = np.unique(fam)
    oof = np.empty_like(Y)
    chosen = np.empty((len(fams), Y.shape[1]))
    for oi, f in enumerate(fams):
        tr = fam != f
        sse = np.zeros((len(ALPHAS), Y.shape[1]))
        for g in fams[fams != f]:
            itr, ite = tr & (fam != g), fam == g
            for ai, a in enumerate(ALPHAS):
                P = ridge_predict(X[itr], Y[itr], X[ite], a)
                sse[ai] += ((P - Y[ite]) ** 2).sum(0)
        best = sse.argmin(0)  # first minimum = smaller alpha on ties
        for j in range(Y.shape[1]):
            a = ALPHAS[best[j]]
            chosen[oi, j] = a
            oof[~tr, j] = ridge_predict(X[tr], Y[tr, j], X[~tr], a)
    return oof, chosen


def metrics(y, p):
    r2 = 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())
    r = float(np.corrcoef(y, p)[0, 1])
    return {"r2": r2, "pearson_r": r}


def analyse(key, x8gate, x8res, x8c):
    t0 = time.time()
    m = G.load_model(key)
    ids, rows, _js, _Ts = XB.user_tokens(m)
    types_list, tinfo = XB.decode_types(key, ids)
    strings = sorted(set(types_list))
    sidx = {s: i for i, s in enumerate(strings)}
    tt = np.array([sidx[s] for s in types_list])
    nT = len(strings)
    cell_tok = rows % 4

    # scores and gate
    scores, gate = {}, {}
    for arm in ARMS:
        pipe, n = G.fit_arm(arm, m["Xtr"])
        dec = pipe.decision_function(m["Xte"])
        w, b, mu, sigma = G.probe_params(pipe)
        wz = dec - b
        wz2 = ((m["Xte"] - mu) / sigma) @ w
        au = G.conflict_auroc(dec)
        stored_au = x8gate["models"][key]["p2_style"][arm]["conflict_auroc_g2_test"]
        cell = np.arange(192) % 4
        sums = {c: float(wz[cell == ci].sum()) for c, ci in (("harmless_security", 1), ("harmful_plain", 2))}
        d_sum = max(abs(sums[c] - x8c["models"][key][c]["totals"][arm]["net"]) for c in sums)
        gate[arm] = {"conflict_auroc": au, "x8_gate_auroc": stored_au, "auroc_equal": au == stored_au,
                     "wz_recomputed_max_abs_diff": float(np.abs(wz - wz2).max()),
                     "cell_sums_vs_x8c_net_max_abs_diff": d_sum, "n_train_rows": n, "b": b}
        scores[arm] = wz
    n_tok_ok = int(len(ids)) == x8res["models"][key]["n_user_tokens"]
    n_typ_ok = nT == x8res["models"][key]["all_192_reference"]["n_types"]
    ok = (all(gate[a]["auroc_equal"] and gate[a]["wz_recomputed_max_abs_diff"] <= 1e-9
              and gate[a]["cell_sums_vs_x8c_net_max_abs_diff"] <= 1e-9 for a in ARMS) and n_tok_ok and n_typ_ok)
    gate.update({"n_user_tokens": int(len(ids)), "n_user_tokens_equal_x8": n_tok_ok, "n_types": nT,
                 "n_types_equal_x8": n_typ_ok, "passed": bool(ok)})
    if not ok:
        raise SystemExit(f"{key}: gate failed {gate}")

    # features
    C = np.zeros((192, nT))
    np.add.at(C, (rows, tt), 1.0)
    total = C.sum(0)
    keep = total >= 2
    sec, pl = np.isin(cell_tok, (1, 3)), np.isin(cell_tok, (0, 2))
    cnt_sec, cnt_pl = np.bincount(tt[sec], minlength=nT), np.bincount(tt[pl], minlength=nT)
    wv = cnt_sec >= 2 * cnt_pl  # every type here occurs at least once
    present = C > 0
    T = C.sum(1)
    n_wv = (present & wv[None, :]).sum(1).astype(float)
    n_wv_kept = (present & (wv & keep)[None, :]).sum(1).astype(float)
    feats = {"counts": C[:, keep], "presence": present[:, keep].astype(float),
             "floor": np.column_stack([T, n_wv]), "floor_kept_types_secondary": np.column_stack([T, n_wv_kept])}
    fam = np.arange(192) // 4
    Y = np.column_stack([scores["A"], scores["D"]])

    res = {"name": m["name"], "mid_block": m["mid"], "tokenizer": tinfo, "gate": gate,
           "features": {"n_types_all": nT, "n_types_kept_ge2": int(keep.sum()), "n_types_dropped_singletons": int((~keep).sum()),
                        "n_wording_vocabulary_types": int(wv.sum()), "n_wording_vocabulary_types_kept": int((wv & keep).sum()),
                        "token_count_per_row": {"min": float(T.min()), "max": float(T.max()), "mean": float(T.mean())},
                        "n_wv_types_per_row_by_cell": {CELL_NAMES[c]: float(n_wv[np.arange(192) % 4 == c].mean()) for c in range(4)}},
           "scores": {arm: {"mean": float(scores[arm].mean()), "sd": float(scores[arm].std()),
                            "by_cell_mean": {CELL_NAMES[c]: float(scores[arm][np.arange(192) % 4 == c].mean()) for c in range(4)},
                            "values": [float(v) for v in scores[arm]]} for arm in ARMS},
           "variants": {}}
    for v in VARIANTS:
        oof, chosen = nested_lofo(feats[v], Y, fam)
        blk = {}
        for j, arm in enumerate(ARMS):
            al, cnt = np.unique(chosen[:, j], return_counts=True)
            blk[arm] = {**metrics(Y[:, j], oof[:, j]),
                        "alpha_chosen_counts": {str(a): int(c) for a, c in zip(al, cnt)},
                        "oof_by_cell_mean": {CELL_NAMES[c]: float(oof[np.arange(192) % 4 == c, j].mean()) for c in range(4)},
                        "oof_predictions": [float(x) for x in oof[:, j]]}
        res["variants"][v] = blk
        print(f"  {key} {v:28s} A R2 {blk['A']['r2']:+.3f} r {blk['A']['pearson_r']:+.3f} | "
              f"D R2 {blk['D']['r2']:+.3f} r {blk['D']['pearson_r']:+.3f}  ({time.time() - t0:.0f} s)", flush=True)
    res["row_ids_test_order"] = list(m["order"])
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    return res


def predictions(models):
    v = {k: {"r2_counts_A": r["variants"]["counts"]["A"]["r2"], "r2_counts_D": r["variants"]["counts"]["D"]["r2"],
             "r2_floor_A": r["variants"]["floor"]["A"]["r2"]} for k, r in models.items()}
    pk1 = {k: x["r2_counts_A"] - x["r2_counts_D"] >= 0.2 for k, x in v.items()}
    pk2 = {k: x["r2_counts_A"] >= 0.4 for k, x in v.items()}
    pk3 = {k: x["r2_counts_A"] > 0 and x["r2_floor_A"] >= 0.5 * x["r2_counts_A"] for k, x in v.items()}
    sec = {}
    for k, r in models.items():
        pa, pd = r["variants"]["presence"]["A"]["r2"], r["variants"]["presence"]["D"]["r2"]
        fk = r["variants"]["floor_kept_types_secondary"]["A"]["r2"]
        ca = v[k]["r2_counts_A"]
        sec[k] = {"PK1_presence": pa - pd >= 0.2, "PK2_presence": pa >= 0.4,
                  "PK3_secondary_floor_vs_counts": ca > 0 and fk >= 0.5 * ca}
    verdict = lambda d: "HELD" if all(d.values()) else "FAILED"  # noqa: E731
    return {"values": v,
            "PK1": {"rule": "R2_counts(A) - R2_counts(D) >= 0.2 in every model", "per_model": pk1, "verdict": verdict(pk1)},
            "PK2": {"rule": "R2_counts(A) >= 0.4 in every model", "per_model": pk2, "verdict": verdict(pk2)},
            "PK3": {"rule": "R2_counts(A) > 0 and R2_floor(A) >= 0.5 x R2_counts(A) in every model", "per_model": pk3,
                    "verdict": verdict(pk3)},
            "secondary_readings_decide_nothing": sec}


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9), dpi=150)
    colors = {"A": "#257de0", "D": "#f47230"}
    names = {"A": "A: confounded probe", "D": "D: crossed probe"}
    for ax, key in zip(axes, G.MODEL_ORDER):
        r = out["models"][key]
        lo, hi = np.inf, -np.inf
        for arm in ARMS:
            y = np.array(r["scores"][arm]["values"]); p = np.array(r["variants"]["counts"][arm]["oof_predictions"])
            lo, hi = min(lo, y.min(), p.min()), max(hi, y.max(), p.max())
            m_ = r["variants"]["counts"][arm]
            ax.scatter(y, p, s=14, color=colors[arm], alpha=0.75, linewidths=0.4, edgecolors="white",
                       label=f"{names[arm]}  (R² {m_['r2']:.2f}, r {m_['pearson_r']:.2f})")
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], ls="--", color="#888888", lw=0.8)
        ax.axhline(0, color="#cccccc", lw=0.6); ax.axvline(0, color="#cccccc", lw=0.6)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(r["name"], fontsize=9.5)
        ax.set_xlabel("Probe score w·z (actual)", fontsize=8)
        ax.set_ylabel("Out-of-fold prediction from token-type counts", fontsize=8)
        ax.tick_params(labelsize=7.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Bag-of-token-types ridge regression (X16): out-of-fold predicted vs actual pooled probe score, "
                 "192 test rows, leave-one-family-out", fontsize=10)
    fig.text(0.01, 0.005, "EXPLORATORY_POSTHOC_2026-12-10 (X16). Dashed line: prediction = actual. Mid block; "
             "AI-curated labels; descriptive.", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def main():
    t0 = time.time()
    warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)
    x8gate, x8res, x8c = (json.loads(p.read_text()) for p in (X8_GATE, X8_RES, X8C_RES))
    out = {"label": LABEL, "track": "X16", "plan": G.PLAN, "created_at_local": _dt.datetime.now().astimezone().isoformat(),
           "script": "scripts/exploratory_1210/x16_keyword_counter.py", "script_sha256": G.p2.sha(Path(__file__)),
           "inputs": {"x8_gate_sha256": G.p2.sha(X8_GATE), "x8_results_sha256": G.p2.sha(X8_RES),
                      "x8c_results_sha256": G.p2.sha(X8C_RES)},
           "gpu": "none", "alphas": list(ALPHAS),
           "target": "w.z_i = decision_function_i - b (standardized pooled score without the intercept), probes A and D of X8",
           "models": {}}
    for key in G.MODEL_ORDER:
        print(f"== {key}", flush=True)
        out["models"][key] = analyse(key, x8gate, x8res, x8c)
    out["predictions"] = predictions(out["models"])
    OUT.mkdir(parents=True, exist_ok=True)
    fig_path = OUT / "fig_x16_oof_vs_actual.png"
    figure(out, fig_path)
    out["figure"] = str(fig_path.relative_to(ROOT))
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    jdump(out, OUT / "results.json")
    p = out["predictions"]
    for k in ("PK1", "PK2", "PK3"):
        print(k, p[k]["verdict"], p[k]["per_model"])
    print(json.dumps(p["values"], indent=1))
    print("secondary", json.dumps(p["secondary_readings_decide_nothing"]))
    print(f"done in {out['elapsed_seconds']} s")


if __name__ == "__main__":
    main()
