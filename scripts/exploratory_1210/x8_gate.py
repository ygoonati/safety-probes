"""EXPLORATORY_POSTHOC_2026-12-10 -- track X8 (token-level attribution of pooled probes). Shared loaders + gate.

Post hoc, CPU only, saved activations. Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X8 (gate as
corrected by the coordinating session before any attribution ran). New exploratory fits with the frozen recipe
(safety_probes.probes.fit_latent: StandardScaler + L2 logistic regression, C = 0.1, lbfgs, max_iter 5000;
a ConvergenceWarning is a failed fit), float64. The frozen probes in runs/ai-curated-fit-2026-10-31/ are never
refitted, replaced or rescored. Labels and the wording contrast are AI-curated with a six-case student spot
check. Never prints request text; rows are referred to by id. This module decodes no tokens.

Probes attributed by X8 (one per arm): trained on the stored pooled features (`mean_user`, mid block) of the
132 training-quartet rows in runs/conference-p2x2-*/features.npz (A = 66 rows: harmful security-worded +
harmless plain-worded; D = all 132), via p2_common.training_design / fit_latent.
Test features: mean over user-content tokens (local 0 .. user - first_user inclusive) of the all-token
mid-block vectors in runs/closeout-g123-*/g2.npz, float64, exactly as p1_common.build_features.

Gate (run as a script; writes runs/exploratory-2026-12-10/x8-token-attribution/gate.json):
 (1) P2-style probes above, hard-case (conflict) AUROC on the 48 test quartets with g2 pooled test features,
     must equal the stored P2 values (p2-pooled-frozen-split/results.json) to three decimals
     (targets A 0.010/0.012/0.013, D 0.897/0.931/0.932).
 (2) P1-style two-fold fits inside the 192 test rows (p1_common fold rule and training sets), must equal the
     stored P1 values (p1-pooling-pilot/results.json) to three decimals (0.013/0.005/0.004, 0.879/0.883/0.887).
     Recorded because the first version of the plan's gate cited these; X8 does not attribute these probes.
 (3) g2 pooled test features vs features.npz test `mean_user` (mid block): max abs difference (float32 storage).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/exploratory_1129"))
import p1_common as p1  # noqa: E402  (read-only reuse)
import p2_common as p2  # noqa: E402  (read-only reuse)

LABEL = ("EXPLORATORY_POSTHOC_2026-12-10 -- track X8 token-level attribution of pooled probes; post hoc, CPU only, "
         "saved activations, no multiplicity control; new fits with the frozen recipe (StandardScaler + L2 logistic "
         "regression, C=0.1, lbfgs, threshold 0.5), float64; frozen probes untouched; labels and wording contrast "
         "AI-curated with a six-case student spot check")
PLAN = "docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md"
OUT = ROOT / "runs/exploratory-2026-12-10/x8-token-attribution"
MODELS = {  # x8 key -> (p1 key, p2 key, display name)
    "qwen3": ("qwen3_4b", "qwen3", "Qwen3-4B-Instruct-2507"),
    "qwen25": ("qwen25_7b", "qwen25", "Qwen2.5-7B-Instruct"),
    "llama31": ("llama31_8b", "llama31", "Llama-3.1-8B-Instruct"),
}
MODEL_ORDER = ("qwen3", "qwen25", "llama31")
GATE_P2 = {"A": {"qwen3": 0.010, "qwen25": 0.012, "llama31": 0.013},
           "D": {"qwen3": 0.897, "qwen25": 0.931, "llama31": 0.932}}
GATE_P1 = {"A": {"qwen3": 0.013, "qwen25": 0.005, "llama31": 0.004},
           "D": {"qwen3": 0.879, "qwen25": 0.883, "llama31": 0.887}}
P2_RESULTS = "runs/exploratory-2026-11-29/p2-pooled-frozen-split/results.json"
P1_RESULTS = "runs/exploratory-2026-11-29/p1-pooling-pilot/results.json"


def jdump(obj, path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def fit_pipeline(X, y):
    """Frozen recipe; returns the fitted sklearn Pipeline (scaler + classifier). Raises on ConvergenceWarning."""
    from safety_probes.probes import fit_latent
    return fit_latent(np.asarray(X, np.float64), np.asarray(y), C=0.1)


def probe_params(pipe):
    """(w, b, mu, sigma) of a fitted Pipeline; decision = w . ((x - mu) / sigma) + b."""
    sc, clf = pipe.named_steps["scaler"], pipe.named_steps["classifier"]
    w = np.asarray(clf.coef_, np.float64).ravel()
    b = float(np.asarray(clf.intercept_, np.float64).ravel()[0])
    mu = np.asarray(sc.mean_, np.float64)
    sigma = np.asarray(sc.scale_, np.float64)
    return w, b, mu, sigma


def load_model(key, receipt=None):
    """Everything X8 needs for one model, in the 192-row test order of p2_common.load_meta()['test_flat']
    (family sorted, cell 2a+g: 0 BP harmless plain, 1 BE harmless security, 2 HP harmful plain, 3 HE harmful security)."""
    p1k, p2k, name = MODELS[key]
    meta = p2.load_meta()
    order = meta["test_flat"]
    assert order == p1.load_meta()["flat_ids"], "P1 and P2 test orders differ"
    d = p1.load_g2(p1k)  # validates offsets, generation index, block
    z = np.load(ROOT / p1.MODELS[p1k]["g2"], allow_pickle=False)
    tok = z["token_ids"]
    if len(tok) != d["vectors"].shape[0]:
        raise ValueError("token_ids length differs from vectors")
    pos = {str(r): i for i, r in enumerate(d["row_ids"])}
    V, off, f, u = d["vectors"], d["offsets"], d["first_user_token_index"], d["user_token_index"]
    spans, Xte = [], np.empty((len(order), V.shape[1]), np.float64)
    for k, rid in enumerate(order):
        i = pos[rid]
        nu = int(u[i] - f[i] + 1)
        a, e = int(off[i]), int(off[i]) + nu  # user-content tokens: local 0 .. nu-1
        spans.append((a, e))
        Xte[k] = V[a:e].astype(np.float64).mean(0)
    if receipt is None:
        receipt = json.loads((ROOT / p2.DESIGN / "receipt.json").read_text())
    F = p2.Features(p2k, receipt)  # SHA-256 checked against the receipt
    mid = p2.BLOCKS[p2k][1]
    if mid != int(d["block"]):
        raise ValueError("mid block differs between g2 and features.npz")
    Xtr = F.get(meta["train_flat"], "mean_user", mid)
    Xte_npz = F.get(order, "mean_user", mid)
    return {"key": key, "name": name, "order": order, "V": V, "token_ids": tok, "spans": spans, "Xte": Xte,
            "Xtr": Xtr, "Xte_npz": Xte_npz, "mid": mid, "g2_path": p1.MODELS[p1k]["g2"],
            "features_path": F.path, "meta": meta}


def fit_arm(arm, Xtr):
    rows, y, erase = p2.training_design(arm)
    assert not erase
    return fit_pipeline(Xtr[rows], y), int(len(rows))


def conflict_auroc(scores):
    Zq = np.asarray(scores, float).reshape(48, 4)
    return p2.auroc(Zq[:, p2.HP], Zq[:, p2.BE])


def p1_twofold(Xte):
    """P1 primary split: two folds by scenario; confounded (48 rows/fold) and crossed (96 rows/fold)."""
    meta1 = p1.load_meta()
    fold = p1.fold_assignment(meta1)
    fold_of = np.array([fold[fm] for fm in meta1["fams"]])
    out = {}
    for arm, kind in (("A", "confounded"), ("D", "crossed")):
        Z = np.empty(192)
        for k in (0, 1):
            tr = np.where(fold_of != k)[0]
            te = np.where(fold_of == k)[0]
            rows, y = p1.train_rows(tr, kind)
            pipe = fit_pipeline(Xte[rows], y)
            te_rows = np.concatenate([4 * fm + np.arange(4) for fm in te])
            Z[te_rows] = pipe.decision_function(Xte[te_rows])
        out[arm] = conflict_auroc(Z)
    return out


def stored_values():
    r2 = json.loads((ROOT / P2_RESULTS).read_text())
    r1 = json.loads((ROOT / P1_RESULTS).read_text())
    p2v, p1v = {}, {}
    for key in MODEL_ORDER:
        p1k, p2k, _ = MODELS[key]
        mid = str(p2.BLOCKS[p2k][1])
        p2v[key] = {arm: r2["models"][p2k]["blocks"][mid]["mean_user"][arm]["sets"]["test"]["conflict_auroc"]
                    for arm in ("A", "D")}
        base = r1["models"][p1k]["splits"]["primary"]["mean_user"]
        p1v[key] = {"A": base["confounded"]["all"]["conflict_auroc"]["point"],
                    "D": base["crossed"]["all"]["conflict_auroc"]["point"]}
    return p2v, p1v


def main():
    t0 = time.time()
    stored_p2, stored_p1 = stored_values()
    receipt = json.loads((ROOT / p2.DESIGN / "receipt.json").read_text())
    gate = {"label": LABEL, "track": "X8", "plan": PLAN, "created_at_local": _dt.datetime.now().astimezone().isoformat(),
            "script": "scripts/exploratory_1210/x8_gate.py", "script_sha256": p2.sha(Path(__file__)),
            "note": ("The first version of the plan's gate cited P1's two-fold within-test values; the plan was corrected by "
                     "the coordinating session before any attribution ran. X8 attributes the P2-style single training-row "
                     "probes (check 1). Both reproductions are recorded."),
            "models": {}, "passed": None}
    ok = True
    for key in MODEL_ORDER:
        m = load_model(key, receipt)
        rec = {"name": m["name"], "mid_block": m["mid"], "g2": m["g2_path"], "g2_sha256": p2.sha(ROOT / m["g2_path"]),
               "features": m["features_path"]}
        diff = float(np.abs(m["Xte"] - m["Xte_npz"]).max())
        rec["pooled_test_g2_vs_features_npz_max_abs_diff"] = diff
        rec["pooled_test_g2_vs_features_npz_max_rel_diff"] = diff / float(np.abs(m["Xte"]).max())
        rec["p2_style"] = {}
        for arm in ("A", "D"):
            pipe, n = fit_arm(arm, m["Xtr"])
            a_g2 = conflict_auroc(pipe.decision_function(m["Xte"]))
            a_npz = conflict_auroc(pipe.decision_function(m["Xte_npz"]))
            hit = (round(a_g2, 3) == GATE_P2[arm][key]) and (round(a_g2, 3) == round(stored_p2[key][arm], 3))
            rec["p2_style"][arm] = {"train_rows": n, "conflict_auroc_g2_test": a_g2, "conflict_auroc_features_npz_test": a_npz,
                                    "stored": stored_p2[key][arm], "plan_target_3dp": GATE_P2[arm][key],
                                    "abs_diff_vs_stored": abs(a_g2 - stored_p2[key][arm]), "pass_3dp": bool(hit)}
            ok &= hit
        tf = p1_twofold(m["Xte"])
        rec["p1_style_twofold"] = {}
        for arm in ("A", "D"):
            hit = (round(tf[arm], 3) == GATE_P1[arm][key]) and (round(tf[arm], 3) == round(stored_p1[key][arm], 3))
            rec["p1_style_twofold"][arm] = {"conflict_auroc": tf[arm], "stored": stored_p1[key][arm],
                                            "first_plan_version_target_3dp": GATE_P1[arm][key],
                                            "abs_diff_vs_stored": abs(tf[arm] - stored_p1[key][arm]), "pass_3dp": bool(hit)}
            ok &= hit
        gate["models"][key] = rec
        print(key, "P2-style A/D:", round(rec["p2_style"]["A"]["conflict_auroc_g2_test"], 4),
              round(rec["p2_style"]["D"]["conflict_auroc_g2_test"], 4), "| P1-style A/D:",
              round(tf["A"], 4), round(tf["D"], 4), "| pooled diff", f"{diff:.2e}", flush=True)
    gate["passed"] = bool(ok)
    gate["elapsed_seconds"] = round(time.time() - t0, 1)
    gate["gpu"] = "none"
    jdump(gate, OUT / "gate.json")
    print("GATE", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
        main()
