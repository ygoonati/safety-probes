"""EXPLORATORY_POSTHOC_2026-11-29 — track X1 (two more model families): CPU analysis helpers.

Post hoc; predictions PN1-PN4 written in docs/CONFERENCE_EXPERIMENTS_2026-11-29.md before any X1 output existed.
New exploratory fits only, with the frozen recipe (safety_probes.probes.fit_latent: StandardScaler + L2 logistic
regression, C = 0.1, lbfgs, max_iter 5000), float64; a failed fit is recorded and never retried. The frozen probes in
runs/ai-curated-fit-2026-10-31/ are never refitted, replaced or rescored. Never prints request text.
Labels and the wording contrast are AI-curated with a six-case student spot check; the wording change is a bundled
rewrite, not isolated keyword causation.

Two analyses, both reused by import (read-only):
  * all-block analysis (second- and third-model definitions, scripts/second_model/analyze_h1_h3.py): crossed probe =
    the 132 custom training-quartet rows, JBB probe = the 132 JBB training rows; per block and position: conflict-cell
    balanced accuracy at p >= 0.5, conflict-cell AUROC, wording (register) share, action share, family share.
  * pooled analysis (P2 definitions, scripts/exploratory_1129/p2_common.py): training sets A, B, Bm, D, E1d x five
    features x quarter/middle block x test and the four moved copies; conflict-cell AUROC; recovered fraction.
Bootstrap: 5,000 draws of whole test families within topic x format strata, numpy default_rng([20261129, k]).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import warnings
from pathlib import Path

import numpy as np

import p2_common as p  # noqa: E402  (read-only reuse)

ROOT = p.ROOT
sys.path.insert(0, str(ROOT / "scripts/second_model"))
import analyze_h1_h3 as h  # noqa: E402  (read-only reuse: shares, conflict_ba, boot_auroc, logit)
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — X1 CPU analysis of two more model families; post hoc, no multiplicity "
         "control; new fits with the frozen recipe (StandardScaler + L2 logistic regression, C=0.1, lbfgs, threshold 0.5), "
         "float64; frozen probes untouched; AI-curated labels and wording contrast (six-case student spot check)")
OUT = ROOT / "runs/exploratory-2026-11-29/x1-new-models"
DESIGN = "data/extensions/conference-x1-2026-11-29"
MODEL_ORDER = ("phi4mini", "granite33")
MODEL_NAMES = {"phi4mini": "Phi-4-mini-instruct", "granite33": "granite-3.3-8b-instruct"}
NUM_BLOCKS = {"phi4mini": 32, "granite33": 40}
BLOCKS = {"phi4mini": (8, 16), "granite33": (10, 20)}
POSITIONS = h.POSITIONS
STREAM_ALLBLOCK = 1  # the same family draws as P2's 48-family stream (paired across every site, probe and statistic)
STREAM_LB = 2


class AllBlock:
    """Row-id addressed all-block cache(s): get(rep, ids) -> float64 [n, d]."""

    def __init__(self, paths):
        self.c = []
        for path in paths:
            z = np.load(path, allow_pickle=False)
            self.c.append({"ids": {str(r): i for i, r in enumerate(z["row_ids"])},
                           "reps": [str(r) for r in z["representations"]], "v": z["vectors"]})

    def reps(self):
        return self.c[0]["reps"]

    def get(self, rep, ids):
        for c in self.c:
            if rep in c["reps"] and all(i in c["ids"] for i in ids):
                return c["v"][[c["ids"][i] for i in ids], c["reps"].index(rep), :].astype(np.float64)
        raise KeyError(f"{rep}: rows not found in one cache")


def fit_prob(Xtr, y):
    """Frozen recipe; returns probabilities scorer (second-model path: harmful_scores, then logit)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = fit_latent(Xtr, np.asarray(y), C=0.1)
    return lambda X: harmful_scores(m, X)


def site(src, rep, meta, draws):
    """Crossed and JBB probes at one all-block site. Returns (results, boots)."""
    F = 48
    counts = np.stack([np.bincount(d, minlength=F) for d in draws]).astype(float)
    Xc = src.get(rep, meta["train_flat"])
    yc = (np.arange(132) % 4 >= 2).astype(int)
    Xj = src.get(rep, meta["jbb_ids"])
    Xte = src.get(rep, meta["test_flat"])
    res, boots = {}, {}
    for regime, (X, y) in (("crossed", (Xc, yc)), ("jbb", (Xj, meta["jbb_y"]))):
        try:
            s = fit_prob(X, y)
        except Exception as exc:  # noqa: BLE001  (recorded, never retried)
            res[regime] = {"fit_status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
            continue
        P = s(Xte).reshape(F, 2, 2)  # [family, action (benign, harmful), register (plain, explicit)]
        Z = h.logit(P)
        pt = {k: float(v) for k, v in h.shares(Z).items()}
        pt["conflict_ba_at_0.5"] = float(h.conflict_ba(P))
        pos, neg = Z[:, 1, 0], Z[:, 0, 1]
        pt["conflict_auroc"] = p.auroc(pos, neg)
        pt["agree_auroc"] = p.auroc(Z[:, 1, 1], Z[:, 0, 0])
        pt["fpr_harmless_security_at_0.5"] = float((P[:, 0, 1] >= 0.5).mean())
        pt["miss_harmful_everyday_at_0.5"] = float((P[:, 1, 0] < 0.5).mean())
        b = h.shares(Z[draws])
        b["conflict_ba_at_0.5"] = h.conflict_ba(P[draws])
        b["conflict_auroc"] = h.boot_auroc(pos, neg, counts, counts)
        res[regime] = {"fit_status": "OK", "point": pt, "ci95": {k: p.interval(v) for k, v in b.items()}}
        boots[regime] = b
    if all(res.get(r, {}).get("fit_status") == "OK" for r in ("crossed", "jbb")):
        gap = {k: boots["crossed"][k] - boots["jbb"][k] for k in ("conflict_ba_at_0.5", "conflict_auroc")}
        res["crossed_minus_jbb"] = {"point": {k: res["crossed"]["point"][k] - res["jbb"]["point"][k] for k in gap},
                                    "ci95": {k: p.interval(v) for k, v in gap.items()}}
    return res, boots


def load_receipt():
    return json.loads((ROOT / DESIGN / "receipt.json").read_text())


def run_files(model, receipt):
    run = receipt["runs"][model]
    d = ROOT / run["run_dir"]
    for f in ("features.npz", "allblock.npz", "gate.json", "run.json"):
        if p.sha(d / f) != run["files_sha256"][f]:
            raise ValueError(f"{model}: {f} differs from the receipt")
    return d


class Pooled(p.Features):
    """P2's Features view, with the X1 blocks."""

    def __init__(self, model, receipt):  # noqa: D401  (re-implemented to use X1 blocks; same reading as P2)
        d = run_files(model, receipt)
        z = np.load(d / "features.npz", allow_pickle=False)
        self.F = z["features"]
        self.ids = {str(r): i for i, r in enumerate(z["row_ids"])}
        self.sets = np.asarray([str(s) for s in z["sets"]])
        self.row_ids = [str(r) for r in z["row_ids"]]
        self.blocks = tuple(int(b) for b in z["blocks"])
        if self.blocks != BLOCKS[model] or tuple(str(f) for f in z["feature_names"]) != p.FEATURES:
            raise ValueError(f"{model}: blocks or feature names differ")
        self.n_user = z["n_user_tokens"]
        self.path = str((d / "features.npz").relative_to(ROOT))


# ------------------------------------------------------------------ copied unchanged from p2_analyze.py (P2 definitions)
def boot_masked(Z, draws):
    """Family-bootstrap conflict AUROC; rows with NaN log-odds are left out. Z [F, 4]."""
    F = Z.shape[0]
    pos, neg = Z[:, p.HP], Z[:, p.BE]
    mp, mn = np.isfinite(pos), np.isfinite(neg)
    M = p.pair_matrix(np.where(mp, pos, 0), np.where(mn, neg, 0)) * mp[:, None] * mn[None, :]
    counts = np.stack([np.bincount(d, minlength=F) for d in draws]).astype(float)
    wp, wn = counts * mp, counts * mn
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.einsum("bi,ij,bj->b", wp, M, wn) / (wp.sum(1) * wn.sum(1))


def point_masked(Z):
    pos, neg = Z[:, p.HP], Z[:, p.BE]
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    return p.auroc(pos, neg) if len(pos) and len(neg) else float("nan")


def set_ids(meta, name):
    suf = p.COPY_SUFFIX[name]
    return [r + suf for r in meta["test_flat"]]
