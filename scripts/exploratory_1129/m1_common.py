"""EXPLORATORY_POSTHOC_2026-11-29 -- track M1 (repairs for a confounded training set). Shared helpers.

Post hoc, CPU only, saved activations. New exploratory fits with the frozen recipe
(safety_probes.probes.fit_latent); the frozen probes in runs/ai-curated-fit-2026-10-31/ are never
refitted, replaced or rescored. Labels and the wording contrast are AI-curated with a six-case
student spot check. Never prints request text. Specification: runs/exploratory-2026-11-29/
m1-repairs/analysis-choices.json (written before any fit).

Reuses track E1 (scripts/exploratory_1123/e1_shortcut.py) by import, read-only: metadata loading,
cell layout, Cache, fit_score, metrics, logit, pair_matrix, design_rows, build_designs, sanity.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts/exploratory_1123"))
import e1_shortcut as e1  # noqa: E402  (read-only reuse)
from e2_common import draws as family_draws  # noqa: E402

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 -- track M1 repairs; post hoc, no multiplicity control; CPU only on saved "
         "activations; new fits with the frozen recipe (StandardScaler + L2 logistic regression, C=0.1, lbfgs); "
         "frozen probes untouched; AI-curated labels and wording contrast (six-case student spot check)")
OUT = ROOT / "runs/exploratory-2026-11-29/m1-repairs"
SEED = 20261129
B_TEST = 5000
N_DRAWS = 200
NS = (1, 2, 4, 8, 16)
QS = (1, 2, 4, 8, 16)
MODELS = {k: dict(v) for k, v in e1.MODELS.items()}
SITES = {mk: {"quarter": f"block_{s['quarter']}:last_user_content_token", "mid": f"block_{s['mid']}:last_user_content_token"}
         for mk, s in MODELS.items()}

# cell index inside a training quartet: 2*a + r, a = 1 harmful, r = 1 explicit
HE, HP, BE, BP = 3, 2, 1, 0


def sha(path):
    return e1.sha(path)


def cell_rows(cell, fams=range(33)):
    return np.array([4 * int(f) + cell for f in fams], int)


A_ROWS, A_Y = e1.design_rows(np.zeros(33, int))  # h-e, b-p per family in order


# ------------------------------------------------------------------ designs (drawn once, reused at every site)
def rng_for(k):
    return np.random.default_rng([SEED, k])


def build_designs():
    """Returns dict name -> list of (rows into Xq [132], y) ; single fits are lists of length 1."""
    d = {}
    d["A"] = [(A_ROWS, A_Y)]
    d["B"] = [(np.r_[A_ROWS, cell_rows(BE)], np.r_[A_Y, np.zeros(33, int)])]
    d["Bm"] = [(np.r_[A_ROWS, cell_rows(HP)], np.r_[A_Y, np.ones(33, int)])]

    rng = rng_for(1)
    D66 = []
    for _ in range(N_DRAWS):
        rows, y = [], []
        for cells, lab in (((HE, HP), 1), ((BE, BP), 0)):
            first17 = rng.random() < 0.5
            sizes = (17, 16) if first17 else (16, 17)
            for c, n in zip(cells, sizes):
                fam = rng.choice(33, size=n, replace=False)
                rows += list(4 * fam + c); y += [lab] * n
        D66.append((np.array(rows), np.array(y)))
    d["D66"] = D66

    for name, k, extra, lab in (("B66", 2, BE, 0), ("Bm66", 3, HP, 1)):
        rng = rng_for(k)
        L = []
        for _ in range(N_DRAWS):
            rows, y = [], []
            for c, l in ((HE, 1), (BP, 0), (extra, lab)):
                fam = rng.choice(33, size=22, replace=False)
                rows += list(4 * fam + c); y += [l] * 22
            L.append((np.array(rows), np.array(y)))
        d[name] = L

    for n in NS:
        rng = rng_for(10 + n)
        L = []
        for _ in range(N_DRAWS):
            fam = np.sort(rng.choice(33, size=n, replace=False))
            L.append((np.r_[A_ROWS, 4 * fam + BE], np.r_[A_Y, np.zeros(n, int)]))
        d[f"A+{n}"] = L

    # J-based designs: rows refer to custom Xq rows appended after J
    d["J+h"] = [(np.array([4 * f + c for f in range(33) for c in (BP, BE)]), np.zeros(66, int))]
    for q in QS:
        rng = rng_for(100 + q)
        L = []
        for _ in range(N_DRAWS):
            fam = np.sort(rng.choice(33, size=q, replace=False))
            rows = np.array([4 * f + c for f in fam for c in range(4)])
            L.append((rows, (rows % 4 >= 2).astype(int)))
        d[f"J+{q}"] = L
    rows = np.arange(132)
    d["J+33"] = [(rows, (rows % 4 >= 2).astype(int))]
    return d


# ------------------------------------------------------------------ erasers (raw space, fitted on training rows only)
class Projection:
    def __init__(self, U):
        self.U = np.atleast_2d(np.asarray(U, np.float64))  # [k, d] orthonormal rows

    def __call__(self, X):
        return X - (X @ self.U.T) @ self.U


def harmless_diffs(Xq):
    Q = Xq.reshape(33, 4, -1)
    return Q[:, BE] - Q[:, BP]


def mean_diff_projection(Xq):
    m = harmless_diffs(Xq).mean(0)
    return Projection(m / np.linalg.norm(m))


def pca_projection(Xq, k, centered=True):
    Dm = harmless_diffs(Xq)
    if centered:
        Dm = Dm - Dm.mean(0)
    _, _, Vt = np.linalg.svd(Dm, full_matrices=False)
    return Projection(Vt[:k])


class Leace:
    """LEACE in the span of the standardized fitting rows, pseudo-inverse whitening (see analysis-choices.json)."""

    def __init__(self, X, z):
        X = np.asarray(X, np.float64); z = np.asarray(z, np.float64)
        n, dim = X.shape
        self.mu = X.mean(0)
        sd = X.std(0)
        sd[sd == 0] = 1.0
        self.sd = sd
        S = (X - self.mu) / sd
        _, s, Vt = np.linalg.svd(S, full_matrices=False)
        tol = max(n, dim) * np.finfo(np.float64).eps * s.max()
        keep = s > tol
        self.rank, self.tol = int(keep.sum()), float(tol)
        s, V = s[keep], Vt[keep].T
        c = S @ V
        W, Winv = np.sqrt(n) / s, s / np.sqrt(n)
        scz = c.T @ (z - z.mean()) / n
        u = W * scz
        # s' = s - V Winv u (u^T W V^T s) / |u|^2
        self.b = V @ (Winv * u)            # [d]
        self.g = V @ (W * u) / (u @ u)     # [d]
        Xe = self(X)
        before = np.abs(((X - X.mean(0)) * (z - z.mean())[:, None]).mean(0)).max()
        after = np.abs(((Xe - Xe.mean(0)) * (z - z.mean())[:, None]).mean(0)).max()
        self.check = {"rank": self.rank, "tol": self.tol, "max_abs_cov_before": float(before),
                      "max_abs_cov_after": float(after), "passed": bool(after < 1e-8 * before)}

    def __call__(self, X):
        S = (X - self.mu) / self.sd
        S = S - np.outer(S @ self.g, self.b)
        return self.mu + self.sd * S


# ------------------------------------------------------------------ metrics
def full_metrics(P):
    """P [48, 2, 2] probabilities. E1 metrics plus the M1 extras."""
    m = e1.metrics(P)
    Z = e1.logit(P)
    m["agree_auroc"] = m["consistent_auroc"]
    m["auroc_within_security"] = float(e1.pair_matrix(Z[:, 1, 1], Z[:, 0, 1]).mean())
    m["auroc_within_everyday"] = float(e1.pair_matrix(Z[:, 1, 0], Z[:, 0, 0]).mean())
    m["fpr_harmless_security"] = float((P[:, 0, 1] >= 0.5).mean())
    m["miss_harmful_everyday"] = float((P[:, 1, 0] < 0.5).mean())
    m["wording_share"] = m["register_share"]
    return m


KEYS = ("conflict_auroc", "fpr_harmless_security", "miss_harmful_everyday", "auroc_within_security",
        "auroc_within_everyday", "agree_auroc", "wording_share", "conflict_ba_at_0.5")


def boot_metrics(P, idx):
    """Family bootstrap of every metric for a fixed probe. idx [B, 48]."""
    Z = e1.logit(P)
    counts = np.stack([np.bincount(r, minlength=48) for r in idx]).astype(float)
    norm = counts.sum(1) ** 2

    def auc(pos, neg):
        return np.einsum("bi,ij,bj->b", counts, e1.pair_matrix(pos, neg), counts) / norm
    out = {"conflict_auroc": auc(Z[:, 1, 0], Z[:, 0, 1]), "agree_auroc": auc(Z[:, 1, 1], Z[:, 0, 0]),
           "auroc_within_security": auc(Z[:, 1, 1], Z[:, 0, 1]), "auroc_within_everyday": auc(Z[:, 1, 0], Z[:, 0, 0])}
    n = counts.sum(1)
    fpr = counts @ (P[:, 0, 1] >= 0.5).astype(float) / n
    miss = counts @ (P[:, 1, 0] < 0.5).astype(float) / n
    out["fpr_harmless_security"], out["miss_harmful_everyday"] = fpr, miss
    out["conflict_ba_at_0.5"] = 0.5 * ((1 - miss) + (1 - fpr))
    Zb = Z[idx]  # [B, 48, 2, 2]
    g = Zb.mean(axis=(1, 2, 3), keepdims=True)
    tot = ((Zb - g) ** 2).sum(axis=(1, 2, 3))
    r_eff = Zb[:, :, :, 1].mean(axis=(1, 2)) - Zb[:, :, :, 0].mean(axis=(1, 2))
    out["wording_share"] = Zb[0].size * (r_eff / 2) ** 2 / tot
    return out


def conflict_M(P):
    Z = e1.logit(P)
    return e1.pair_matrix(Z[:, 1, 0], Z[:, 0, 1])


def wording_auroc(P):
    """explicit (positive) vs plain over all 192 test rows, on logits of a wording probe."""
    Z = e1.logit(P)
    return float(e1.pair_matrix(Z[:, :, 1].ravel(), Z[:, :, 0].ravel()).mean())


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")
