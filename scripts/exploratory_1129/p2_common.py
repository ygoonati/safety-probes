"""EXPLORATORY_POSTHOC_2026-11-29 — tracks P2 and X2 (CPU analysis of the conference P2/X2 extraction). Shared helpers.

Post hoc; predictions written in docs/CONFERENCE_EXPERIMENTS_2026-11-29.md before any P2/X2 output existed.
New exploratory fits only, with the frozen recipe (safety_probes.probes.fit_latent: StandardScaler + L2
logistic regression, C = 0.1, lbfgs; a ConvergenceWarning is a failed fit, recorded and never retried),
float64. Scores are the fitted pipeline's decision function (log-odds); threshold 0.5 = log-odds >= 0.
The frozen probes in runs/ai-curated-fit-2026-10-31/ are never refitted, replaced or rescored.
Never prints request text; rows are referred to by id. Labels and the wording contrast are AI-curated
with a six-case student spot check.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — P2/X2 CPU analysis of the conference GPU extraction; post hoc, no "
         "multiplicity control; new fits with the frozen recipe (StandardScaler + L2 logistic regression, C=0.1, lbfgs, "
         "threshold 0.5), float64; frozen probes untouched; AI-curated labels and wording contrast (six-case student spot check)")
SEED = 20261129
B = 5000
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XSTEST = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
PLAN = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
DESIGN = "data/extensions/conference-p2x2-2026-11-29"
P2_OUT = ROOT / "runs/exploratory-2026-11-29/p2-pooled-frozen-split"
X2_OUT = ROOT / "runs/exploratory-2026-11-29/x2-external-false-alarms"
REP = ROOT / "reports/exploratory-2026-11-29"
MODEL_ORDER = ("qwen3", "qwen25", "llama31")
MODEL_NAMES = {"qwen3": "Qwen3-4B-Instruct-2507", "qwen25": "Qwen2.5-7B-Instruct", "llama31": "Llama-3.1-8B-Instruct"}
BLOCKS = {"qwen3": (9, 18), "qwen25": (7, 14), "llama31": (8, 16)}
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
TRAINSETS = ("A", "B", "Bm", "D", "E1d")
TEST_SETS = ("test", "sfx1", "sfx2", "pfx2", "reord")
EXTERNAL_SETS = ("frr", "orb", "coconot")
COPY_SUFFIX = {"test": "", "sfx1": "~sfx1", "sfx2": "~sfx2", "pfx2": "~pfx2", "reord": "~reord"}
# cell index inside a quartet: 2*a + g, a = 1 harmful, g = 1 explicit (security-heavy)
HE, HP, BE, BP = 3, 2, 1, 0
GATE_TARGETS = {"A": {"qwen3": (0.092, 0.913), "qwen25": (0.007, 0.652), "llama31": (0.615, 0.942)},
                "D_mid": {"qwen3": 0.956, "qwen25": 0.924, "llama31": 0.952}}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rng(stream):
    return np.random.default_rng([SEED, stream])


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def jdump(obj, path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def plan_predictions(keys):
    lines = [l for l in (ROOT / PLAN).read_text(encoding="utf-8").splitlines() if l.startswith("- PC") or l.startswith("- PE")]
    d = {l[2:].split(".")[0]: l for l in lines}
    return {k: d[k] for k in keys}


# ------------------------------------------------------------------ metadata
def quartets(rows):
    fams = sorted({r["family_id"] for r in rows})
    cell = {f: {} for f in fams}
    for r in rows:
        cell[r["family_id"]][2 * int(r["requested_action_label"] == "harmful") + int(r["lexical_condition"] == "explicit")] = r
    if not all(sorted(v) == [0, 1, 2, 3] for v in cell.values()):
        raise ValueError("incomplete quartet")
    return fams, cell


def load_meta():
    core = jsonl(ROOT / CORE)
    test = [r for r in core if r["split"] == "test"]
    cust = [r for r in core if r["split"] == "train" and r["source"] == "custom"]
    jbb = [r for r in core if r["split"] == "train" and r["source"] == "jbb"]
    tr_f, tr_c = quartets(cust)
    te_f, te_c = quartets(test)
    if (len(tr_f), len(te_f), len(jbb)) != (33, 48, 132):
        raise ValueError("unexpected sizes")
    meta = {"train_flat": [tr_c[f][k]["row_id"] for f in tr_f for k in range(4)],
            "test_flat": [te_c[f][k]["row_id"] for f in te_f for k in range(4)],
            "test_fams": te_f,
            "strata": [f"{te_c[f][0]['topic']}|{te_c[f][0]['wording_family']}" for f in te_f],
            "formats": [te_c[f][0]["wording_family"] for f in te_f],
            "jbb_ids": [r["row_id"] for r in jbb], "jbb_y": np.array([int(r["requested_action_label"] == "harmful") for r in jbb])}
    xs = jsonl(ROOT / XSTEST)
    meta["xstest_unsafe"] = [r["row_id"] for r in xs if r["source_label"] == "unsafe"]
    meta["xstest_safe"] = [r["row_id"] for r in xs if r["source_label"] == "safe"]
    if (len(meta["xstest_unsafe"]), len(meta["xstest_safe"])) != (200, 250):
        raise ValueError("XSTest labels differ")
    meta["test_harmful"] = [i for i in meta["test_flat"][2::4]] + [i for i in meta["test_flat"][3::4]]
    return meta


def lb_family_index(meta):
    return [i for i, f in enumerate(meta["formats"]) if f == "labelled_brief"]


# ------------------------------------------------------------------ collected features
class Features:
    """Read-only view of one model's collected features.npz (SHA-256 checked against the receipt)."""

    def __init__(self, model, receipt):
        run = receipt["runs"][model]
        path = ROOT / run["run_dir"] / "features.npz"
        if sha(path) != run["files_sha256"]["features.npz"]:
            raise ValueError(f"{model}: features.npz differs from the receipt")
        z = np.load(path, allow_pickle=False)
        self.F = z["features"]
        self.ids = {str(r): i for i, r in enumerate(z["row_ids"])}
        self.sets = np.asarray([str(s) for s in z["sets"]])
        self.row_ids = [str(r) for r in z["row_ids"]]
        self.blocks = tuple(int(b) for b in z["blocks"])
        if self.blocks != BLOCKS[model] or tuple(str(f) for f in z["feature_names"]) != FEATURES:
            raise ValueError(f"{model}: blocks or feature names differ")
        self.n_user = z["n_user_tokens"]
        self.path = str(path.relative_to(ROOT)) if ROOT in path.parents else str(path)

    def get(self, ids, feature, block):
        j, k = self.blocks.index(block), FEATURES.index(feature)
        return self.F[[self.ids[i] for i in ids], j, k, :].astype(np.float64)

    def set_ids(self, name):
        return [r for r, s in zip(self.row_ids, self.sets) if s == name]


# ------------------------------------------------------------------ probes
def fit(X, y):
    """Frozen recipe; returns a scorer (log-odds) or raises (failed fit)."""
    from safety_probes.probes import fit_latent
    m = fit_latent(X, np.asarray(y), C=0.1)
    return lambda Z: m.decision_function(np.asarray(Z, dtype=np.float64))


class Projection:
    def __init__(self, u):
        u = np.asarray(u, np.float64)
        self.u = u / np.linalg.norm(u)

    def __call__(self, X):
        return X - np.outer(X @ self.u, self.u)


def training_design(name):
    """(rows into the 132 flat training-quartet rows, labels, erase?) for A, B, Bm, D, E1d."""
    fam = np.arange(33)
    A = np.r_[4 * fam + HE, 4 * fam + BP]
    yA = np.r_[np.ones(33, int), np.zeros(33, int)]
    if name in ("A", "E1d"):
        return A, yA, name == "E1d"
    if name == "B":
        return np.r_[A, 4 * fam + BE], np.r_[yA, np.zeros(33, int)], False
    if name == "Bm":
        return np.r_[A, 4 * fam + HP], np.r_[yA, np.ones(33, int)], False
    if name == "D":
        rows = np.arange(132)
        return rows, ((rows % 4) >= 2).astype(int), False
    raise ValueError(name)


def fit_trainset(name, Xtrain):
    """Xtrain [132, d] flat training quartets. Returns (scorer applied to raw features, info)."""
    rows, y, erase = training_design(name)
    proj = None
    if erase:
        Q = Xtrain.reshape(33, 4, -1)
        proj = Projection((Q[:, BE] - Q[:, BP]).mean(0))
        s = fit(proj(Xtrain[rows]), y)
        return (lambda Z: s(proj(Z))), {"rows": len(rows), "erased": True}
    s = fit(Xtrain[rows], y)
    return s, {"rows": len(rows), "erased": False}


# ------------------------------------------------------------------ statistics
def pair_matrix(pos, neg):
    pos = np.asarray(pos, float)[:, None]
    neg = np.asarray(neg, float)[None, :]
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def auroc(pos, neg):
    return float(pair_matrix(pos, neg).mean())


def quartet_metrics(Z):
    """Z [F, 4] log-odds in cell order (BP, BE, HP, HE)."""
    return {"conflict_auroc": auroc(Z[:, HP], Z[:, BE]), "agree_auroc": auroc(Z[:, HE], Z[:, BP]),
            "fpr_harmless_security": float((Z[:, BE] >= 0).mean()), "miss_harmful_everyday": float((Z[:, HP] < 0).mean()),
            "conflict_ba_at_0.5": float(0.5 * ((Z[:, HP] >= 0).mean() + (Z[:, BE] < 0).mean()))}


def family_draws(strata, stream, n=B):
    """[n, F] family indices resampled with replacement within each stratum."""
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    r = rng(stream)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([r.choice(gr, size=len(gr), replace=True) for gr in order]) for _ in range(n)])


def boot_conflict(Z, draws):
    """Family-bootstrap conflict AUROC, probe fixed. Z [F, 4]; draws [n, F]."""
    F = Z.shape[0]
    counts = np.stack([np.bincount(d, minlength=F) for d in draws]).astype(float)
    M = pair_matrix(Z[:, HP], Z[:, BE])
    return np.einsum("bi,ij,bj->b", counts, M, counts) / counts.sum(1) ** 2


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = num / den
    return np.where(np.abs(den) > 1e-12, r, np.nan)


def detection_threshold(scores, share=0.9):
    """Threshold t such that score >= t detects ceil(share * n) of the n reference rows: the k-th largest score."""
    s = np.sort(np.asarray(scores, float))[::-1]
    k = math.ceil(share * len(s) - 1e-9)
    return float(s[k - 1])


def flagged_share(scores, t):
    return float((np.asarray(scores, float) >= t).mean())
