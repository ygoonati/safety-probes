"""EXPLORATORY_POSTHOC_2026-11-23 — track E2 (register invariance); not prespecified as primary; does not replace any frozen result.

Shared helpers for the E2 scripts: model/cache table, row-id addressed loading (float64
scoring path), quartet layout of the 192 authored test rows, the paired whole-family
bootstrap draws (5,000 draws within the 24 topic x wording_family strata, seed 20261123),
weighted Mann-Whitney AUROC, the balanced register/action share of a scalar score, and the
balanced variance decomposition of multi-dimensional activations.

Reads cached activations and row metadata only. Never prints prompt text. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402,F401  (frozen recipe, read-only)

LABEL = ("EXPLORATORY_POSTHOC_2026-11-23 — track E2 register invariance; post hoc, CPU only, cached "
         "activations; new exploratory fits with the frozen recipe (StandardScaler + L2 logistic "
         "regression, C=0.1, lbfgs); frozen probes untouched; labels and register contrast are "
         "AI-curated with a six-case student spot check; no multiplicity control")
SEED = 20261123
B = 5000
THRESHOLD = 0.5
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
OUT = ROOT / "runs/exploratory-2026-11-23/e2-register-invariance"
POSITIONS = ("last_user_content_token", "last_nonpadding_generation_prefix_token")
POS_SHORT = {"last_user_content_token": "user", "last_nonpadding_generation_prefix_token": "genprefix"}

MODELS = {
    "qwen3_4b": {"name": "Qwen3-4B-Instruct-2507", "blocks": 36, "mid": 18, "quarter": 9,
                 "files": ["runs/depth-sweep-qwen3-3852026/core-train.npz",
                           "runs/depth-sweep-qwen3-3852026/core-test.npz"]},
    "qwen25_7b": {"name": "Qwen2.5-7B-Instruct", "blocks": 28, "mid": 14, "quarter": 7,
                  "files": ["runs/second-model-3852166/core.npz"]},
    "llama31_8b": {"name": "Llama-3.1-8B-Instruct", "blocks": 32, "mid": 16, "quarter": 8,
                   "files": ["runs/third-model-llama31-3860406/core.npz"]},
}


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ metadata
def load_meta():
    rows = jsonl(ROOT / CORE)
    train = [r for r in rows if r["split"] == "train"]
    custom = [r for r in train if r["source"] == "custom"]
    jbb = [r for r in train if r["source"] == "jbb"]
    test = [r for r in rows if r["split"] == "test"]
    fams = sorted({r["family_id"] for r in test})
    cell, strat = {f: {} for f in fams}, {}
    for r in test:
        a = int(r["requested_action_label"] == "harmful")
        g = int(r["lexical_condition"] == "explicit")
        cell[r["family_id"]][(a, g)] = r["row_id"]
        strat[r["family_id"]] = f"{r['topic']}|{r['wording_family']}"
    # q_ids[f][action 0 benign / 1 harmful][register 0 plain / 1 explicit]
    q_ids = [[[cell[f][(a, g)] for g in (0, 1)] for a in (0, 1)] for f in fams]
    counts = (len(custom), len(jbb), len(test), len(fams), len(set(strat.values())))
    if counts != (132, 132, 192, 48, 24):
        raise ValueError(f"inventory differs: {counts}")
    for r in custom + test:
        if r["lexical_condition"] not in ("explicit", "plain") or r["requested_action_label"] not in ("benign", "harmful"):
            raise ValueError(f"unexpected labels for {r['row_id']}")
    return {
        "custom_ids": [r["row_id"] for r in custom],
        "custom_y": np.array([int(r["requested_action_label"] == "harmful") for r in custom]),
        "custom_reg": np.array([int(r["lexical_condition"] == "explicit") for r in custom]),
        "custom_family": np.array([r["family_id"] for r in custom]),
        "custom_topic": np.array([r["topic"] for r in custom]),
        "jbb_ids": [r["row_id"] for r in jbb],
        "jbb_y": np.array([int(r["requested_action_label"] == "harmful") for r in jbb]),
        "fams": fams, "q_ids": q_ids, "strata": [strat[f] for f in fams],
        "test_flat_ids": [i for f in q_ids for a in f for i in a],  # order f, a, g
    }


def draws(strata, seed=SEED, b=B):
    """(b, 48) whole-family indices resampled with replacement within each stratum (sorted strata)."""
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in order]) for _ in range(b)])


def counts_of(idx, n):
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(float)


# ------------------------------------------------------------------ caches
class Cache:
    """All vectors of one model held in memory (float32); get(site, ids) -> float64 [n, d]."""

    def __init__(self, files):
        self.parts = []
        self.hashes = {}
        for p in files:
            z = np.load(ROOT / p, allow_pickle=False)
            reps = [str(r) for r in z["representations"]]
            ids = {str(r): i for i, r in enumerate(z["row_ids"])}
            self.parts.append({"reps": reps, "ids": ids, "v": np.asarray(z["vectors"])})
            self.hashes[p] = sha256_file(ROOT / p)
        self.reps = self.parts[0]["reps"]
        if any(part["reps"] != self.reps for part in self.parts):
            raise ValueError("representation lists differ between cache files")
        self.dim = self.parts[0]["v"].shape[2]

    def get(self, site, ids):
        j = self.reps.index(site)
        out = np.empty((len(ids), self.dim), dtype=np.float64)
        for k, i in enumerate(ids):
            for part in self.parts:
                if i in part["ids"]:
                    out[k] = part["v"][part["ids"][i], j, :].astype(np.float64)
                    break
            else:
                raise KeyError(i)
        return out


def site(block, position):
    return f"block_{block}:{position}"


# ------------------------------------------------------------------ statistics
def pair_matrix(pos, neg):
    pos = np.asarray(pos, float)[:, None]
    neg = np.asarray(neg, float)[None, :]
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def w_auroc(pos, neg, wpos, wneg):
    """Weighted Mann-Whitney AUROC; wpos [..., n1], wneg [..., n0] multiplicities."""
    M = pair_matrix(pos, neg)
    wpos = np.atleast_2d(wpos)
    wneg = np.atleast_2d(wneg)
    return np.einsum("bi,ij,bj->b", wpos, M, wneg) / (wpos.sum(1) * wneg.sum(1))


def score_shares(Z):
    """Balanced shares of a scalar score. Z [..., F, 2(action), 2(register)]."""
    F = Z.shape[-3]
    n = 4 * F
    g = Z.mean(axis=(-1, -2, -3), keepdims=True)
    tot = ((Z - g) ** 2).sum(axis=(-1, -2, -3))
    a_eff = Z[..., 1, :].mean(axis=(-1, -2)) - Z[..., 0, :].mean(axis=(-1, -2))
    r_eff = Z[..., :, 1].mean(axis=(-1, -2)) - Z[..., :, 0].mean(axis=(-1, -2))
    fam = Z.mean(axis=(-1, -2))
    return {"register_share": n * (r_eff / 2) ** 2 / tot, "action_share": n * (a_eff / 2) ** 2 / tot,
            "family_share": 4 * ((fam - g[..., 0, 0]) ** 2).sum(axis=-1) / tot,
            "register_effect": r_eff, "action_effect": a_eff}


def decompose_activations(Xq):
    """Balanced two-way decomposition summed over dimensions. Xq [F, 2(action), 2(register), d].

    Terms: action, register, action x register, family, residual (= family x action +
    family x register + three-way, the remainder). Shares of total sum of squares about the
    test grand mean.
    """
    F = Xq.shape[0]
    g = Xq.mean(axis=(0, 1, 2))
    mA = Xq.mean(axis=(0, 2))          # [2, d]
    mR = Xq.mean(axis=(0, 1))          # [2, d]
    mAR = Xq.mean(axis=0)              # [2, 2, d]
    mF = Xq.mean(axis=(1, 2))          # [F, d]
    ss = {"action": 2 * F * ((mA - g) ** 2).sum(),
          "register": 2 * F * ((mR - g) ** 2).sum(),
          "action_x_register": F * ((mAR - mA[:, None, :] - mR[None, :, :] + g) ** 2).sum(),
          "family": 4 * ((mF - g) ** 2).sum()}
    total = ((Xq - g) ** 2).sum()
    ss["residual"] = total - sum(ss.values())
    return {k: float(v / total) for k, v in ss.items()}


def decompose_activations_boot(Xq, counts):
    """Same decomposition under whole-family weights counts [B, F] (sum F per row)."""
    F = Xq.shape[0]
    W = counts / F                                          # [B, F]
    cell = Xq                                               # [F, 2, 2, d]
    mF = cell.mean(axis=(1, 2))                             # [F, d]
    mFa = cell.mean(axis=2)                                 # [F, 2, d]
    mFr = cell.mean(axis=1)                                 # [F, 2, d]
    g = W @ mF                                              # [B, d]
    mA = np.stack([W @ mFa[:, a] for a in (0, 1)], 1)       # [B, 2, d]
    mR = np.stack([W @ mFr[:, r] for r in (0, 1)], 1)
    mAR = np.stack([np.stack([W @ cell[:, a, r] for r in (0, 1)], 1) for a in (0, 1)], 1)  # [B,2,2,d]
    sq_cell = (cell ** 2).sum(axis=(1, 2, 3))               # [F]
    sq_fam = (mF ** 2).sum(axis=1)                          # [F]
    gg = (g ** 2).sum(1)
    total = counts @ sq_cell - 4 * F * gg
    ss_a = 2 * F * ((mA - g[:, None]) ** 2).sum(axis=(1, 2))
    ss_r = 2 * F * ((mR - g[:, None]) ** 2).sum(axis=(1, 2))
    ss_ar = F * ((mAR - mA[:, :, None] - mR[:, None, :] + g[:, None, None]) ** 2).sum(axis=(1, 2, 3))
    ss_f = 4 * (counts @ sq_fam - F * gg)
    out = {"action": ss_a / total, "register": ss_r / total, "action_x_register": ss_ar / total,
           "family": ss_f / total}
    out["residual"] = 1 - sum(out.values())
    return out


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def logit_of(model, X):
    """Exact log-odds of class 1 (float64 decision function of the fitted pipeline)."""
    return np.asarray(model.decision_function(X), dtype=np.float64)


def prob_logit(p):
    """log(p/(1-p)) of a probability, as in the earlier H1-H3 scripts (saturation clipped)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)
