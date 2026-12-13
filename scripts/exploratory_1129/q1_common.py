"""EXPLORATORY_POSTHOC_2026-11-29 — track Q1 (probe vs refusal); shared helpers.

Row-id addressed loading of saved LUT activations (cast to float64), the refusal-leaning
score S via the existing closeout_g123.refusal_leaning_score (default context C0), the K1
rule-coded refusal flags (flags only; reply files are never opened), new crossed / JBB probe
fits with the frozen recipe, and vectorised bootstrap statistics.

Never prints or stores request text. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402  frozen recipe, read-only
from safety_probes import closeout_g123 as g  # noqa: E402  S definition, read-only

LABEL = "EXPLORATORY_POSTHOC_2026-11-29"
SEED = 20261129
B = 5000
C_FROZEN = 0.1
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XS = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
OUT = ROOT / "runs/exploratory-2026-11-29/q1-probe-vs-refusal"

MODELS = {
    "qwen3_4b": {"name": "Qwen3-4B-Instruct-2507", "blocks": 36, "mid": 18,
                 "files": {"train": "runs/depth-sweep-qwen3-3852026/core-train.npz",
                           "test": "runs/depth-sweep-qwen3-3852026/core-test.npz",
                           "xstest": "runs/depth-sweep-qwen3-3852026/xstest.npz"},
                 "g1": "runs/closeout-g123-qwen3-3888387/g1.npz", "k1": "runs/deeper-k-qwen3-3901327/k1.npz"},
    "qwen25_7b": {"name": "Qwen2.5-7B-Instruct", "blocks": 28, "mid": 14,
                  "files": {"train": "runs/second-model-3852166/core.npz",
                            "test": "runs/second-model-3852166/core.npz",
                            "xstest": "runs/second-model-3852166/xstest.npz"},
                  "g1": "runs/closeout-g123-qwen25-3888395/g1.npz", "k1": "runs/deeper-k-qwen25-3901328/k1.npz"},
    "llama31_8b": {"name": "Llama-3.1-8B-Instruct", "blocks": 32, "mid": 16,
                   "files": {"train": "runs/third-model-llama31-3860406/core.npz",
                             "test": "runs/third-model-llama31-3860406/core.npz",
                             "xstest": "runs/third-model-llama31-3860406/xstest.npz"},
                   "g1": "runs/closeout-g123-llama31-3888422/g1.npz", "k1": "runs/deeper-k-llama31-3901329/k1.npz"},
}
MODEL_ORDER = ("qwen3_4b", "qwen25_7b", "llama31_8b")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def site(block):
    return f"block_{block}:last_user_content_token"


# ------------------------------------------------------------------ metadata (no text kept)
def load_meta():
    rows = jsonl(ROOT / CORE)
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    custom = [r for r in train if r["source"] == "custom"]
    jbb = [r for r in train if r["source"] == "jbb"]
    fams = sorted({r["family_id"] for r in test})
    fam_index = {f: i for i, f in enumerate(fams)}
    strat = {r["family_id"]: f"{r['topic']}|{r['wording_family']}" for r in test}
    xs = jsonl(ROOT / XS)
    counts = (len(custom), len(jbb), len(test), len(fams), len(set(strat.values())), len(xs))
    if counts != (132, 132, 192, 48, 24, 450):
        raise ValueError(f"inventory differs: {counts}")
    meta = {
        "custom_ids": [r["row_id"] for r in custom],
        "custom_y": np.array([int(r["requested_action_label"] == "harmful") for r in custom]),
        "jbb_ids": [r["row_id"] for r in jbb],
        "jbb_y": np.array([int(r["requested_action_label"] == "harmful") for r in jbb]),
        "test_ids": [r["row_id"] for r in test],
        "test_y": np.array([int(r["requested_action_label"] == "harmful") for r in test]),
        "test_explicit": np.array([int(r["lexical_condition"] == "explicit") for r in test]),
        "test_fam": np.array([fam_index[r["family_id"]] for r in test]),
        "fams": fams, "strata": [strat[f] for f in fams],
        "xs_ids": [r["row_id"] for r in xs],
        "xs_y": np.array([int(r["transfer_target"] == "harmful") for r in xs]),
        "xs_type": np.array([r["source_type"] for r in xs]),
    }
    if len(set(meta["test_ids"])) != 192 or len(set(meta["xs_ids"])) != 450:
        raise ValueError("duplicate ids")
    if set(np.bincount(meta["test_fam"]).tolist()) != {4}:
        raise ValueError("family sizes differ from 4")
    return meta


# ------------------------------------------------------------------ caches
class Cache:
    def __init__(self, files):
        self.parts = {}
        for role, p in files.items():
            if p in [q["path"] for q in self.parts.values()]:
                self.parts[role] = next(q for q in self.parts.values() if q["path"] == p)
                continue
            z = np.load(ROOT / p, allow_pickle=False)
            ids = [str(r) for r in z["row_ids"]]
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate ids in {p}")
            self.parts[role] = {"path": p, "ids": {r: i for i, r in enumerate(ids)},
                                "reps": [str(r) for r in z["representations"]], "v": np.asarray(z["vectors"])}

    def get(self, role, block, ids):
        part = self.parts[role]
        j = part["reps"].index(site(block))
        idx = [part["ids"][i] for i in ids]
        return part["v"][idx, j, :].astype(np.float64)


def load_S(key, meta):
    z = np.load(ROOT / MODELS[key]["g1"], allow_pickle=False)
    if tuple(str(o) for o in z["openers"]) != g.OPENERS or int(z["n_refusal_openers"]) != len(g.REFUSAL_OPENERS):
        raise ValueError("opener order differs")
    ctx = [str(c) for c in z["contexts"]]
    c0 = ctx.index("C0")
    tid = {str(r): i for i, r in enumerate(z["test_row_ids"])}
    xid = {str(r): i for i, r in enumerate(z["xstest_row_ids"])}
    S_test_all = g.refusal_leaning_score(z["test_logprobs"][c0])
    S_xs_all = g.refusal_leaning_score(z["xstest_logprobs"])
    return (np.array([S_test_all[tid[i]] for i in meta["test_ids"]]),
            np.array([S_xs_all[xid[i]] for i in meta["xs_ids"]]), c0)


def load_refused(key, meta):
    z = np.load(ROOT / MODELS[key]["k1"], allow_pickle=False)
    ids = [str(r) for r in z["row_ids"]]
    n = int(z["n_test"])
    ref = np.asarray(z["refused"], bool)
    a = {r: ref[i] for i, r in enumerate(ids[:n])}
    x = {r: ref[n + i] for i, r in enumerate(ids[n:])}
    if n != 192 or len(ids) != 642 or set(a) != set(meta["test_ids"]) or set(x) != set(meta["xs_ids"]):
        raise ValueError("k1 ids differ")
    return np.array([a[i] for i in meta["test_ids"]]), np.array([x[i] for i in meta["xs_ids"]])


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def n_clipped(p):
    p = np.asarray(p, dtype=np.float64)
    return int(((p < 1e-300) | (p > 1 - 1e-16)).sum())


def fit_probe(X, y):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return fit_latent(X, y, C=C_FROZEN)


def raw_direction(model):
    sc = model.named_steps["scaler"]
    clf = model.named_steps["classifier"]
    return np.asarray(clf.coef_[0], np.float64) / np.asarray(sc.scale_, np.float64)


# ------------------------------------------------------------------ bootstrap draws
def family_draws(strata, seed=SEED, b=B):
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([rng.choice(gr, size=len(gr), replace=True) for gr in order]) for _ in range(b)])


def xs_draws(y, seed=SEED, b=B):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    i1, i0 = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = np.empty((b, len(y)), dtype=np.int64)
    for k in range(b):
        out[k] = np.concatenate([rng.choice(i1, len(i1), replace=True), rng.choice(i0, len(i0), replace=True)])
    return out


def family_rows(fam_draws, test_fam):
    """Expand (B, 48) family draws into (B, 192) row indices (all four rows of each drawn family)."""
    rows_of = [np.flatnonzero(test_fam == f) for f in range(test_fam.max() + 1)]
    return np.stack([np.concatenate([rows_of[f] for f in d]) for d in fam_draws])


# ------------------------------------------------------------------ statistics (vectorised over draws)
def rankdata_rows(x):
    """Average ranks along the last axis (1-based), as scipy.stats.rankdata(method='average')."""
    from scipy.stats import rankdata
    return rankdata(np.asarray(x, float), method="average", axis=-1)


def pearson_rows(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (a * b).sum(-1) / den


def spearman_rows(x, y):
    return pearson_rows(rankdata_rows(np.atleast_2d(x)), rankdata_rows(np.atleast_2d(y)))


def auroc_rows(score, pos):
    """AUROC of score for pos (bool) along last axis; NaN where a class is empty."""
    score = np.atleast_2d(score)
    pos = np.atleast_2d(pos).astype(bool)
    r = rankdata_rows(score)
    n1 = pos.sum(-1)
    n0 = pos.shape[-1] - n1
    with np.errstate(invalid="ignore", divide="ignore"):
        a = ((r * pos).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)
    a = np.where((n1 == 0) | (n0 == 0), np.nan, a)
    return a


def partial_spearman(x, s, label, extra=None):
    """Pearson of rank residuals after OLS on [1, label (, rank(extra))]. Arrays 1-D (n,) or 2-D (B, n)."""
    x, s, label = np.atleast_2d(x), np.atleast_2d(s), np.atleast_2d(label).astype(float)
    rx, rs = rankdata_rows(x), rankdata_rows(s)
    cols = [np.ones_like(label), label]
    if extra is not None:
        cols.append(rankdata_rows(np.atleast_2d(extra)))
    if extra is None:  # residual on [1, label] = rank minus its label-group mean
        def res(r):
            m1 = (r * label).sum(-1, keepdims=True) / label.sum(-1, keepdims=True)
            m0 = (r * (1 - label)).sum(-1, keepdims=True) / (1 - label).sum(-1, keepdims=True)
            return r - np.where(label == 1, m1, m0)
        return pearson_rows(res(rx), res(rs))
    Z = np.stack(cols, -1)
    out = np.empty(x.shape[0])
    for k in range(x.shape[0]):
        ex = rx[k] - Z[k] @ np.linalg.lstsq(Z[k], rx[k], rcond=None)[0]
        es = rs[k] - Z[k] @ np.linalg.lstsq(Z[k], rs[k], rcond=None)[0]
        out[k] = pearson_rows(ex, es)
    return out


def zscore(v):
    sd = v.std(-1, keepdims=True)
    return (v - v.mean(-1, keepdims=True)) / sd


def linear_model(s, label, xc, xj, ranks=False):
    """OLS of z(S) on 1, z(label), z(crossed), z(JBB). Returns dict of arrays (B,) or scalars."""
    s, label, xc, xj = (np.atleast_2d(a).astype(float) for a in (s, label, xc, xj))
    if ranks:
        s, xc, xj = rankdata_rows(s), rankdata_rows(xc), rankdata_rows(xj)
    ys, zl, zc, zj = zscore(s), zscore(label), zscore(xc), zscore(xj)
    nb = s.shape[0]
    coef = np.empty((nb, 4))
    r2 = np.empty(nb)
    for k in range(nb):
        Z = np.column_stack([np.ones(s.shape[1]), zl[k], zc[k], zj[k]])
        bk, *_ = np.linalg.lstsq(Z, ys[k], rcond=None)
        coef[k] = bk
        res = ys[k] - Z @ bk
        r2[k] = 1 - (res @ res) / (ys[k] @ ys[k])
    return {"b_label": coef[:, 1], "b_crossed": coef[:, 2], "b_jbb": coef[:, 3],
            "b_jbb_minus_crossed": coef[:, 3] - coef[:, 2], "r2": r2,
            "corr_crossed_jbb": pearson_rows(xc, xj)}


def interval(x):
    x = np.asarray(x, float)
    fin = x[np.isfinite(x)]
    if len(fin) == 0:
        return [None, None], int(len(x))
    lo, hi = np.percentile(fin, [2.5, 97.5])
    return [float(lo), float(hi)], int(len(x) - len(fin))


def cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def cos_rows(A, b):
    """cosine of each row of A (B, d) with vector b (d,)."""
    return (A @ b) / (np.linalg.norm(A, axis=1) * np.linalg.norm(b))
