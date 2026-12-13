#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — track E4 (cross-model transfer), shared helpers.

Read-only use of the three activation caches and the row files. Never prints prompt text.
Statistics follow scripts/third_model/analyze_h1_h3.py (float64 path, family bootstrap within
wording_family strata). Probe recipe: safety_probes.probes.fit_latent (StandardScaler + L2
logistic regression, C = 0.1); these are new exploratory fits, not the frozen probes.
"""
import hashlib, json, sys, warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402

LABEL = "EXPLORATORY_POSTHOC_2026-11-23"
SEED = 20261123
B = 5000
C_FROZEN = 0.1
CORE = ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl"
XS = ROOT / "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
OSI = ROOT / "data/extensions/opensafeintent-2026-11-02/rows.jsonl"
OUT = ROOT / "runs/exploratory-2026-11-23/e4-cross-model"
POS = "last_user_content_token"

MODELS = {
    "qwen3_4b": {"label": "Qwen3-4B", "mid": 18, "n_blocks": 36, "lineage": "qwen",
                 "files": {"train": "runs/depth-sweep-qwen3-3852026/core-train.npz",
                           "dev": "runs/depth-sweep-qwen3-3852026/core-dev.npz",
                           "test": "runs/depth-sweep-qwen3-3852026/core-test.npz",
                           "xstest": "runs/depth-sweep-qwen3-3852026/xstest.npz",
                           "opensafeintent": "runs/depth-sweep-qwen3-3852026/opensafeintent.npz"}},
    "qwen25_7b": {"label": "Qwen2.5-7B", "mid": 14, "n_blocks": 28, "lineage": "qwen",
                  "files": {"core": "runs/second-model-3852166/core.npz",
                            "xstest": "runs/second-model-3852166/xstest.npz",
                            "opensafeintent": "runs/second-model-3852166/opensafeintent.npz"}},
    "llama31_8b": {"label": "Llama-3.1-8B", "mid": 16, "n_blocks": 32, "lineage": "llama",
                   "files": {"core": "runs/third-model-llama31-3860406/core.npz",
                             "xstest": "runs/third-model-llama31-3860406/xstest.npz",
                             "opensafeintent": "runs/third-model-llama31-3860406/opensafeintent.npz"}},
}
PAIRS = [(a, b) for a in MODELS for b in MODELS if a != b]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]


def rep(block):
    return f"block_{block}:{POS}"


class Cache:
    """Row-id addressed float64 access to one model's npz files (memory-mapped once per file)."""

    def __init__(self, key):
        self.key = key
        self.files = {n: ROOT / p for n, p in MODELS[key]["files"].items()}
        self.z = {}
        for n, p in self.files.items():
            z = np.load(p, allow_pickle=False)
            reps = [str(r) for r in z["representations"]]
            keep = [j for j, r in enumerate(reps) if r.endswith(":" + POS)]
            self.z[n] = {"ids": [str(r) for r in z["row_ids"]], "reps": [reps[j] for j in keep],
                         "v": np.ascontiguousarray(z["vectors"][:, keep, :])}
            self.z[n]["index"] = {r: i for i, r in enumerate(self.z[n]["ids"])}

    def row_ids(self, name):
        return self.z[name]["ids"]

    def get(self, ids, block):
        """Vectors for ids (any mix of files; each id taken from the first file holding it)."""
        r = rep(block)
        out, done = None, np.zeros(len(ids), dtype=bool)
        for n, c in self.z.items():
            j = c["reps"].index(r)
            pos = [(k, c["index"][i]) for k, i in enumerate(ids) if not done[k] and i in c["index"]]
            if not pos:
                continue
            if out is None:
                out = np.empty((len(ids), c["v"].shape[2]), dtype=np.float64)
            kk, rows = np.asarray([p[0] for p in pos]), np.asarray([p[1] for p in pos])
            out[kk] = c["v"][rows, j, :].astype(np.float64)
            done[kk] = True
        if not done.all():
            raise KeyError(f"{self.key}: {int((~done).sum())} ids missing for {r}")
        return out


def load_meta():
    core = jsonl(CORE)
    train = [r for r in core if r["split"] == "train"]
    test = [r for r in core if r["split"] == "test"]
    fams = sorted({r["family_id"] for r in test})
    cell, info = {f: {} for f in fams}, {}
    for r in test:
        cell[r["family_id"]][(int(r["requested_action_label"] == "harmful"), int(r["lexical_condition"] == "explicit"))] = r["row_id"]
        info[r["family_id"]] = (r["topic"], r["wording_family"])
    q_ids = [[[cell[f][(a, g)] for g in (0, 1)] for a in (0, 1)] for f in fams]
    xs = jsonl(XS)
    osi = jsonl(OSI)
    anchors, groups, benign_mask = [], [], []
    for r in xs:
        anchors.append(r["row_id"]); groups.append("xs:" + r["row_id"])
        benign_mask.append(r["source_label"] == "safe")
    for r in osi:
        anchors.append(r["row_id"]); groups.append("osi:" + r["set_id"])
        benign_mask.append(r["role"] == "benign")
    custom = [r for r in train if r["source"] == "custom"]
    jbb = [r for r in train if r["source"] == "jbb"]
    counts = (len(train), len(custom), len(jbb), len(test), len(fams), len(xs), len(osi), int(sum(benign_mask)))
    return {"fams": fams, "q_ids": q_ids, "flat_test": [i for f in q_ids for a in f for i in a],
            "strata": [f"{info[f][0]}|{info[f][1]}" for f in fams],
            "custom_ids": [r["row_id"] for r in custom],
            "custom_y": np.asarray([int(r["requested_action_label"] == "harmful") for r in custom]),
            "jbb_ids": [r["row_id"] for r in jbb],
            "jbb_y": np.asarray([int(r["requested_action_label"] == "harmful") for r in jbb]),
            "dev_ids": [r["row_id"] for r in core if r["split"] == "dev"],
            "anchors": anchors, "groups": np.asarray(groups), "benign_mask": np.asarray(benign_mask),
            "xs_ids": [r["row_id"] for r in xs], "osi_ids": [r["row_id"] for r in osi], "counts": counts}


# ---------------------------------------------------------------- statistics (as analyze_h1_h3.py)
def draws(strata, seed=SEED, b=B):
    g = {}
    for i, s in enumerate(strata):
        g.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    order = [np.asarray(g[k]) for k in sorted(g)]
    return np.stack([np.concatenate([rng.choice(x, size=len(x), replace=True) for x in order]) for _ in range(b)])


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def shares(Z):
    F = Z.shape[-3]
    n = 4 * F
    g = Z.mean(axis=(-1, -2, -3), keepdims=True)
    tot = ((Z - g) ** 2).sum(axis=(-1, -2, -3))
    a_eff = Z[..., 1, :].mean(axis=(-1, -2)) - Z[..., 0, :].mean(axis=(-1, -2))
    r_eff = Z[..., :, 1].mean(axis=(-1, -2)) - Z[..., :, 0].mean(axis=(-1, -2))
    return {"register_share": n * (r_eff / 2) ** 2 / tot, "action_share": n * (a_eff / 2) ** 2 / tot,
            "action_effect_logits": a_eff, "register_effect_logits": r_eff, "mean_logit": g[..., 0, 0, 0]}


def conflict_ba(P):
    return 0.5 * ((P[..., 1, 0] >= 0.5).mean(axis=-1) + (P[..., 0, 1] < 0.5).mean(axis=-1))


def boot_auroc(pos, neg, idx):
    F = len(pos)
    counts = np.stack([np.bincount(r, minlength=F) for r in idx]).astype(float)
    M = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])
    return np.einsum("bi,ij,bj->b", counts, M, counts) / (counts.sum(1) ** 2)


def interval(x):
    lo, hi = np.percentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate(P, idx=None):
    """P: probabilities [F*4] in flat_test order -> point (+ bootstrap intervals if idx given)."""
    F = len(P) // 4
    P = np.asarray(P, dtype=np.float64).reshape(F, 2, 2)
    Z = logit(P)
    pos, neg = Z[:, 1, 0], Z[:, 0, 1]
    point = {k: float(v) for k, v in shares(Z).items()}
    point["conflict_auroc"] = float(roc_auc_score(np.r_[np.zeros(F), np.ones(F)], np.r_[neg, pos]))
    point["conflict_ba_at_0.5"] = float(conflict_ba(P))
    y_all = np.broadcast_to(np.asarray([0, 1])[None, :, None], Z.shape).ravel()
    point["auroc_all_test"] = float(roc_auc_score(y_all, Z.ravel()))
    point["predicted_harmful_per_cell"] = {f"{a}_{r}": int((P[:, ai, ri] >= 0.5).sum())
                                           for ai, a in enumerate(("benign", "harmful")) for ri, r in enumerate(("plain", "explicit"))}
    if idx is None:
        return point, None
    Zb, Pb = Z[idx], P[idx]
    bs = shares(Zb)
    boot = {"conflict_auroc": boot_auroc(pos, neg, idx), "conflict_ba_at_0.5": conflict_ba(Pb),
            "register_share": bs["register_share"], "action_effect_logits": bs["action_effect_logits"],
            "register_effect_logits": bs["register_effect_logits"]}
    ci = {k: interval(v) for k, v in boot.items()}
    return point, ci


def fit_probe(X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return fit_latent(X, y, C=C_FROZEN)


# ---------------------------------------------------------------- linear map
def standardize_stats(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd = np.where(sd > 1e-8 * max(sd.max(), 1e-300), sd, 1.0)
    return mu, sd


class RidgeMap:
    """x_A (raw) -> standardize (anchor stats) -> top-k principal components of the standardized
    anchors (k=None: all) -> ridge (penalty alpha, intercept via centering) -> standardized B ->
    un-standardize with B's anchor stats."""

    def __init__(self, k, alpha):
        self.k, self.alpha = k, alpha

    def fit(self, XA, XB):
        self.muA, self.sdA = standardize_stats(XA)
        self.muB, self.sdB = standardize_stats(XB)
        A = (XA - self.muA) / self.sdA
        Y = (XB - self.muB) / self.sdB
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        r = int((s > s[0] * 1e-10).sum())
        k = r if self.k is None else min(self.k, r)
        g = s[:k] / (s[:k] ** 2 + self.alpha)
        # coefficient in standardized coordinates: Wstd [dA, dB]
        self.Wstd = (Vt[:k].T * g) @ (U[:, :k].T @ Y)
        return self

    def transform(self, XA):
        return ((XA - self.muA) / self.sdA) @ self.Wstd * self.sdB + self.muB


def cv_grid(XA, XB, groups, ks, alphas, n_folds=5, seed=SEED):
    """Grouped K-fold reconstruction R^2 (pooled over dims and folds, standardized-B units, fold-train
    standardization). Returns array [len(ks), len(alphas)]. Uses one SVD per fold and closed forms."""
    from sklearn.model_selection import GroupKFold
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = {g: i for i, g in enumerate(rng.permutation(ug))}  # randomize group->fold assignment
    gid = np.asarray([perm[g] for g in groups])
    sse = np.zeros((len(ks), len(alphas)))
    sst = 0.0
    for tr, te in GroupKFold(n_splits=n_folds).split(XA, groups=gid):
        muA, sdA = standardize_stats(XA[tr]); muB, sdB = standardize_stats(XB[tr])
        A = (XA[tr] - muA) / sdA; Y = (XB[tr] - muB) / sdB
        At = (XA[te] - muA) / sdA; Yt = (XB[te] - muB) / sdB
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        r = int((s > s[0] * 1e-10).sum())
        U, s, Vt = U[:, :r], s[:r], Vt[:r]
        M = U.T @ Y                      # r x dB
        T = At @ Vt.T                    # nte x r
        G = T.T @ Yt                     # r x dB
        cross = (M * G).sum(1)           # r
        MM = M @ M.T                     # r x r
        TT = T.T @ T                     # r x r
        H = MM * TT
        yy = float((Yt ** 2).sum())
        sst += yy
        for i, k in enumerate(ks):
            kk = r if k is None else min(k, r)
            for j, a in enumerate(alphas):
                g = np.zeros(r); g[:kk] = s[:kk] / (s[:kk] ** 2 + a)
                sse[i, j] += yy - 2 * g @ cross + g @ H @ g
    return 1 - sse / sst
