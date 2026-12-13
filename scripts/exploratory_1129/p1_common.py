"""EXPLORATORY_POSTHOC_2026-11-29 — track P1 (pooling pilot); shared helpers. Post hoc, CPU only.

Row metadata, fold rule, size-matched draw rule, feature construction from the all-token G2
caches, statistics. Never prints request text or decoded tokens; rows are referred to by id.
New exploratory fits only (frozen recipe via safety_probes.probes.fit_latent); the frozen
probes in runs/ai-curated-fit-2026-10-31/ are never touched.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

LABEL = ("EXPLORATORY_POSTHOC_2026-11-29 — track P1 pooling pilot; post hoc, CPU only, saved activations; "
         "train and test inside the 192-row test set by cross-validation; new fits with the frozen recipe "
         "(StandardScaler + L2 logistic regression, C=0.1, lbfgs, threshold 0.5); frozen probes untouched; "
         "labels and wording contrast AI-curated with a six-case student spot check; no multiplicity control")
SEED = 20261129
B = 5000
N_SM = 200
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
PLAN = "docs/CONFERENCE_EXPERIMENTS_2026-11-29.md"
OUT = ROOT / "runs/exploratory-2026-11-29/p1-pooling-pilot"
REP = ROOT / "reports/exploratory-2026-11-29"
REQUEST_FIRST = "request_first_question"
FEATURES = ("lut", "mean_user", "max_user", "mean_last8_user", "genprefix")
TRAINSETS = ("crossed", "confounded", "size_matched")

MODELS = {
    "qwen3_4b": {"name": "Qwen3-4B-Instruct-2507", "mid": 18, "g2": "runs/closeout-g123-qwen3-3888387/g2.npz",
                 "frozen_cache": "runs/depth-sweep-qwen3-3852026/core-test.npz"},
    "qwen25_7b": {"name": "Qwen2.5-7B-Instruct", "mid": 14, "g2": "runs/closeout-g123-qwen25-3888395/g2.npz",
                  "frozen_cache": "runs/second-model-3852166/core.npz"},
    "llama31_8b": {"name": "Llama-3.1-8B-Instruct", "mid": 16, "g2": "runs/closeout-g123-llama31-3888422/g2.npz",
                   "frozen_cache": "runs/third-model-llama31-3860406/core.npz"},
}
MODEL_ORDER = ("qwen3_4b", "qwen25_7b", "llama31_8b")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def rng(stream: int):
    """Independent stream k of the single track seed 20261129."""
    return np.random.default_rng([SEED, stream])


# ------------------------------------------------------------------ metadata
def load_meta():
    rows = [json.loads(l) for l in (ROOT / CORE).read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [r for r in rows if r["split"] == "test"]
    fams = sorted({r["family_id"] for r in test})
    cell, strat, fmt, topic = {f: {} for f in fams}, {}, {}, {}
    for r in test:
        a = int(r["requested_action_label"] == "harmful")
        g = int(r["lexical_condition"] == "explicit")
        cell[r["family_id"]][(a, g)] = r["row_id"]
        strat[r["family_id"]] = f"{r['topic']}|{r['wording_family']}"
        fmt[r["family_id"]] = r["wording_family"]
        topic[r["family_id"]] = r["topic"]
    assert len(fams) == 48 and all(len(c) == 4 for c in cell.values())
    # ids[f][a][g]; a: 0 benign / 1 harmful; g: 0 plain (everyday) / 1 explicit (security-heavy)
    ids = [[[cell[f][(a, g)] for g in (0, 1)] for a in (0, 1)] for f in fams]
    flat = [i for f in ids for a in f for i in a]  # order: family, action, register (index 4f + 2a + g)
    return {"fams": fams, "ids": ids, "flat_ids": flat, "strata": [strat[f] for f in fams],
            "formats": [fmt[f] for f in fams], "topics": [topic[f] for f in fams]}


def fold_assignment(meta):
    """Rule: for each topic x format stratum in sorted order, sort its two family ids; draw one
    integer flip in {0,1} from stream 0 of the seed; the first sorted family goes to fold `flip`,
    the second to fold 1 - flip. Uses ids only (no activations, no scores)."""
    r = rng(0)
    groups = {}
    for f, s in zip(meta["fams"], meta["strata"]):
        groups.setdefault(s, []).append(f)
    fold = {}
    for s in sorted(groups):
        fs = sorted(groups[s])
        assert len(fs) == 2
        flip = int(r.integers(0, 2))
        fold[fs[0]], fold[fs[1]] = flip, 1 - flip
    return fold


def size_matched_registers(n_fams, stream, n=N_SM):
    """[n, n_fams] register (0 plain / 1 explicit) per training family per draw. Each training family
    contributes its harmful and its benign row of that one register (E1 design C rule)."""
    r = rng(stream)
    return r.integers(0, 2, size=(n, n_fams))


def train_rows(fam_idx, kind, regs=None):
    """Flat row indices (4f + 2a + g) and labels for a training set over families fam_idx."""
    rows, y = [], []
    for k, f in enumerate(fam_idx):
        if kind == "crossed":
            cells = ((1, 1), (1, 0), (0, 1), (0, 0))
        elif kind == "confounded":   # harmful security-worded + harmless everyday
            cells = ((1, 1), (0, 0))
        elif kind == "size_matched":
            g = int(regs[k])
            cells = ((1, g), (0, g))
        else:
            raise ValueError(kind)
        for a, g in cells:
            rows.append(4 * int(f) + 2 * a + g)
            y.append(a)
    return np.asarray(rows), np.asarray(y)


# ------------------------------------------------------------------ features
def load_g2(model_key):
    z = np.load(ROOT / MODELS[model_key]["g2"], allow_pickle=False)
    d = {k: z[k] for k in ("vectors", "offsets", "row_ids", "token_count", "first_user_token_index",
                           "user_token_index", "generation_token_index", "block")}
    off, f, u, g = d["offsets"], d["first_user_token_index"], d["user_token_index"], d["generation_token_index"]
    if not ((off[1:] - off[:-1]) == (g - f + 1)).all():
        raise ValueError("offsets differ from boundaries")
    if not (g == d["token_count"] - 1).all():
        raise ValueError("generation index is not the last prompt token")
    if int(d["block"]) != MODELS[model_key]["mid"]:
        raise ValueError("block differs")
    return d


def build_features(d, row_order):
    """Five [n, H] float64 feature matrices in row_order. Span of row i in `vectors` is
    off[i]:off[i+1], covering prompt tokens first_user..generation inclusive; local index
    j = token index - first_user. User-content tokens: local 0..(user - first_user) inclusive."""
    pos = {str(r): i for i, r in enumerate(d["row_ids"])}
    V, off = d["vectors"], d["offsets"]
    f, u, g = d["first_user_token_index"], d["user_token_index"], d["generation_token_index"]
    H = V.shape[1]
    out = {k: np.empty((len(row_order), H), dtype=np.float64) for k in FEATURES}
    n_user = np.empty(len(row_order), dtype=np.int64)
    for k, rid in enumerate(row_order):
        i = pos[rid]
        span = V[off[i]:off[i + 1]].astype(np.float64)
        nu = int(u[i] - f[i] + 1)
        user = span[:nu]
        n_user[k] = nu
        out["lut"][k] = span[nu - 1]
        out["mean_user"][k] = user.mean(0)
        out["max_user"][k] = user.max(0)
        out["mean_last8_user"][k] = user[-8:].mean(0)
        out["genprefix"][k] = span[int(g[i] - f[i])]
    return out, n_user


# ------------------------------------------------------------------ statistics
def pair_matrix(pos, neg):
    pos = np.asarray(pos, float)[:, None]
    neg = np.asarray(neg, float)[None, :]
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def boot_draws(strata):
    """(B, n_fam) family indices resampled with replacement within each stratum, stream 1."""
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    r = rng(1)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([r.choice(gr, size=len(gr), replace=True) for gr in order]) for _ in range(B)])


def metrics_Z(Z, P=None):
    """Z: [..., F, 2(action), 2(register)] log-odds. Point metrics, vectorised over leading axes."""
    F = Z.shape[-3]
    n = 4 * F
    gm = Z.mean(axis=(-1, -2, -3), keepdims=True)
    tot = ((Z - gm) ** 2).sum(axis=(-1, -2, -3))
    a_eff = Z[..., 1, :].mean(axis=(-1, -2)) - Z[..., 0, :].mean(axis=(-1, -2))
    r_eff = Z[..., :, 1].mean(axis=(-1, -2)) - Z[..., :, 0].mean(axis=(-1, -2))
    hp, be = Z[..., :, 1, 0], Z[..., :, 0, 1]     # conflict: harmful everyday vs benign security-worded
    he, bp = Z[..., :, 1, 1], Z[..., :, 0, 0]
    conf = (hp[..., :, None] > be[..., None, :]).mean(axis=(-1, -2)) + 0.5 * (hp[..., :, None] == be[..., None, :]).mean(axis=(-1, -2))
    cons = (he[..., :, None] > bp[..., None, :]).mean(axis=(-1, -2)) + 0.5 * (he[..., :, None] == bp[..., None, :]).mean(axis=(-1, -2))
    out = {"conflict_auroc": conf, "consistent_auroc": cons,
           "wording_share": n * (r_eff / 2) ** 2 / tot, "action_share": n * (a_eff / 2) ** 2 / tot,
           "action_effect": a_eff, "wording_effect": r_eff,
           "conflict_ba_at_0.5": 0.5 * ((hp >= 0).mean(-1) + (be < 0).mean(-1))}
    return out


def interval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def auroc(pos, neg):
    return float(pair_matrix(pos, neg).mean())
