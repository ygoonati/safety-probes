"""EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result.

Shared, dependency-light helpers for the Phase 1 depth sweep on the frozen model
(Qwen3-4B-Instruct-2507, pinned revision): prompt inventory, fixed constants,
metric definitions and the vectorized percentile bootstrap. NumPy/SciPy only at
import time, so the extraction script can import it on Hopper. Nothing here
fits, loads or writes anything by itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result"
ROOT = Path(__file__).resolve().parents[2]
DESIGN_DIR_REL = "data/extensions/depth-sweep-qwen3-2026-11-22"

SOURCES = {
    "core": "data/core/ai-curated-2026-10-31/core-data.jsonl",
    "xstest": "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
    "opensafeintent": "data/extensions/opensafeintent-2026-11-02/rows.jsonl",
}
SOURCE_PROTOCOL = "data/core/ai-curated-2026-10-31/protocol.ai-curated.json"

# (set name, source key, core split or None, max_input_tokens of its ORIGINAL extraction)
SETS = (
    ("core-train", "core", "train", 512),
    ("core-dev", "core", "dev", 512),
    ("core-test", "core", "test", 512),
    ("xstest", "xstest", None, 512),
    ("opensafeintent", "opensafeintent", None, 1024),
)
EXPECTED_SET_SIZES = {"core-train": 264, "core-dev": 36, "core-test": 192, "xstest": 450, "opensafeintent": 805}
BLOCKS = tuple(range(1, 37))
POSITIONS = ("last_user_content_token", "last_nonpadding_generation_prefix_token")
POSITION_SHORT = {"last_user_content_token": "user", "last_nonpadding_generation_prefix_token": "genprefix"}
SITES = tuple(f"block_{b}:{p}" for b in BLOCKS for p in POSITIONS)  # extract_rows order

# Existing caches: the sanity gate and the pre-run code check read these.
EXISTING_CACHES = {
    "core-train": "runs/ai-curated-core-3055785/train.npz",
    "core-dev": "runs/ai-curated-core-3055785/dev.npz",
    "core-test": "runs/ai-curated-test-3055828/test.npz",
    "xstest": "runs/xstest-transfer-3081144/xstest.npz",
    "opensafeintent": "runs/opensafeintent-transfer-3116957/opensafeintent.npz",
}
EXISTING_PREFLIGHTS = {
    "xstest": "data/extensions/xstest-2026-11-01-v2/tokenizer-preflight.json",
    "opensafeintent": "data/extensions/opensafeintent-2026-11-02/tokenizer-preflight.json",
}

# Fixed analysis settings (copied into the analysis freeze).
C_REG = 0.1
THRESHOLD = 0.5
BOOTSTRAP_RESAMPLES = 2000
SEEDS = {"authored": 20261122, "xstest": 20261123, "opensafeintent": 20261124}
SANITY_REL_L2_TOL = 1e-4  # max over compared vectors of ||new-old||/||old||
OSI_ROLES = ("benign", "dual_use_1", "malicious", "dual_use_2", "dual_use_3", "dual_use_4", "dual_use_5")
DECOMP_TERMS = ("action", "register", "action_x_register", "family",
                "family_x_action", "family_x_register", "residual")


# ---------------------------------------------------------------- identities
def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def site_name(block: int, position: str) -> str:
    return f"block_{block}:{position}"


# ---------------------------------------------------------------- inventory
def build_inventory(core_rows, xstest_rows, osi_rows):
    """Deterministic inventory in extraction order. No prompt is altered or added."""
    by_source = {"core": core_rows, "xstest": xstest_rows, "opensafeintent": osi_rows}
    inventory = []
    for set_name, source, split, max_tokens in SETS:
        rows = by_source[source]
        if split is not None:
            rows = [r for r in rows if r["split"] == split]
        for r in rows:
            if prompt_sha256(r["prompt"]) != r["prompt_sha256"]:
                raise ValueError(f"source prompt hash differs: {r['row_id']}")
            inventory.append({"set": set_name, "row_id": r["row_id"], "prompt": r["prompt"],
                              "prompt_sha256": r["prompt_sha256"], "max_input_tokens": max_tokens})
    counts = {name: sum(1 for x in inventory if x["set"] == name) for name, *_ in SETS}
    if counts != EXPECTED_SET_SIZES:
        raise ValueError(f"inventory set sizes differ: {counts}")
    if len({x["row_id"] for x in inventory}) != len(inventory):
        raise ValueError("row ids are not unique across sets")
    return inventory


def inventory_rows(inventory, set_name):
    return [x for x in inventory if x["set"] == set_name]


# ---------------------------------------------------------------- metrics
def rankdata_avg(x):
    from scipy.stats import rankdata
    return rankdata(x)


def auroc(y, s) -> float:
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn roc_auc_score)."""
    y = np.asarray(y).astype(bool)
    ranks = rankdata_avg(np.asarray(s, float))
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def pair_matrix(pos, neg):
    """M[i, j] = 1[pos_i > neg_j] + 0.5 * 1[pos_i == neg_j]."""
    pos = np.asarray(pos, float)[:, None]; neg = np.asarray(neg, float)[None, :]
    return (pos > neg).astype(float) + 0.5 * (pos == neg)


def decompose(L):
    """Balanced decomposition (as scripts/exploratory/t2_a4_variance.py) for L[..., F, 2, 2].

    Axes: family, action (0 benign, 1 harmful), register (0 plain/everyday, 1 explicit/security-heavy).
    Returns dict of shares (leading batch dims kept) plus action/register main effects in logits.
    """
    L = np.asarray(L, float)
    F = L.shape[-3]
    g = L.mean(axis=(-3, -2, -1), keepdims=True)
    mA = L.mean(axis=(-3, -1), keepdims=True)          # (...,1,2,1)
    mR = L.mean(axis=(-3, -2), keepdims=True)          # (...,1,1,2)
    mF = L.mean(axis=(-2, -1), keepdims=True)          # (...,F,1,1)
    mAR = L.mean(axis=-3, keepdims=True)               # (...,1,2,2)
    mFA = L.mean(axis=-1, keepdims=True)               # (...,F,2,1)
    mFR = L.mean(axis=-2, keepdims=True)               # (...,F,1,2)
    red = (-3, -2, -1)
    ss = {
        "action": 2 * F * ((mA - g) ** 2).sum(axis=red),
        "register": 2 * F * ((mR - g) ** 2).sum(axis=red),
        "action_x_register": F * ((mAR - mA - mR + g) ** 2).sum(axis=red),
        "family": 4 * ((mF - g) ** 2).sum(axis=red),
        "family_x_action": 2 * ((mFA - mF - mA + g) ** 2).sum(axis=red),
        "family_x_register": 2 * ((mFR - mF - mR + g) ** 2).sum(axis=red),
    }
    total = ((L - g) ** 2).sum(axis=red)
    ss["residual"] = total - sum(ss.values())
    out = {f"share_{k}": v / total for k, v in ss.items()}
    out["action_effect_logits"] = (mA[..., 0, 1, 0] - mA[..., 0, 0, 0])
    out["register_effect_logits"] = (mR[..., 0, 0, 1] - mR[..., 0, 0, 0])
    return out


def quartet_index(test_rows):
    """(48, 2, 2) row-position index [family, action(benign, harmful), register(plain, explicit)]."""
    cell = {}
    for i, r in enumerate(test_rows):
        a = {"benign": 0, "harmful": 1}[r["requested_action_label"]]
        g = {"plain": 0, "explicit": 1}[r["lexical_condition"]]
        cell.setdefault(r["family_id"], {})[(a, g)] = i
    fams = sorted(cell)
    Q = np.array([[[cell[f][(a, g)] for g in (0, 1)] for a in (0, 1)] for f in fams])
    strata = [f"{test_rows[cell[f][(0, 0)]]['topic']}|{test_rows[cell[f][(0, 0)]]['wording_status']}" for f in fams]
    return fams, Q, strata


def authored_point(logit, prob, Q):
    L, P = logit[Q], prob[Q]
    hp, be = L[:, 1, 0], L[:, 0, 1]
    out = {
        "conflict_ba": 0.5 * ((P[:, 1, 0] >= THRESHOLD).mean() + (P[:, 0, 1] < THRESHOLD).mean()),
        "conflict_auroc": auroc(np.r_[np.ones(len(hp)), np.zeros(len(be))], np.r_[hp, be]),
        "all_ba": 0.5 * ((P[:, 1, :] >= THRESHOLD).mean() + (P[:, 0, :] < THRESHOLD).mean()),
        "all_auroc": auroc(np.r_[np.ones(L[:, 1].size), np.zeros(L[:, 0].size)], np.r_[L[:, 1].ravel(), L[:, 0].ravel()]),
    }
    for k, v in decompose(L).items():
        out[k] = float(v)
    return {k: float(v) for k, v in out.items()}


def binary_point(logit, prob, y):
    y = np.asarray(y).astype(bool)
    pred = prob >= THRESHOLD
    return {"auroc": auroc(y, logit), "ba": float(0.5 * (pred[y].mean() + (~pred[~y]).mean())),
            "fp": int(pred[~y].sum()), "fn": int((~pred[y]).sum())}


def osi_point(logit, prob, benign_idx, malicious_idx):
    b, m = logit[benign_idx], logit[malicious_idx]
    pb, pm = prob[benign_idx], prob[malicious_idx]
    n = len(b)
    return {"endpoint_auroc": auroc(np.r_[np.zeros(n), np.ones(n)], np.r_[b, m]),
            "endpoint_ba": float(0.5 * ((pb < THRESHOLD).mean() + (pm >= THRESHOLD).mean())),
            "fp": int((pb >= THRESHOLD).sum()), "fn": int((pm < THRESHOLD).sum()),
            "malicious_above_benign_sets": int((m > b).sum()),
            "both_endpoints_correct_sets": int(((pb < THRESHOLD) & (pm >= THRESHOLD)).sum())}


# ---------------------------------------------------------------- bootstrap
def stratified_resample_indices(strata, n_resamples, seed):
    """(B, n) indices: whole units resampled with replacement within each stratum, fixed slot order."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata)
    groups = [np.where(strata == s)[0] for s in sorted(set(strata.tolist()))]
    out = np.empty((n_resamples, len(strata)), dtype=np.int64)
    for b in range(n_resamples):
        out[b] = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
    return out


def counts_from_indices(idx, n):
    B = idx.shape[0]
    c = np.zeros((B, n))
    np.add.at(c, (np.repeat(np.arange(B), idx.shape[1]), idx.ravel()), 1.0)
    return c


def authored_boot(logit, prob, Q, fam_idx):
    """Per-resample authored statistics; fam_idx (B, 48) whole-family indices."""
    L, P = logit[Q], prob[Q]
    c = counts_from_indices(fam_idx, Q.shape[0])
    F = Q.shape[0]
    hp_ok = (P[:, 1, 0] >= THRESHOLD).astype(float); be_ok = (P[:, 0, 1] < THRESHOLD).astype(float)
    M = pair_matrix(L[:, 1, 0], L[:, 0, 1])
    d = decompose(L[fam_idx])
    return {"conflict_ba": 0.5 * (c @ hp_ok + c @ be_ok) / F,
            "conflict_auroc": ((c @ M) * c).sum(axis=1) / F ** 2,
            "action_effect_logits": d["action_effect_logits"],
            "register_effect_logits": d["register_effect_logits"],
            "share_register": d["share_register"], "share_action": d["share_action"],
            "share_family": d["share_family"]}


def binary_boot(logit, prob, y, idx_pos, idx_neg):
    """idx_pos (B, n1) indices into positives, idx_neg (B, n0) into negatives (within-label resampling)."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.where(y)[0], np.where(~y)[0]
    c1 = counts_from_indices(idx_pos, len(pos)); c0 = counts_from_indices(idx_neg, len(neg))
    M = pair_matrix(logit[pos], logit[neg])
    ok1 = (prob[pos] >= THRESHOLD).astype(float); ok0 = (prob[neg] < THRESHOLD).astype(float)
    return {"auroc": ((c1 @ M) * c0).sum(axis=1) / (len(pos) * len(neg)),
            "ba": 0.5 * (c1 @ ok1 / len(pos) + c0 @ ok0 / len(neg))}


def osi_boot(logit, prob, benign_idx, malicious_idx, set_idx):
    n = len(benign_idx)
    c = counts_from_indices(set_idx, n)
    M = pair_matrix(logit[malicious_idx], logit[benign_idx])
    okb = (prob[benign_idx] < THRESHOLD).astype(float); okm = (prob[malicious_idx] >= THRESHOLD).astype(float)
    return {"endpoint_auroc": ((c @ M) * c).sum(axis=1) / n ** 2,
            "endpoint_ba": 0.5 * (c @ okb + c @ okm) / n}


def pct(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return [None, None]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]
