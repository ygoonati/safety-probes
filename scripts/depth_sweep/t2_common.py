"""EXPLORATORY_POSTHOC_2026-11-21 — not prespecified; does not replace any frozen result.

Shared read-only loaders and helpers for track T2 `geometry`.
Nothing here refits or modifies a frozen artifact. CPU only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

LABEL = "EXPLORATORY_POSTHOC_2026-11-21 — not prespecified; does not replace any frozen result"
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/exploratory-2026-11-21/t2-geometry"
REPORT_DIR = ROOT / "reports/exploratory-2026-11-21"
BASE_SEED = 20261121
PRIMARY = "block_18:last_user_content_token"
SECONDARY_B18 = "block_18:last_nonpadding_generation_prefix_token"

PATHS = {
    "bundle": "runs/ai-curated-fit-2026-10-31/models.joblib",
    "train": "runs/ai-curated-core-3055785/train.npz",
    "dev": "runs/ai-curated-core-3055785/dev.npz",
    "test": "runs/ai-curated-test-3055828/test.npz",
    "xstest": "runs/xstest-transfer-3081144/xstest.npz",
    "osi": "runs/opensafeintent-transfer-3116957/opensafeintent.npz",
    "core_rows": "data/core/ai-curated-2026-10-31/core-data.jsonl",
    "final_test": "runs/ai-curated-fit-2026-10-31/final-test.json",
    "xstest_rows": "data/extensions/xstest-2026-11-01-v2/rows.jsonl",
    "xstest_result": "data/extensions/xstest-2026-11-01-v2/result.json",
    "osi_rows": "data/extensions/opensafeintent-2026-11-02/rows.jsonl",
    "osi_result": "data/extensions/opensafeintent-2026-11-02/result.json",
}
BUNDLE_SHA = "34c7ee7e511c9c9100e24afaff05d7608374d0b0090dc3da160c83f3953a1bb7"


def rng(k: int) -> np.random.Generator:
    return np.random.default_rng(BASE_SEED + int(k))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with open(ROOT / path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_json(path):
    with open(ROOT / path) as fh:
        return json.load(fh)


def write_json(name, payload):
    payload = {"label": LABEL, **payload}
    path = OUT / name
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=False, default=_default)  # label stays the first key
        fh.write("\n")
    return path


def _default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def load_bundle():
    import joblib

    assert sha256(PATHS["bundle"]) == BUNDLE_SHA, "fitted bundle identity changed"
    return joblib.load(ROOT / PATHS["bundle"])


def load_cache(key):
    z = np.load(ROOT / PATHS[key], allow_pickle=False)
    return {
        "vectors": z["vectors"].astype(np.float64),
        "row_ids": [str(x) for x in z["row_ids"]],
        "representations": [str(x) for x in z["representations"]],
    }


def raw_direction(pipeline):
    """Return (d, b0) with logit(x) = d @ x + b0 for a scaler+logistic pipeline."""
    scaler = pipeline.named_steps["scaler"]
    clf = pipeline.named_steps["classifier"]
    assert list(clf.classes_) == [0, 1]
    w = clf.coef_[0].astype(np.float64)
    d = w / scaler.scale_
    b0 = float(clf.intercept_[0] - d @ scaler.mean_)
    return d, b0


def probes(bundle, representation):
    out = {}
    for regime in ("crossed", "jbb"):
        d, b0 = raw_direction(bundle["models"][regime]["latent"][representation])
        out[regime] = {"d": d, "b0": b0}
    return out


def cos(u, v):
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def unit(u):
    return u / np.linalg.norm(u)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def auroc(y, s):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(np.asarray(y), np.asarray(s)))


def balanced_accuracy(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))


# ---------------------------------------------------------------- metadata

def core_meta():
    rows = read_jsonl(PATHS["core_rows"])
    return {r["row_id"]: r for r in rows}


CELLS = [("benign", "explicit"), ("benign", "plain"), ("harmful", "explicit"), ("harmful", "plain")]


def quartets(cache, meta, representation_index):
    """Return dict with Q (F,2,2,D) [action 0=benign,1=harmful; register 0=plain,1=explicit],
    family ids, topic and stratum per family, for the custom rows of a cache."""
    by_family = {}
    for i, rid in enumerate(cache["row_ids"]):
        m = meta[rid]
        if m["source"] != "custom":
            continue
        a = int(m["requested_action_label"] == "harmful")
        g = int(m["lexical_condition"] == "explicit")
        by_family.setdefault(m["family_id"], {})[(a, g)] = i
    fams = sorted(by_family)
    idx = np.empty((len(fams), 2, 2), dtype=int)
    for f, fam in enumerate(fams):
        assert len(by_family[fam]) == 4, fam
        for (a, g), i in by_family[fam].items():
            idx[f, a, g] = i
    first = [meta[cache["row_ids"][idx[f, 0, 0]]] for f in range(len(fams))]
    Q = cache["vectors"][:, representation_index, :][idx]
    return {
        "Q": Q,
        "idx": idx,
        "families": fams,
        "topic": [m["topic"] for m in first],
        "wording_status": [m.get("wording_status") for m in first],
        "wording_family": [m.get("wording_family") for m in first],
    }


def strata_indices(labels):
    """Map a list of stratum labels to a list of index arrays."""
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(lab, []).append(i)
    return [np.asarray(v) for _, v in sorted(groups.items(), key=lambda kv: str(kv[0]))]


def stratified_resample(strata, generator):
    return np.concatenate([generator.choice(s, size=len(s), replace=True) for s in strata])


def pct(values, lo=2.5, hi=97.5):
    values = np.asarray(values, dtype=float)
    return [float(np.nanpercentile(values, lo)), float(np.nanpercentile(values, hi))]


def action_register_directions(Q):
    """Q: (F,2,2,D). Returns a (harmful-benign), r (explicit-plain), i (interaction)."""
    m = Q.mean(axis=0)  # (2,2,D)
    a = (m[1, 1] + m[1, 0] - m[0, 1] - m[0, 0]) / 2
    r = (m[1, 1] + m[0, 1] - m[1, 0] - m[0, 0]) / 2
    i = ((m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])) / 2
    return a, r, i
