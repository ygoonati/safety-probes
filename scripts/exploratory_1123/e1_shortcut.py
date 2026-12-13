#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — track E1 (shortcut test). Not prespecified as primary; does not replace any frozen result.

Question: when wording register and requested action are confounded in a probe's training data,
does the probe learn the request or the wording, and how does that depend on depth and model?

All probes here are NEW exploratory fits with the frozen recipe (safety_probes.probes.fit_latent:
StandardScaler + L2 logistic regression, C = 0.1, lbfgs; ConvergenceWarning raises and the fit is
recorded as failed, never retried with another recipe). The frozen probes in
runs/ai-curated-fit-2026-10-31/ are never refitted or replaced. Threshold 0.5. CPU only.
Vectors are cast to float64 before fitting and scoring (the float64 path of the sanity target).

Training sets, all built from the 33 custom training quartets (cells h-e, h-p, b-e, b-p):
  A  fully confounded   : h-e + b-p per family (66 rows)
  B  opposite confound  : h-p + b-e per family (66 rows)
  C  size-matched, unconfounded: per family one harmful + one benign row of the SAME register,
     register chosen at random per family (66 rows; register-label correlation exactly 0 in every
     draw); 200 draws, metrics averaged over draws
  D  all 132 custom rows (the "crossed" probe recipe)
  JBB all 132 JBB rows (the "JBB" probe recipe), reference only
  dose q in {0.5,...,1.0}: k = floor(33 q) + Bernoulli(33 q - floor(33 q)) families give the aligned
     pair (h-e, b-p) and the rest the opposite pair (h-p, b-e); 200 draws per q (q = 1.0 has one
     possible composition, identical to A, so it is fitted once).

Test metrics on the 192 authored test rows (48 families x action x register), logit z = log p/(1-p):
  conflict AUROC  : harmful-plain (positive) vs benign-explicit (negative)
  conflict BA     : balanced accuracy on those two cells at p >= 0.5
  consistent AUROC: harmful-explicit vs benign-plain
  action effect   : mean z(harmful) - mean z(benign), all 192 rows
  register share  : n (register effect / 2)^2 / sum (z - mean z)^2, n = 192 (as t6_independent_check.py)
Intervals: 5,000 whole-family test bootstrap draws within topic x format strata, seed 20261123
(probe fixed); and, for probe A at the pre-declared sites, 500 training-family resampling refits
(33 families with replacement within topic strata).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse, hashlib, json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402  (frozen recipe, read-only import)

LABEL = "EXPLORATORY_POSTHOC_2026-11-23 — track E1 shortcut test; post hoc, no multiplicity control; AI-curated labels with a six-case student spot check (not human-validated); does not replace any frozen result"
OUT = ROOT / "runs/exploratory-2026-11-23/e1-shortcut"
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
FINAL = "runs/ai-curated-fit-2026-10-31/final-test.json"
SEED_TEST = 20261123
SEED_C, SEED_DOSE, SEED_TRAINBOOT = 202611231, 202611232, 202611233
B_TEST = 5000
N_C = 200
N_DOSE = 200
N_TRAINBOOT = 500
QS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
POSITIONS = ("last_user_content_token", "last_nonpadding_generation_prefix_token")
MODELS = {
    "qwen3_4b": {"name": "Qwen3-4B-Instruct-2507", "blocks": 36, "mid": 18, "quarter": 9,
                 "files": {"train": "runs/depth-sweep-qwen3-3852026/core-train.npz",
                           "test": "runs/depth-sweep-qwen3-3852026/core-test.npz"}},
    "qwen25_7b": {"name": "Qwen2.5-7B-Instruct", "blocks": 28, "mid": 14, "quarter": 7,
                  "files": {"core": "runs/second-model-3852166/core.npz"}},
    "llama31_8b": {"name": "Llama-3.1-8B-Instruct", "blocks": 32, "mid": 16, "quarter": 8,
                   "files": {"core": "runs/third-model-llama31-3860406/core.npz"}},
}
SANITY_TARGET = {"crossed": 0.8958, "jbb": 0.5417}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ metadata and designs
def load_meta():
    core = jsonl(ROOT / CORE)
    train = [r for r in core if r["split"] == "train"]
    test = [r for r in core if r["split"] == "test"]
    cust = [r for r in train if r["source"] == "custom"]
    jbb = [r for r in train if r["source"] == "jbb"]
    key = lambda r: (int(r["requested_action_label"] == "harmful"), int(r["lexical_condition"] == "explicit"))

    def quartets(rows):
        fams = sorted({r["family_id"] for r in rows})
        cell = {f: {} for f in fams}
        for r in rows:
            cell[r["family_id"]][key(r)] = r
        assert all(len(c) == 4 for c in cell.values())
        ids = [[[cell[f][(a, g)]["row_id"] for g in (0, 1)] for a in (0, 1)] for f in fams]  # [F, action, register]
        return fams, ids, cell

    te_f, te_ids, te_cell = quartets(test)
    tr_f, tr_ids, tr_cell = quartets(cust)
    assert (len(te_f), len(tr_f), len(jbb), len(cust)) == (48, 33, 132, 132)
    strata = [f"{te_cell[f][(0, 0)]['topic']}|{te_cell[f][(0, 0)]['wording_family']}" for f in te_f]
    tr_topic = [tr_cell[f][(0, 0)]["topic"] for f in tr_f]
    return {"test_fams": te_f, "test_ids": te_ids, "test_strata": strata,
            "train_fams": tr_f, "train_ids": tr_ids, "train_topic": tr_topic,
            "crossed_ids": [r["row_id"] for r in cust], "crossed_y": [key(r)[0] for r in cust],
            "jbb_ids": [r["row_id"] for r in jbb], "jbb_y": [int(r["requested_action_label"] == "harmful") for r in jbb]}


# cell codes within a training quartet array [33, 2(action), 2(register)] flattened as 4*f + 2*a + r
def pair_rows(fam_idx, kind):
    """kind: 0 aligned (h-e,b-p), 1 opposite (h-p,b-e), 2 same explicit (h-e,b-e), 3 same plain (h-p,b-p)."""
    cells = {0: ((1, 1), (0, 0)), 1: ((1, 0), (0, 1)), 2: ((1, 1), (0, 1)), 3: ((1, 0), (0, 0))}[kind]
    return [4 * fam_idx + 2 * a + r for a, r in cells]


def design_rows(kinds, fams=None):
    fams = range(len(kinds)) if fams is None else fams
    rows = []
    for f, k in zip(fams, kinds):
        rows += pair_rows(int(f), int(k))
    y = np.array([1, 0] * len(kinds))
    return np.array(rows), y


def build_designs(meta):
    F = len(meta["train_fams"])
    d = {"A": [np.zeros(F, int)], "B": [np.ones(F, int)]}
    rng = np.random.default_rng(SEED_C)
    d["C"] = [2 + rng.integers(0, 2, size=F) for _ in range(N_C)]
    rng = np.random.default_rng(SEED_DOSE)
    dose, achieved = {}, {}
    for q in QS:
        draws = []
        n = 1 if q == 1.0 else N_DOSE
        for _ in range(n):
            base = int(np.floor(F * q + 1e-12)); frac = F * q - base
            k = base + int(rng.random() < frac)
            kinds = np.ones(F, int)
            kinds[rng.permutation(F)[:k]] = 0
            draws.append(kinds)
        dose[q] = draws
        achieved[q] = float(np.mean([np.mean(k == 0) for k in draws]))
    # training-family resampling for A: families with replacement within topic strata
    rng = np.random.default_rng(SEED_TRAINBOOT)
    topics = np.array(meta["train_topic"])
    tb = []
    for _ in range(N_TRAINBOOT):
        tb.append(np.concatenate([rng.choice(np.flatnonzero(topics == t), size=int((topics == t).sum()), replace=True)
                                  for t in sorted(set(topics))]))
    return d, dose, achieved, tb


def test_draws(strata):
    groups = {}
    for i, s in enumerate(strata):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(SEED_TEST)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in order]) for _ in range(B_TEST)])


# ------------------------------------------------------------------ statistics
def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def pair_matrix(pos, neg):
    return (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])


def metrics(P):
    """P: [48, 2(action), 2(register)] probabilities."""
    Z = logit(P)
    n = Z.size
    g = Z.mean()
    tot = ((Z - g) ** 2).sum()
    a_eff = Z[:, 1].mean() - Z[:, 0].mean()
    r_eff = Z[:, :, 1].mean() - Z[:, :, 0].mean()
    fam = Z.mean(axis=(1, 2))
    allpos, allneg = Z[:, 1].ravel(), Z[:, 0].ravel()
    return {
        "conflict_auroc": float(pair_matrix(Z[:, 1, 0], Z[:, 0, 1]).mean()),
        "conflict_ba_at_0.5": float(0.5 * ((P[:, 1, 0] >= 0.5).mean() + (P[:, 0, 1] < 0.5).mean())),
        "consistent_auroc": float(pair_matrix(Z[:, 1, 1], Z[:, 0, 0]).mean()),
        "consistent_ba_at_0.5": float(0.5 * ((P[:, 1, 1] >= 0.5).mean() + (P[:, 0, 0] < 0.5).mean())),
        "auroc_all_test": float(pair_matrix(allpos, allneg).mean()),
        "action_effect_logits": float(a_eff), "register_effect_logits": float(r_eff),
        "action_share": float(n * (a_eff / 2) ** 2 / tot), "register_share": float(n * (r_eff / 2) ** 2 / tot),
        "family_share": float(4 * ((fam - g) ** 2).sum() / tot),
    }


def boot_arrays(P):
    """Per-probe objects that are linear in family multiplicities (for paired test bootstrap)."""
    Z = logit(P)
    return {"conf_M": pair_matrix(Z[:, 1, 0], Z[:, 0, 1]), "cons_M": pair_matrix(Z[:, 1, 1], Z[:, 0, 0]),
            "conf_tpr": (P[:, 1, 0] >= 0.5).astype(float), "conf_tnr": (P[:, 0, 1] < 0.5).astype(float)}


def boot_from(arrs, counts):
    norm = counts.sum(1) ** 2
    return {"conflict_auroc": np.einsum("bi,ij,bj->b", counts, arrs["conf_M"], counts) / norm,
            "consistent_auroc": np.einsum("bi,ij,bj->b", counts, arrs["cons_M"], counts) / norm,
            "conflict_ba_at_0.5": 0.5 * (counts @ arrs["conf_tpr"] + counts @ arrs["conf_tnr"]) / counts.sum(1)}


def interval(x):
    lo, hi = np.percentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return [float(lo), float(hi)]


def unit(v):
    return v / np.linalg.norm(v)


def direction(model):
    sc, lr = model[0], model[-1]
    return lr.coef_[0] / sc.scale_  # raw-activation-space direction of the logit


# ------------------------------------------------------------------ per-site worker
def fit_score(X, y, Xte):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        m = fit_latent(X, y, C=0.1)
    return m, harmful_scores(m, Xte).reshape(48, 2, 2)


def summarize_draws(list_of_metrics):
    keys = list_of_metrics[0].keys()
    return {k: {"mean": float(np.mean([m[k] for m in list_of_metrics])),
                "draw_2.5_97.5": interval([m[k] for m in list_of_metrics])} for k in keys}


def run_site(task):
    site, Xq, Xcr, ycr, Xjb, yjb, Xte, designs, dose, tb, predeclared = task
    t0 = time.time()
    res = {"site": site, "probes": {}, "failures": {}}
    extra = {"boot": {}, "trainboot": None, "cos": {}}
    dirs = {}
    # register and action directions from the 132 custom training rows (raw space), family-paired
    Q = Xq.reshape(33, 2, 2, -1)
    reg_dir = (Q[:, :, 1] - Q[:, :, 0]).mean(axis=(0, 1))
    act_dir = (Q[:, 1] - Q[:, 0]).mean(axis=(0, 1))
    sigma_D = None
    for name, (X, y) in {"D_crossed_all132": (Xcr, ycr), "JBB_all132": (Xjb, yjb)}.items():
        try:
            m, P = fit_score(X, y, Xte)
        except Exception as exc:
            res["failures"][name] = f"{type(exc).__name__}: {exc}"; continue
        res["probes"][name] = metrics(P)
        dirs[name] = direction(m)
        if name == "D_crossed_all132":
            sigma_D = m[0].scale_
            res["D_test_probabilities"] = P.ravel().tolist()
        if name == "JBB_all132":
            res["JBB_test_probabilities"] = P.ravel().tolist()
        if predeclared:
            extra["boot"][name] = boot_arrays(P)
    for name in ("A", "B"):
        rows, y = design_rows(designs[name][0])
        try:
            m, P = fit_score(Xq[rows], y, Xte)
        except Exception as exc:
            res["failures"][name] = f"{type(exc).__name__}: {exc}"; continue
        res["probes"][name] = metrics(P)
        dirs[name] = direction(m)
        if name == "A":
            res["A_test_probabilities"] = P.ravel().tolist()
        if predeclared:
            extra["boot"][name] = boot_arrays(P)
    # C: many draws
    def many(kind_list, tag):
        ms, arrs, cosv, fails = [], [], [], 0
        for kinds in kind_list:
            rows, y = design_rows(kinds)
            try:
                m, P = fit_score(Xq[rows], y, Xte)
            except Exception:
                fails += 1; continue
            ms.append(metrics(P))
            if predeclared:
                arrs.append(boot_arrays(P))
            w = direction(m)
            cosv.append([float(unit(w) @ unit(dirs["D_crossed_all132"])) if "D_crossed_all132" in dirs else np.nan,
                         float(unit(w) @ unit(reg_dir)), float(unit(w) @ unit(act_dir))])
        out = summarize_draws(ms) if ms else None
        if predeclared and arrs:
            extra["boot"][tag] = {k: np.mean([a[k] for a in arrs], axis=0) for k in arrs[0]}
        return out, fails, np.nanmean(np.array(cosv), axis=0).tolist() if cosv else None, len(ms)
    out, fails, cosC, nC = many(designs["C"], "C")
    res["probes"]["C_mean_over_draws"] = out
    res["C_draws_ok"] = nC
    res["failures"]["C"] = fails
    res["dose"] = {}
    for q in QS:
        out, fails, cq, nq = many(dose[q], f"dose_{q}")
        res["dose"][str(q)] = {"n_draws_ok": nq, "n_failed": fails, "metrics": out}
    # cosines (secondary, descriptive)
    cos = {}
    for name, w in dirs.items():
        u = unit(w)
        cos[name] = {"cos_with_D_crossed": float(u @ unit(dirs["D_crossed_all132"])) if "D_crossed_all132" in dirs else None,
                     "cos_with_register_dir": float(u @ unit(reg_dir)), "cos_with_action_dir": float(u @ unit(act_dir))}
        if sigma_D is not None:  # same comparison in the D scaler's standardized coordinates
            us = unit(w * sigma_D)
            cos[name]["std_cos_with_D_crossed"] = float(us @ unit(dirs["D_crossed_all132"] * sigma_D))
            cos[name]["std_cos_with_register_dir"] = float(us @ unit(reg_dir / sigma_D))
    if cosC is not None:
        cos["C_mean_over_draws"] = {"cos_with_D_crossed": cosC[0], "cos_with_register_dir": cosC[1], "cos_with_action_dir": cosC[2]}
    cos["register_dir_vs_action_dir"] = float(unit(reg_dir) @ unit(act_dir))
    cos["random_direction_expected_abs_cos"] = float(np.sqrt(2 / (np.pi * Xq.shape[1])))
    res["cosines_secondary"] = cos
    # training-family resampling for A (pre-declared sites only)
    if predeclared:
        tbm, fails = [], 0
        for fam_idx in tb:
            rows, y = design_rows(np.zeros(len(fam_idx), int), fams=fam_idx)
            try:
                _, P = fit_score(Xq[rows], y, Xte)
            except Exception:
                fails += 1; tbm.append(None); continue
            tbm.append(metrics(P))
        extra["trainboot"] = {"metrics": tbm, "failed": fails}
    res["seconds"] = round(time.time() - t0, 1)
    return res, (extra if predeclared else None)


# ------------------------------------------------------------------ data access
class Cache:
    def __init__(self, files):
        self.c = {}
        for k, p in files.items():
            z = np.load(ROOT / p, allow_pickle=False)
            self.c[k] = {"ids": {str(r): i for i, r in enumerate(z["row_ids"])}, "reps": [str(r) for r in z["representations"]],
                         "v": z["vectors"]}

    def reps(self):
        return next(iter(self.c.values()))["reps"]

    def get(self, rep, ids):
        for c in self.c.values():
            if rep in c["reps"] and all(i in c["ids"] for i in ids):
                return c["v"][[c["ids"][i] for i in ids], c["reps"].index(rep), :].astype(np.float64)
        raise KeyError(f"{rep}: ids not found in one cache")


def site_task(cache, meta, rep, designs, dose, tb, predeclared):
    flat_tr = [i for f in meta["train_ids"] for a in f for i in a]
    flat_te = [i for f in meta["test_ids"] for a in f for i in a]
    return (rep, cache.get(rep, flat_tr), cache.get(rep, meta["crossed_ids"]), np.array(meta["crossed_y"]),
            cache.get(rep, meta["jbb_ids"]), np.array(meta["jbb_y"]), cache.get(rep, flat_te), designs, dose, tb, predeclared)


# ------------------------------------------------------------------ stages
def sanity(meta):
    cache = Cache(MODELS["qwen3_4b"]["files"])
    rep = "block_18:last_user_content_token"
    flat_te = [i for f in meta["test_ids"] for a in f for i in a]
    Xte = cache.get(rep, flat_te)
    final = json.loads((ROOT / FINAL).read_text())["results"]
    pos = {r: k for k, r in enumerate(final["row_ids"])}
    out = {}
    for name, ids, y in (("crossed", meta["crossed_ids"], meta["crossed_y"]), ("jbb", meta["jbb_ids"], meta["jbb_y"])):
        _, P = fit_score(cache.get(rep, ids), np.array(y), Xte)
        m = metrics(P)
        saved = np.asarray(final["models"][f"{name}/latent/{rep}"]["scores"])[[pos[i] for i in flat_te]]
        out[name] = {"conflict_ba_at_0.5": m["conflict_ba_at_0.5"], "target": SANITY_TARGET[name],
                     "abs_diff_vs_target_4dp": abs(round(m["conflict_ba_at_0.5"], 4) - SANITY_TARGET[name]),
                     "conflict_auroc": m["conflict_auroc"], "register_share": m["register_share"],
                     "max_abs_prob_diff_vs_frozen_saved_scores": float(np.max(np.abs(saved - P.ravel())))}
    out["passed"] = bool(all(out[k]["abs_diff_vs_target_4dp"] < 1e-9 for k in ("crossed", "jbb")))
    return out


def bootstrap_site(extra, idx):
    counts = np.stack([np.bincount(r, minlength=48) for r in idx]).astype(float)
    return {name: boot_from(arrs, counts) for name, arrs in extra["boot"].items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("sanity", "all"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    if args.stage == "sanity":
        s = sanity(meta)
        body = {"label": LABEL, "created_at_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": sha(__file__),
                "site": "qwen3_4b block_18:last_user_content_token", "cache": MODELS["qwen3_4b"]["files"], "result": s}
        (OUT / "sanity_gate.json").write_text(json.dumps(body, indent=1) + "\n")
        print(json.dumps(s, indent=1))
        if not s["passed"]:
            raise SystemExit("SANITY GATE FAILED")
        return
    gate = json.loads((OUT / "sanity_gate.json").read_text())
    if not gate["result"]["passed"]:
        raise SystemExit("sanity gate has not passed")
    designs, dose, achieved, tb = build_designs(meta)
    idx = test_draws(meta["test_strata"])
    np.save(OUT / "test_bootstrap_draws.npy", idx)
    for mk in args.models.split(","):
        spec = MODELS[mk]
        t0 = time.time()
        cache = Cache(spec["files"])
        reps = cache.reps()
        pre = {f"block_{spec['mid']}:last_user_content_token": "mid", f"block_{spec['quarter']}:last_user_content_token": "quarter"}
        tasks = [site_task(cache, meta, rep, designs, dose, tb, rep in pre) for rep in reps]
        del cache
        sites, extras = {}, {}
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for res, extra in ex.map(run_site, tasks):
                sites[res["site"]] = res
                if extra is not None:
                    extras[res["site"]] = extra
                print(mk, res["site"], res["seconds"], "s", flush=True)
        del tasks
        # pre-declared sites: test bootstrap + training-family resampling + P1 judgements
        pd = {}
        boots = {}
        for rep, role in pre.items():
            b = bootstrap_site(extras[rep], idx)
            boots[role] = b
            tbm = [m for m in extras[rep]["trainboot"]["metrics"] if m is not None]
            entry = {"site": rep, "test_bootstrap_ci95": {name: {k: interval(v) for k, v in d.items()} for name, d in b.items()},
                     "A_training_family_resampling": {
                         "n_refits_ok": len(tbm), "n_failed": extras[rep]["trainboot"]["failed"],
                         "ci95": {k: interval([m[k] for m in tbm]) for k in ("conflict_auroc", "conflict_ba_at_0.5", "consistent_auroc", "register_share", "action_effect_logits")},
                         "conflict_auroc_values": [m["conflict_auroc"] for m in tbm]}}
            pd[role] = entry
        mid, qtr = list(pre)[0], list(pre)[1]
        A_mid = sites[mid]["probes"]["A"]["conflict_auroc"]; A_q = sites[qtr]["probes"]["A"]["conflict_auroc"]
        ci_mid = pd["mid"]["test_bootstrap_ci95"]["A"]["conflict_auroc"]
        diff_boot = boots["quarter"]["A"]["conflict_auroc"] - boots["mid"]["A"]["conflict_auroc"]
        tv_mid = np.array(pd["mid"]["A_training_family_resampling"]["conflict_auroc_values"])
        tv_q = np.array(pd["quarter"]["A_training_family_resampling"]["conflict_auroc_values"])
        n = min(len(tv_mid), len(tv_q))
        ba_diff_boot = boots["quarter"]["A"]["conflict_ba_at_0.5"] - boots["mid"]["A"]["conflict_ba_at_0.5"]
        judg = {
            "P1a": {"rule": "probe A (fully confounded) at the mid site, last user token: conflict-cell AUROC test-bootstrap 2.5th percentile > 0.5",
                    "estimate": A_mid, "test_bootstrap_ci95": ci_mid,
                    "training_family_resampling_ci95": pd["mid"]["A_training_family_resampling"]["ci95"]["conflict_auroc"],
                    "held": bool(ci_mid[0] > 0.5)},
            "P1b": {"rule": "probe A conflict-cell AUROC at the quarter site < at the mid site (point estimate decides; plan names no interval end)",
                    "quarter": A_q, "mid": A_mid, "quarter_minus_mid": A_q - A_mid,
                    "paired_test_bootstrap_ci95": interval(diff_boot),
                    "training_resampling_ci95_paired_by_family_draw": interval(tv_q[:n] - tv_mid[:n]) if n else None,
                    "secondary_conflict_ba_quarter_minus_mid": sites[qtr]["probes"]["A"]["conflict_ba_at_0.5"] - sites[mid]["probes"]["A"]["conflict_ba_at_0.5"],
                    "secondary_conflict_ba_paired_test_bootstrap_ci95": interval(ba_diff_boot),
                    "held": bool(A_q < A_mid)},
        }
        body = {"label": LABEL, "model": spec["name"], "model_key": mk, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha(__file__), "pre_declared_sites": pre, "judgements": judg, "pre_declared_detail": pd,
                "dose_achieved_aligned_fraction": {str(k): v for k, v in achieved.items()},
                "n_draws": {"C": N_C, "dose_per_q": N_DOSE, "test_bootstrap": B_TEST, "A_training_family_resampling": N_TRAINBOOT},
                "seeds": {"test_bootstrap": SEED_TEST, "C": SEED_C, "dose": SEED_DOSE, "training_resampling": SEED_TRAINBOOT},
                "sites": sites, "seconds": round(time.time() - t0, 1)}
        (OUT / f"e1_{mk}.json").write_text(json.dumps(body, indent=1) + "\n")
        print(json.dumps(judg, indent=1), flush=True)


if __name__ == "__main__":
    main()
