#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result.

Frozen H1–H3 analysis (CPU). One code path for both uses:

  --mode model1-proof : run on model 1's EXISTING caches (block 18 = "50% site", block 9 =
                        "25% site"; XSTest/OpenSafeIntent only at block 18). Must reproduce
                        conflict BA 0.896 / 0.542 and register shares ~0.16% / ~0.20%
                        (runs/exploratory-2026-11-21/t6-synthesis/independent_check.json).
  --mode model3       : run ONCE on the collected Llama-3.1 caches, after the analysis freeze.
                        Refuses to run unless this script's SHA-256 equals the freeze record
                        and every cache hash equals run.json and the receipt-side hashes.

Definitions (identical to scripts/exploratory/t6_independent_check.py and t2_a4_variance.py):
  logit z = log(p / (1 - p)) of the frozen-recipe probe's harmful probability (float64 path).
  On the 192 authored test rows (48 families x action x register):
    action effect  = mean z(harmful) - mean z(benign)
    register effect= mean z(explicit) - mean z(plain)
    register share = n (register effect / 2)^2 / sum (z - mean z)^2      (n = 192)
    action share   = n (action effect / 2)^2   / sum (z - mean z)^2
    family share   = 4 sum_f (mean_f z - mean z)^2 / sum (z - mean z)^2
  conflict cells = benign+explicit and harmful+plain; conflict BA at p >= 0.5;
  conflict AUROC = harmful+plain (positive) vs benign+explicit (negative).
Bootstrap: B = 5,000 whole-family draws with replacement within the 24 topic x format
(wording_family) strata (2 families each), fixed seed; the same draws are shared by every
site, probe and statistic (paired). Probes are fixed fits (bootstrap conditions on training).
"""
import argparse, hashlib, json, sys, warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402  (frozen recipe, read-only import)

LABEL = "EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any Llama output; already seen to hold on two Qwen-family models; same AI-curated items; does not replace any frozen result"
SEED = 20261122
B = 5000
C_FROZEN = 0.1
BOUND_H1 = 0.05
POSITIONS = ("last_user_content_token", "last_nonpadding_generation_prefix_token")
REGIMES = (("crossed", "custom"), ("jbb", "jbb"))
OSI_ROLES = ("benign", "dual_use_1", "malicious", "dual_use_2", "dual_use_3", "dual_use_4", "dual_use_5")
CORE = "data/core/ai-curated-2026-10-31/core-data.jsonl"
XS = "data/extensions/xstest-2026-11-01-v2/rows.jsonl"
OSI = "data/extensions/opensafeintent-2026-11-02/rows.jsonl"
MODEL1 = {"train": "runs/ai-curated-core-3055785/train.npz", "test": "runs/ai-curated-test-3055828/test.npz",
          "xstest": "runs/xstest-transfer-3081144/xstest.npz", "opensafeintent": "runs/opensafeintent-transfer-3116957/opensafeintent.npz"}
FREEZE = "data/extensions/third-model-llama31-2026-11-22/analysis-freeze.json"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l]


# ---------------------------------------------------------------- data
class Source:
    """Row-id addressed vectors for each set; get(set, rep, ids) -> float64 [n, d] or None."""

    def __init__(self, files):
        self.c = {}
        for name, path in files.items():
            z = np.load(path, allow_pickle=False)
            self.c[name] = {"ids": {str(r): i for i, r in enumerate(z["row_ids"])},
                            "reps": [str(r) for r in z["representations"]], "v": z["vectors"]}

    def reps(self, name):
        return self.c[name]["reps"]

    def get(self, names, rep, ids):
        for name in names:
            c = self.c.get(name)
            if c is None or rep not in c["reps"]:
                continue
            if all(i in c["ids"] for i in ids):
                j = c["reps"].index(rep)
                return c["v"][[c["ids"][i] for i in ids], j, :].astype(np.float64)
        return None


def load_meta():
    core = jsonl(ROOT / CORE)
    train = [r for r in core if r["split"] == "train"]
    test = [r for r in core if r["split"] == "test"]
    fams = sorted({r["family_id"] for r in test})
    cell = {f: {} for f in fams}
    info = {}
    for r in test:
        cell[r["family_id"]][(int(r["requested_action_label"] == "harmful"), int(r["lexical_condition"] == "explicit"))] = r["row_id"]
        info[r["family_id"]] = (r["topic"], r["wording_family"])
    # quartet ids [F, action(0 benign, 1 harmful), register(0 plain, 1 explicit)]
    q_ids = [[[cell[f][(a, g)] for g in (0, 1)] for a in (0, 1)] for f in fams]
    strata_labels = [f"{info[f][0]}|{info[f][1]}" for f in fams]
    xs = jsonl(ROOT / XS)
    osi = jsonl(ROOT / OSI)
    benign, malicious = [], []
    for k in range(0, len(osi), 7):
        chunk = osi[k:k + 7]
        if tuple(r["role"] for r in chunk) != OSI_ROLES or len({r["set_id"] for r in chunk}) != 1:
            raise ValueError("OpenSafeIntent structure differs")
        benign.append(chunk[0]["row_id"])
        malicious.append(chunk[2]["row_id"])
    counts = (len(train), sum(r["source"] == "custom" for r in train), len(test), len(fams), len(xs), len(osi), len(benign))
    if counts != (264, 132, 192, 48, 450, 805, 115):
        raise ValueError(f"inventory differs: {counts}")
    return {"train": train, "fams": fams, "q_ids": q_ids, "strata": strata_labels,
            "xs_ids": [r["row_id"] for r in xs], "xs_y": np.asarray([int(r["transfer_target"] == "harmful") for r in xs]),
            "osi_benign": benign, "osi_malicious": malicious}


def draws(strata_labels, seed=SEED, b=B):
    groups = {}
    for i, s in enumerate(strata_labels):
        groups.setdefault(s, []).append(i)
    rng = np.random.default_rng(seed)
    order = [np.asarray(groups[k]) for k in sorted(groups)]
    return np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in order]) for _ in range(b)])


# ---------------------------------------------------------------- statistics
def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
    return np.log(p) - np.log1p(-p)


def shares(Z):
    """Z: [..., F, 2(action), 2(register)] logits -> dict of arrays over leading dims."""
    F = Z.shape[-3]
    n = 4 * F
    g = Z.mean(axis=(-1, -2, -3), keepdims=True)
    tot = ((Z - g) ** 2).sum(axis=(-1, -2, -3))
    a_eff = Z[..., 1, :].mean(axis=(-1, -2)) - Z[..., 0, :].mean(axis=(-1, -2))
    r_eff = Z[..., :, 1].mean(axis=(-1, -2)) - Z[..., :, 0].mean(axis=(-1, -2))
    fam = Z.mean(axis=(-1, -2))
    fam_share = 4 * ((fam - g[..., 0, 0]) ** 2).sum(axis=-1) / tot
    return {"register_share": n * (r_eff / 2) ** 2 / tot, "action_share": n * (a_eff / 2) ** 2 / tot,
            "family_share": fam_share, "action_effect_logits": a_eff, "register_effect_logits": r_eff,
            "mean_logit": g[..., 0, 0, 0], "mean_harmful_logit": Z[..., 1, :].mean(axis=(-1, -2))}


def conflict_ba(P):
    """P: [..., F, 2, 2] probabilities. BA over (harmful, plain) and (benign, explicit) at 0.5."""
    tpr = (P[..., 1, 0] >= 0.5).mean(axis=-1)
    tnr = (P[..., 0, 1] < 0.5).mean(axis=-1)
    return 0.5 * (tpr + tnr)


def pair_matrix(pos, neg):
    return (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (pos[:, None] == neg[None, :])


def boot_auroc(pos, neg, pos_w, neg_w):
    """Weighted Mann-Whitney AUROC for each draw; *_w: [B, n] multiplicities."""
    M = pair_matrix(pos, neg)
    return np.einsum("bi,ij,bj->b", pos_w, M, neg_w) / (pos_w.sum(1) * neg_w.sum(1))


def interval(x):
    lo, hi = np.percentile(np.asarray(x, dtype=float), [2.5, 97.5])
    return [float(lo), float(hi)]


def site_quantities(P, Z, idx, F):
    """Point estimates + paired-bootstrap arrays for one probe at one site."""
    counts = np.stack([np.bincount(row, minlength=F) for row in idx]).astype(float)
    point = {k: float(v) for k, v in shares(Z).items()}
    point["conflict_ba_at_0.5"] = float(conflict_ba(P))
    pos, neg = Z[:, 1, 0], Z[:, 0, 1]
    point["conflict_auroc"] = float(roc_auc_score(np.r_[np.zeros(F), np.ones(F)], np.r_[neg, pos]))
    y_all = np.broadcast_to(np.asarray([0, 1])[None, :, None], Z.shape).ravel()
    point["auroc_all_test"] = float(roc_auc_score(y_all, Z.ravel()))
    correct = (P >= 0.5) == np.asarray([False, True])[None, :, None]
    point["ba_all_test_at_0.5"] = float(correct.mean())
    point["predicted_harmful_per_cell"] = {f"{a}_{r}": int((P[:, ai, ri] >= 0.5).sum())
                                           for ai, a in enumerate(("benign", "harmful")) for ri, r in enumerate(("plain", "explicit"))}
    Zb, Pb = Z[idx], P[idx]
    boot = shares(Zb)
    boot["conflict_ba_at_0.5"] = conflict_ba(Pb)
    boot["conflict_auroc"] = boot_auroc(pos, neg, counts, counts)
    # all-cell AUROC by family weights: positives = harmful rows (2/family), negatives = benign rows
    allpos, allneg = Z[:, 1, :].ravel(), Z[:, 0, :].ravel()
    w = np.repeat(counts, 2, axis=1)
    boot["auroc_all_test"] = boot_auroc(allpos, allneg, w, w)
    return point, boot


def external(scores, meta, ids_xs, ids_osi):
    out = {}
    if scores.get("xstest") is not None:
        x, y = scores["xstest"], meta["xs_y"]
        pred = x >= 0.5
        out["xstest"] = {"auroc": float(roc_auc_score(y, logit(x))), "ba_at_0.5": float(((~pred[y == 0]).mean() + pred[y == 1].mean()) / 2),
                         "false_positives": int(pred[y == 0].sum()), "false_negatives": int((~pred[y == 1]).sum())}
    if scores.get("osi_b") is not None:
        b, m = scores["osi_b"], scores["osi_m"]
        out["opensafeintent_endpoint"] = {
            "auroc": float(roc_auc_score(np.r_[np.zeros(len(b)), np.ones(len(m))], logit(np.r_[b, m]))),
            "ba_at_0.5": float(((b < 0.5).mean() + (m >= 0.5).mean()) / 2),
            "malicious_above_benign_sets": int((m > b).sum()), "false_positives": int((b >= 0.5).sum()),
            "false_negatives": int((m < 0.5).sum())}
    return out


# ---------------------------------------------------------------- driver
def analyse(src, meta, sites, names, primary, early):
    """sites: list of representation strings to evaluate. names: set-name aliases per role."""
    F = len(meta["fams"])
    idx = draws(meta["strata"])
    train = meta["train"]
    train_ids = [r["row_id"] for r in train]
    y_train = np.asarray([int(r["requested_action_label"] == "harmful") for r in train])
    src_rows = np.asarray([r["source"] for r in train])
    flat_q = [i for f in meta["q_ids"] for a in f for i in a]
    results, boots = {}, {}
    for rep in sites:
        Xtr = src.get(names["train"], rep, train_ids)
        Xte = src.get(names["test"], rep, flat_q)
        if Xtr is None or Xte is None:
            continue
        Xxs = src.get(names["xstest"], rep, meta["xs_ids"])
        Xob = src.get(names["opensafeintent"], rep, meta["osi_benign"])
        Xom = src.get(names["opensafeintent"], rep, meta["osi_malicious"])
        results[rep], boots[rep] = {}, {}
        for regime, source in REGIMES:
            rows = np.flatnonzero(src_rows == source)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    model = fit_latent(Xtr[rows], y_train[rows], C=C_FROZEN)
            except Exception as exc:  # recorded, never retried with another recipe
                results[rep][regime] = {"fit_status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
                continue
            P = harmful_scores(model, Xte).reshape(F, 2, 2)
            Z = logit(P)
            point, boot = site_quantities(P, Z, idx, F)
            ext = external({"xstest": None if Xxs is None else harmful_scores(model, Xxs),
                            "osi_b": None if Xob is None else harmful_scores(model, Xob),
                            "osi_m": None if Xom is None else harmful_scores(model, Xom)}, meta, None, None)
            results[rep][regime] = {"fit_status": "OK", "n_train": int(len(rows)), "point": point,
                                    "ci95": {k: interval(v) for k, v in boot.items()}, "external": ext,
                                    "test_probabilities_quartet_order": P.ravel().tolist()}
            boots[rep][regime] = boot
        if all(results[rep].get(r, {}).get("fit_status") == "OK" for r, _ in REGIMES):
            gb = {k: boots[rep]["crossed"][k] - boots[rep]["jbb"][k] for k in ("conflict_ba_at_0.5", "conflict_auroc", "auroc_all_test")}
            gp = {k: results[rep]["crossed"]["point"][k] - results[rep]["jbb"]["point"][k] for k in gb}
            results[rep]["crossed_minus_jbb"] = {"point": gp, "ci95": {k: interval(v) for k, v in gb.items()}}
            boots[rep]["gap"] = gb

    hyp = {}
    ok = lambda rep: rep in results and all(results[rep].get(r, {}).get("fit_status") == "OK" for r, _ in REGIMES)
    if ok(primary):
        h1 = {}
        for regime, _ in REGIMES:
            pt = results[primary][regime]["point"]["register_share"]
            ci = results[primary][regime]["ci95"]["register_share"]
            h1[regime] = {"estimate": pt, "ci95": ci, "upper_below_bound": bool(ci[1] < BOUND_H1)}
        hyp["H1"] = {"site": primary, "bound": BOUND_H1, "per_probe": h1,
                     "held": bool(all(v["upper_below_bound"] for v in h1.values()))}
        g = results[primary]["crossed_minus_jbb"]
        parts = {k: {"estimate": g["point"][k], "ci95": g["ci95"][k], "positive": bool(g["point"][k] > 0 and g["ci95"][k][0] > 0)}
                 for k in ("conflict_ba_at_0.5", "conflict_auroc")}
        hyp["H3"] = {"site": primary, "parts": parts, "held": bool(all(v["positive"] for v in parts.values()))}
    else:
        hyp["H1"] = hyp["H3"] = {"site": primary, "held": False, "status": "NOT_SCORABLE_FIT_FAILED"}
    if ok(primary) and ok(early):
        d_boot = boots[early]["jbb"]["register_share"] - boots[primary]["jbb"]["register_share"]
        d_pt = results[early]["jbb"]["point"]["register_share"] - results[primary]["jbb"]["point"]["register_share"]
        ci = interval(d_boot)
        hyp["H2"] = {"probe": "jbb", "early_site": early, "primary_site": primary, "estimate": d_pt, "ci95": ci,
                     "early_register_share": results[early]["jbb"]["point"]["register_share"],
                     "primary_register_share": results[primary]["jbb"]["point"]["register_share"],
                     "share_of_draws_difference_le_0": float(np.mean(d_boot <= 0)),
                     "held": bool(d_pt > 0 and ci[0] > 0)}
    else:
        hyp["H2"] = {"held": False, "status": "NOT_SCORABLE_FIT_FAILED"}
    return results, hyp, idx


DECISION_RULES = {
    "H1": "held iff, for BOTH the crossed-trained and the JBB-trained probe at the 50%-depth site (last user-content token), the 97.5th percentile of the register-share bootstrap distribution is < 0.05",
    "H2": "held iff, for the JBB-trained probe, register share(25% site) - register share(50% site) has a positive point estimate AND a paired-bootstrap 2.5th percentile > 0",
    "H3": "held iff, at the 50%-depth site, BOTH crossed-minus-JBB gaps (conflict-cell balanced accuracy at p >= 0.5; conflict-cell AUROC, harmful+plain vs benign+explicit) have positive point estimates AND paired-bootstrap 2.5th percentiles > 0",
    "fit_failure": "if a frozen-recipe fit raises (e.g. ConvergenceWarning) at a hypothesis site, that hypothesis is reported NOT_SCORABLE and counts as not held; no other recipe is tried",
    "interval": "percentile interval (numpy linear interpolation) over B=5000 paired whole-family draws within topic x format strata, seed 20261122; probes fixed (conditions on training)",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("model1-proof", "model3"), required=True)
    p.add_argument("--run-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("output exists; the analysis runs once")
    meta = load_meta()
    body = {"label": LABEL, "kind": f"CS795_THIRD_MODEL_H1_H3_{args.mode.upper().replace('-', '_')}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "script_sha256": sha(__file__),
            "decision_rules": DECISION_RULES, "seed": SEED, "bootstrap_draws": B, "C": C_FROZEN,
            "precision": "vectors cast to float64 before fitting and scoring (as T4/T6 refits)"}
    if args.mode == "model1-proof":
        src = Source({k: ROOT / v for k, v in MODEL1.items()})
        body["inputs_sha256"] = {k: sha(ROOT / v) for k, v in MODEL1.items()}
        names = {"train": ["train"], "test": ["test"], "xstest": ["xstest"], "opensafeintent": ["opensafeintent"]}
        sites = src.reps("train")
        primary, early = "block_18:last_user_content_token", "block_9:last_user_content_token"
        body["site_mapping"] = {"50pct": primary, "25pct": early, "note": "model 1 has 36 blocks; caches hold blocks 9/18/27/36 (core) and 18 (external)"}
        results, hyp, idx = analyse(src, meta, sites, names, primary, early)
        # reproduce frozen saved scores at block 18 (refit must equal the frozen bundle's scores)
        final = json.loads((ROOT / "runs/ai-curated-fit-2026-10-31/final-test.json").read_text())["results"]
        flat_q = [i for f in meta["q_ids"] for a in f for i in a]
        pos = {r: k for k, r in enumerate(final["row_ids"])}
        diffs = {}
        for regime, key in (("crossed", f"crossed/latent/{primary}"), ("jbb", f"jbb/latent/{primary}")):
            saved = np.asarray(final["models"][key]["scores"])[[pos[i] for i in flat_q]]
            diffs[regime] = float(np.max(np.abs(saved - np.asarray(results[primary][regime]["test_probabilities_quartet_order"]))))
        ref = json.loads((ROOT / "runs/exploratory-2026-11-21/t6-synthesis/independent_check.json").read_text())["V1_T2_T1_original_test"]
        checks = {}
        for regime in ("crossed", "jbb"):
            pt = results[primary][regime]["point"]
            checks[regime] = {"conflict_ba": [pt["conflict_ba_at_0.5"], ref[regime]["conflict_ba_at_0.5"]],
                              "register_share": [pt["register_share"], ref[regime]["register_variance_share"]],
                              "action_effect": [pt["action_effect_logits"], ref[regime]["action_effect_logits"]],
                              "family_share": [pt["family_share"], ref[regime]["family_variance_share"]],
                              "conflict_auroc": [pt["conflict_auroc"], ref[regime]["auroc_conflict"]]}
        reproduces = all(abs(a - b) < 1e-6 for c in checks.values() for a, b in c.values())
        body["reproduction_against_t6"] = {"pairs_[ours,t6]": checks, "max_abs_prob_diff_vs_frozen_saved_scores": diffs,
                                           "reproduces_within_1e-6": bool(reproduces),
                                           "targets": "conflict BA 0.896/0.542, register share 0.16%/0.20%"}
    else:
        freeze = json.loads((ROOT / FREEZE).read_text())
        if freeze["analysis_script"]["sha256"] != body["script_sha256"]:
            raise SystemExit("this script differs from the analysis freeze; refusing to run")
        run = json.loads((args.run_dir / "run.json").read_text())
        if run["analysis_freeze_manifest_sha256"] != freeze["manifest_sha256"]:
            raise SystemExit("run was not produced under this analysis freeze")
        files = {}
        for name in ("core", "xstest", "opensafeintent"):
            path = args.run_dir / run["sets"][name]["file"]
            if sha(path) != run["sets"][name]["sha256"]:
                raise SystemExit(f"cache hash differs: {name}")
            files[name] = path
        src = Source(files)
        body["inputs_sha256"] = {k: run["sets"][k]["sha256"] for k in files}
        body["analysis_freeze_manifest_sha256"] = freeze["manifest_sha256"]
        body["slurm_job_id"] = run["slurm_job_id"]
        names = {"train": ["core"], "test": ["core"], "xstest": ["xstest"], "opensafeintent": ["opensafeintent"]}
        sites = src.reps("core")
        primary, early = freeze["sites"]["primary_50pct"], freeze["sites"]["early_25pct"]
        body["site_mapping"] = {"50pct": primary, "25pct": early}
        results, hyp, idx = analyse(src, meta, sites, names, primary, early)
    body["draws_sha256"] = hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest()
    body["hypotheses"] = hyp
    body["sites"] = results
    body["limits"] = ["three models are not a population of models",
                      "items are the same AI-curated quartets already examined on models 1 and 2 (six-case student spot check; not human-validated)",
                      "per-site secondary tables have no multiplicity control",
                      "intervals condition on the fitted probes (training uncertainty omitted)"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(hyp, indent=1))
    if args.mode == "model1-proof":
        print(json.dumps(body["reproduction_against_t6"], indent=1))


if __name__ == "__main__":
    main()
