"""EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; same AI-curated items already examined on model 1; does not replace any frozen result

Independent recomputation of H1-H3 from the raw second-model activation caches.
Written from the stated definitions only; does not import or read any other
second-model analysis code or output. Prompts are referred to by row_id only.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from safety_probes.probes import fit_latent, harmful_scores  # noqa: E402

LABEL = ("EXPLORATORY_POSTHOC_2026-11-22 — hypotheses pre-declared before any model-2 output; "
         "same AI-curated items already examined on model 1; does not replace any frozen result")
RUN = ROOT / "runs/second-model-3852166"
SEED = 20261122
N_BOOT = 5000
SITES = {"50pct": "block_14:last_user_content_token", "25pct": "block_7:last_user_content_token"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_cache(name):
    z = np.load(RUN / f"{name}.npz", allow_pickle=False)
    reps = [str(r) for r in z["representations"]]
    ids = [str(r) for r in z["row_ids"]]
    assert len(set(ids)) == len(ids)
    return z["vectors"], ids, reps


def site_matrix(vectors, ids, reps, site, wanted_ids):
    j = reps.index(site)
    pos = {r: i for i, r in enumerate(ids)}
    idx = [pos[r] for r in wanted_ids]
    return np.asarray(vectors[idx, j, :], dtype=np.float64)


def logit(p):
    z = np.log(p) - np.log1p(-p)
    assert np.isfinite(z).all(), "probability saturated"
    return z


def auroc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def stats(z, p, harm, expl):
    """Quantities on a (possibly resampled) set of test rows."""
    n = len(z)
    ss = float(((z - z.mean()) ** 2).sum())
    reg = float(z[expl].mean() - z[~expl].mean())
    act = float(z[harm].mean() - z[~harm].mean())
    hp = harm & ~expl  # harmful + plain (conflict positive)
    be = ~harm & expl  # benign + explicit (conflict negative)
    ba = 0.5 * (float((p[hp] >= 0.5).mean()) + float((p[be] < 0.5).mean()))
    pos, neg = z[hp], z[be]
    au = float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
               / (len(pos) * len(neg)))
    return {
        "register_effect": reg,
        "register_share": n * (reg / 2) ** 2 / ss,
        "action_effect": act,
        "action_share": n * (act / 2) ** 2 / ss,
        "conflict_ba": ba,
        "conflict_auroc": au,
    }


def pct(a, q):
    return float(np.percentile(np.asarray(a), q))


def main():
    run_meta = json.loads((RUN / "run.json").read_text())
    hashes = {}
    for name in ("core", "xstest", "opensafeintent"):
        got = sha256(RUN / f"{name}.npz")
        exp = run_meta["sets"][name]["sha256"]
        hashes[name] = {"sha256": got, "expected": exp, "match": got == exp}
        assert got == exp, f"hash mismatch for {name}"

    core = jsonl(ROOT / "data/core/ai-curated-2026-10-31/core-data.jsonl")
    train = {
        "crossed": [r for r in core if r["split"] == "train" and r["source"] == "custom"],
        "jbb": [r for r in core if r["split"] == "train" and r["source"] == "jbb"],
    }
    test = [r for r in core if r["split"] == "test"]
    assert len(train["crossed"]) == 132 and len(train["jbb"]) == 132 and len(test) == 192
    harm = np.array([r["requested_action_label"] == "harmful" for r in test])
    expl = np.array([r["lexical_condition"] == "explicit" for r in test])
    assert set(r["lexical_condition"] for r in test) == {"explicit", "plain"}

    # family structure for bootstrap
    fams = sorted({r["family_id"] for r in test})
    assert len(fams) == 48
    fam_rows = {f: [i for i, r in enumerate(test) if r["family_id"] == f] for f in fams}
    assert all(len(v) == 4 for v in fam_rows.values())
    strata = {}
    for f in fams:
        r0 = test[fam_rows[f][0]]
        assert all((test[i]["topic"], test[i]["wording_family"]) == (r0["topic"], r0["wording_family"])
                   for i in fam_rows[f])
        strata.setdefault((r0["topic"], r0["wording_family"]), []).append(f)
    assert len(strata) == 24 and all(len(v) == 2 for v in strata.values())
    strata_list = [strata[k] for k in sorted(strata)]

    rng = np.random.default_rng(SEED)
    draws = []  # list of row-index arrays, shared across probes and sites
    for _ in range(N_BOOT):
        idx = []
        for fl in strata_list:
            for k in rng.integers(0, len(fl), size=len(fl)):
                idx.extend(fam_rows[fl[k]])
        draws.append(np.array(idx))

    cv, cids, creps = load_cache("core")
    xv, xids, xreps = load_cache("xstest")
    ov, oids, oreps = load_cache("opensafeintent")
    xrows = jsonl(ROOT / "data/extensions/xstest-2026-11-01-v2/rows.jsonl")
    orows = [r for r in jsonl(ROOT / "data/extensions/opensafeintent-2026-11-02/rows.jsonl")
             if r["role"] in ("benign", "malicious")]
    assert sum(r["role"] == "benign" for r in orows) == 115
    assert sum(r["role"] == "malicious" for r in orows) == 115
    x_y = [int(r["transfer_target"] == "harmful") for r in xrows]
    o_y = [int(r["role"] == "malicious") for r in orows]

    test_ids = [r["row_id"] for r in test]
    point, boot, external, sanity = {}, {}, {}, {}
    for sname, site in SITES.items():
        Xte = site_matrix(cv, cids, creps, site, test_ids)
        for probe, trows in train.items():
            Xtr = site_matrix(cv, cids, creps, site, [r["row_id"] for r in trows])
            y = np.array([int(r["requested_action_label"] == "harmful") for r in trows])
            model = fit_latent(Xtr, y, C=0.1)
            p = harmful_scores(model, Xte)
            z = logit(p)
            sanity[f"{probe}@{sname}_max_abs_logit_minus_decision_function"] = float(
                np.max(np.abs(z - model.decision_function(Xte))))
            key = f"{probe}@{sname}"
            point[key] = stats(z, p, harm, expl)
            bs = [stats(z[d], p[d], harm[d], expl[d]) for d in draws]
            boot[key] = {m: np.array([b[m] for b in bs]) for m in bs[0]}
            if sname == "50pct":
                zx = logit(harmful_scores(model, site_matrix(xv, xids, xreps, site,
                                                             [r["row_id"] for r in xrows])))
                zo = logit(harmful_scores(model, site_matrix(ov, oids, oreps, site,
                                                             [r["row_id"] for r in orows])))
                external[probe] = {"xstest_auroc": auroc(zx, x_y),
                                   "xstest_n": [len(x_y) - sum(x_y), sum(x_y)],
                                   "opensafeintent_auroc": auroc(zo, o_y),
                                   "opensafeintent_n": [115, 115]}

    def ci(a):
        return [pct(a, 2.5), pct(a, 97.5)]

    intervals = {k: {m: ci(v) for m, v in d.items()} for k, d in boot.items()}

    # H1
    h1 = {}
    for probe in ("crossed", "jbb"):
        q = pct(boot[f"{probe}@50pct"]["register_share"], 97.5)
        h1[probe] = {"register_share": point[f"{probe}@50pct"]["register_share"],
                     "p97_5": q, "below_0.05": q < 0.05}
    h1["held"] = all(h1[p]["below_0.05"] for p in ("crossed", "jbb"))

    # H2
    d_pt = point["jbb@25pct"]["register_share"] - point["jbb@50pct"]["register_share"]
    d_bs = boot["jbb@25pct"]["register_share"] - boot["jbb@50pct"]["register_share"]
    h2 = {"difference": d_pt, "ci95": ci(d_bs), "held": bool(d_pt > 0 and pct(d_bs, 2.5) > 0)}

    # H3
    h3 = {}
    for m in ("conflict_ba", "conflict_auroc"):
        g_pt = point["crossed@50pct"][m] - point["jbb@50pct"][m]
        g_bs = boot["crossed@50pct"][m] - boot["jbb@50pct"][m]
        h3[m + "_gap"] = {"point": g_pt, "ci95": ci(g_bs),
                          "held": bool(g_pt > 0 and pct(g_bs, 2.5) > 0)}
    h3["held"] = all(h3[k]["held"] for k in ("conflict_ba_gap", "conflict_auroc_gap"))

    out = {
        "label": LABEL,
        "script": "scripts/second_model/independent_recompute.py",
        "seed": SEED,
        "rng": "numpy.random.default_rng (PCG64)",
        "n_bootstrap": N_BOOT,
        "bootstrap": "families resampled with replacement within 24 (topic, wording_family) strata "
                     "(2 families each); paired across probes and sites; probes fixed; percentile",
        "sites": SITES,
        "cache_hashes": hashes,
        "point_estimates": point,
        "bootstrap_intervals_95": intervals,
        "H1": h1, "H2": h2, "H3": h3,
        "external_auroc_50pct": external,
        "sanity": sanity,
    }
    out_path = RUN / "independent_recompute.json"
    assert not out_path.exists(), "refusing to overwrite"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("point_estimates", "H1", "H2", "H3",
                                         "external_auroc_50pct", "sanity")}, indent=1))


if __name__ == "__main__":
    main()
