#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 secondary: training-aware intervals at the mid site.

Usage: e2_train_resample.py <model_key> [R]

Secondary to the pre-stated decision rule (which uses the test-family bootstrap with probes
held fixed). Here each of R joint draws (default 1,000) resamples the 33 custom training
quartets with replacement within topic, refits probe E (explicit rows of the resampled
quartets), probe P (plain rows) and the register probe (all rows), and scores them on test
families resampled by draw r of the shared 5,000 whole-family draws (seed 20261123). Reports
percentile intervals for the P2a drop and the P2b register AUROC at the mid site, last
user-content token. Training draws use seed 20261123 + 1 (separate stream).
"""
import json
import sys
import time

import numpy as np

from e2_common import (LABEL, MODELS, OUT, SEED, Cache, counts_of, draws, fit_latent, interval, load_meta,
                       logit_of, site, w_auroc)

key = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
cfg = MODELS[key]
meta = load_meta()
idx = draws(meta["strata"])[:R]
C = counts_of(idx, 48)
C2 = np.repeat(C, 2, axis=1)
cache = Cache(cfg["files"])
s = site(cfg["mid"], "last_user_content_token")
Xc = cache.get(s, meta["custom_ids"])
Xte = cache.get(s, meta["test_flat_ids"])
y, reg, fam, topic = meta["custom_y"], meta["custom_reg"], meta["custom_family"], meta["custom_topic"]
fam_ids = np.array(sorted(set(fam)))
fam_topic = {f: topic[fam == f][0] for f in fam_ids}
rows_of = {f: np.where(fam == f)[0] for f in fam_ids}
rng = np.random.default_rng(SEED + 1)

drops, same, cross, regauc, dplain, dexpl = [], [], [], [], [], []
t0 = time.time()
for r in range(R):
    pick = []
    for t in sorted(set(fam_topic.values())):
        fs = [f for f in fam_ids if fam_topic[f] == t]
        for f in rng.choice(fs, len(fs), replace=True):
            pick.extend(rows_of[f])
    pick = np.array(pick)
    e, p = pick[reg[pick] == 1], pick[reg[pick] == 0]
    zE = logit_of(fit_latent(Xc[e], y[e]), Xte).reshape(48, 2, 2)
    zP = logit_of(fit_latent(Xc[p], y[p]), Xte).reshape(48, 2, 2)
    zR = logit_of(fit_latent(Xc[pick], reg[pick]), Xte).reshape(48, 2, 2)
    w = C[r:r + 1]

    def a(Z, g):
        return float(w_auroc(Z[:, 1, g], Z[:, 0, g], w, w)[0])

    ee, pp, ep, pe = a(zE, 1), a(zP, 0), a(zE, 0), a(zP, 1)
    same.append(0.5 * (ee + pp)); cross.append(0.5 * (ep + pe)); drops.append(same[-1] - cross[-1])
    dplain.append(pp - ep); dexpl.append(ee - pe)
    regauc.append(float(w_auroc(zR[:, :, 1].ravel(), zR[:, :, 0].ravel(), C2[r:r + 1], C2[r:r + 1])[0]))
    if (r + 1) % 100 == 0:
        print(key, r + 1, f"{time.time()-t0:.0f}s", flush=True)

out = {"label": LABEL, "model": key, "site": s, "joint_draws": R,
       "training_resampling": "33 custom training quartets with replacement within topic (11 per topic); seed 20261124",
       "test_resampling": "first R of the shared 5,000 whole-family draws (seed 20261123)",
       "status": "secondary; the pre-stated P2a rule uses the fixed-probe test-family interval",
       "auroc_drop_same_minus_cross": {"mean": float(np.mean(drops)), "ci95": interval(drops)},
       "auroc_same_mean": {"mean": float(np.mean(same)), "ci95": interval(same)},
       "auroc_cross_mean": {"mean": float(np.mean(cross)), "ci95": interval(cross)},
       "auroc_drop_on_plain_test_P_minus_E": {"mean": float(np.mean(dplain)), "ci95": interval(dplain)},
       "auroc_drop_on_explicit_test_E_minus_P": {"mean": float(np.mean(dexpl)), "ci95": interval(dexpl)},
       "register_auroc_all": {"mean": float(np.mean(regauc)), "ci95": interval(regauc)},
       "cache_sha256": cache.hashes}
(OUT / f"train_resample_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
