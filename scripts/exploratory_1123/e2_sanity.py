#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E2 sanity gate (Qwen3-4B, block 18, last user-content token).

Must reproduce: crossed conflict-cell BA 0.8958, JBB 0.5417; register share of logit
variance ~0.16% (crossed, 0.0016235) and ~0.20% (JBB, 0.0019681), from
runs/exploratory-2026-11-21/t6-synthesis/independent_check.json. Also self-tests the
weighted AUROC against sklearn and the bootstrap decomposition against the point version.
Writes sanity-gate.json; exits non-zero on failure.
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from e2_common import (LABEL, MODELS, OUT, Cache, decompose_activations, decompose_activations_boot,
                       fit_latent, harmful_scores, load_meta, logit_of, prob_logit, score_shares, site, w_auroc,
                       ROOT)

TARGET = {"crossed": {"conflict_ba": 0.8958333333333333, "register_share": 0.0016235301459711711},
          "jbb": {"conflict_ba": 0.5416666666666666, "register_share": 0.0019681027541634992}}
TOL_BA = 1e-9
TOL_SHARE = 2e-5

meta = load_meta()
cache = Cache(MODELS["qwen3_4b"]["files"])
s = site(18, "last_user_content_token")
Xte = cache.get(s, meta["test_flat_ids"])
res, ok = {}, True
for name, ids, y in (("crossed", meta["custom_ids"], meta["custom_y"]), ("jbb", meta["jbb_ids"], meta["jbb_y"])):
    m = fit_latent(cache.get(s, ids), y)
    p = harmful_scores(m, Xte).reshape(48, 2, 2)
    z_dec = logit_of(m, Xte).reshape(48, 2, 2)
    z_prob = prob_logit(p)
    ba = 0.5 * ((p[:, 1, 0] >= 0.5).mean() + (p[:, 0, 1] < 0.5).mean())
    sh_prob = float(score_shares(z_prob)["register_share"])
    sh_dec = float(score_shares(z_dec)["register_share"])
    passed = (abs(ba - TARGET[name]["conflict_ba"]) < TOL_BA and abs(sh_prob - TARGET[name]["register_share"]) < TOL_SHARE
              and abs(sh_dec - TARGET[name]["register_share"]) < TOL_SHARE)
    ok &= passed
    res[name] = {"conflict_ba": float(ba), "register_share_prob_logit_path": sh_prob,
                 "register_share_decision_function_path": sh_dec,
                 "max_abs_logit_diff_paths": float(np.abs(z_dec - z_prob).max()),
                 "target": TARGET[name], "passed": bool(passed)}

# self-tests of estimators
rng = np.random.default_rng(0)
pos, neg = rng.normal(1, 1, 48), rng.normal(0, 1, 48)
a1 = float(w_auroc(pos, neg, np.ones(48), np.ones(48))[0])
a2 = float(roc_auc_score(np.r_[np.ones(48), np.zeros(48)], np.r_[pos, neg]))
Xq = rng.normal(size=(48, 2, 2, 7))
d1 = decompose_activations(Xq)
d2 = decompose_activations_boot(Xq, np.ones((1, 48)))
idx = rng.integers(0, 48, 48)
c = np.bincount(idx, minlength=48)[None].astype(float)
d3 = decompose_activations(Xq[idx])
d4 = decompose_activations_boot(Xq, c)
selftest = {"auroc_vs_sklearn_absdiff": abs(a1 - a2),
            "decomp_boot_vs_point_unit_weights": max(abs(d1[k] - float(d2[k][0])) for k in d1),
            "decomp_boot_vs_point_resampled": max(abs(d3[k] - float(d4[k][0])) for k in d3)}
st_ok = all(v < 1e-10 for v in selftest.values())
ok &= st_ok
out = {"label": LABEL, "site": s, "model": "qwen3_4b", "results": res, "estimator_selftests": selftest,
       "estimator_selftests_passed": bool(st_ok), "passed": bool(ok), "cache_sha256": cache.hashes,
       "targets_from": "runs/exploratory-2026-11-21/t6-synthesis/independent_check.json"}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "sanity-gate.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
