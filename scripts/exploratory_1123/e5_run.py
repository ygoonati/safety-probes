#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-24 — track E5: is the real JBB training set confounded on the wording axis?

Usage: e5_run.py <model_key>   (qwen3_4b | qwen25_7b | llama31_8b)

At every block and both positions: refit the E2 register probe (frozen recipe, 132 custom training
rows, explicit = 1; checked against the E2 saved test AUROC), score the 132 JBB training rows
(66 families x harmful/benign) and report:
  * paired mean register-logit difference, harmful minus benign, over the 66 JBB families, with a
    5,000-draw family bootstrap (seed 20261123, unstratified as the plan states; a within-category
    stratified version is reported as a sensitivity);
  * AUROC of the register logit for JBB harmful vs benign (all 132 rows, family bootstrap);
  * the authored explicit-minus-plain gap in register logit on the 192 test rows (E2 test-family
    draws) and the JBB difference as a fraction of it (draw b of each set paired by index);
  * phi between the JBB label and the register probe's p >= 0.5 decision (explicit called).
At the mid and quarter sites: cosine of the JBB harm probe's raw-space direction with the E1
register direction (family-paired mean of explicit minus plain over the 33 custom training
quartets, raw activations), computed exactly as in scripts/exploratory_1123/e1_shortcut.py, plus
the crossed probe D for reference.
"""
import json
import sys
import time

import numpy as np

from e2_common import (B, MODELS, OUT as E2OUT, POSITIONS, POS_SHORT, ROOT, SEED, Cache, counts_of, draws,
                       fit_latent, harmful_scores, interval, jsonl, load_meta, logit_of, site, w_auroc, CORE)

LABEL = ("EXPLORATORY_POSTHOC_2026-11-24 — track E5 JBB wording confound; post hoc, CPU only, cached activations; "
         "register probe is a new exploratory fit with the frozen recipe (StandardScaler + L2 logistic regression, "
         "C=0.1), out of domain on JBB rows; labels and register contrast AI-curated with a six-case student spot "
         "check; no multiplicity control")
OUT = ROOT / "runs/exploratory-2026-11-23/e5-jbb-confound"
OUT.mkdir(parents=True, exist_ok=True)
key = sys.argv[1]
cfg = MODELS[key]
if not json.loads((E2OUT / "sanity-gate.json").read_text())["passed"]:
    sys.exit("E2 sanity gate not passed")
e2 = {(s["block"], s["position"]): s for s in json.loads((E2OUT / f"results_{key}.json").read_text())["sites"]}

meta = load_meta()
rows = jsonl(ROOT / CORE)
jbb = [r for r in rows if r["split"] == "train" and r["source"] == "jbb"]
fam = {}
for r in jbb:
    fam.setdefault(r["family_id"], {})[r["requested_action_label"]] = r
jfams = sorted(fam)
if len(jbb) != 132 or len(jfams) != 66 or any(set(v) != {"harmful", "benign"} for v in fam.values()):
    raise ValueError("JBB pairing differs")
if any(v["harmful"]["source_category"] != v["benign"]["source_category"] for v in fam.values()):
    raise ValueError("JBB pair spans categories")
jh = [fam[f]["harmful"]["row_id"] for f in jfams]
jb = [fam[f]["benign"]["row_id"] for f in jfams]
jcat = [fam[f]["harmful"]["source_category"] for f in jfams]

# bootstrap draws: JBB families (unstratified, and within category), test families (E2 draws)
rng = np.random.default_rng(SEED)
jidx = rng.integers(0, 66, size=(B, 66))
JC = counts_of(jidx, 66)
jidx_s = draws(jcat, seed=SEED)
JCs = counts_of(jidx_s, 66)
TC = counts_of(draws(meta["strata"]), 48)
TC2 = np.repeat(TC, 2, axis=1)
ONE66 = np.ones((1, 66))

cache = Cache(cfg["files"])
y, reg = meta["custom_y"], meta["custom_reg"]
# training quartet layout [33, action, register] for the E1 register direction
tr_rows = {r["row_id"]: r for r in rows if r["split"] == "train" and r["source"] == "custom"}
tq = {}
for rid in meta["custom_ids"]:
    r = tr_rows[rid]
    tq.setdefault(r["family_id"], {})[(int(r["requested_action_label"] == "harmful"), int(r["lexical_condition"] == "explicit"))] = rid
tq_ids = [tq[f][(a, g)] for f in sorted(tq) for a in (0, 1) for g in (0, 1)]


def phi(lab, dec, w=None):
    """phi (Matthews) between binary label and decision, with family weights w [B, 66] applied to both rows of a family."""
    lab, dec = np.asarray(lab, float), np.asarray(dec, float)
    if w is None:
        w = np.ones((1, len(lab)))
    n = w.sum(1)
    mx, my = (w @ lab) / n, (w @ dec) / n
    cov = (w @ (lab * dec)) / n - mx * my
    den = np.sqrt(mx * (1 - mx) * my * (1 - my))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, cov / den, np.nan)


def safe_interval(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    return {"ci95": (interval(x[ok]) if ok.sum() >= 100 else None), "finite_draws": int(ok.sum())}


def unit(v):
    return v / np.linalg.norm(v)


results = []
t0 = time.time()
for block in range(1, cfg["blocks"] + 1):
    for position in POSITIONS:
        s = site(block, position)
        special = {cfg["mid"]: "mid", cfg["quarter"]: "quarter"}.get(block)
        Xc = cache.get(s, meta["custom_ids"])
        mR = fit_latent(Xc, reg)
        zt = logit_of(mR, cache.get(s, meta["test_flat_ids"])).reshape(48, 2, 2)
        auc_test = float(w_auroc(zt[:, :, 1].ravel(), zt[:, :, 0].ravel(), np.ones((1, 96)), np.ones((1, 96)))[0])
        e2_auc = e2[(block, POS_SHORT[position])]["register_decodability"]["auroc_all"]["point"]
        if abs(auc_test - e2_auc) > 1e-12:
            raise ValueError(f"register probe does not reproduce E2 at {s}: {auc_test} vs {e2_auc}")
        zh = logit_of(mR, cache.get(s, jh))
        zb = logit_of(mR, cache.get(s, jb))
        d = zh - zb
        diff_pt, diff_bt = float(d.mean()), (JC @ d) / 66
        diff_bt_s = (JCs @ d) / 66
        auc_pt = float(w_auroc(zh, zb, ONE66, ONE66)[0])
        auc_bt = w_auroc(zh, zb, JC, JC)
        gap_f = (zt[:, :, 1] - zt[:, :, 0]).mean(axis=1)          # per test family
        gap_pt, gap_bt = float(gap_f.mean()), (TC @ gap_f) / 48
        lab = np.r_[np.ones(66), np.zeros(66)]
        dec = np.r_[zh >= 0, zb >= 0].astype(float)
        W = np.c_[JC, JC]
        rec = {"model": key, "block": block, "position": POS_SHORT[position], "site": s, "special": special,
               "register_probe_test_auroc_reproduces_E2": auc_test,
               "jbb_paired_diff_harmful_minus_benign": {"point": diff_pt, "ci95": interval(diff_bt),
                                                         "ci95_category_stratified": interval(diff_bt_s),
                                                         "families_harmful_higher": int((d > 0).sum()), "n_families": 66},
               "jbb_register_auroc_harmful_vs_benign": {"point": auc_pt, "ci95": interval(auc_bt)},
               "authored_test_gap_explicit_minus_plain": {"point": gap_pt, "ci95": interval(gap_bt)},
               "jbb_diff_as_fraction_of_authored_gap": {"point": diff_pt / gap_pt, "ci95": interval(diff_bt / gap_bt)},
               "phi_jbb_label_vs_register_decision": {"point": (None if not np.isfinite(phi(lab, dec)[0]) else float(phi(lab, dec)[0])),
                                                       **safe_interval(phi(lab, dec, W)),
                                                       "note": "undefined (None) when every JBB row gets the same register decision"},
               "register_logit_means": {"jbb_harmful": float(zh.mean()), "jbb_benign": float(zb.mean()),
                                        "authored_test_explicit": float(zt[:, :, 1].mean()), "authored_test_plain": float(zt[:, :, 0].mean())},
               "jbb_called_explicit": {"harmful": int((zh >= 0).sum()), "benign": int((zb >= 0).sum()), "of": 66}}
        if special:
            Xq = cache.get(s, tq_ids).reshape(33, 2, 2, -1)
            reg_dir = (Xq[:, :, 1] - Xq[:, :, 0]).mean(axis=(0, 1))
            act_dir = (Xq[:, 1] - Xq[:, 0]).mean(axis=(0, 1))
            mJ = fit_latent(cache.get(s, meta["jbb_ids"]), meta["jbb_y"])
            mD = fit_latent(Xc, y)
            wJ = mJ[-1].coef_[0] / mJ[0].scale_
            wD = mD[-1].coef_[0] / mD[0].scale_
            rec["cosines_raw_space"] = {
                "jbb_vs_register_dir": float(unit(wJ) @ unit(reg_dir)),
                "jbb_vs_action_dir": float(unit(wJ) @ unit(act_dir)),
                "D_crossed_vs_register_dir": float(unit(wD) @ unit(reg_dir)),
                "jbb_vs_D_crossed": float(unit(wJ) @ unit(wD)),
                "register_dir_vs_action_dir": float(unit(reg_dir) @ unit(act_dir)),
                "random_expected_abs_cos": float(np.sqrt(2 / (np.pi * Xq.shape[-1])))}
            # JBB harm probe's register share on authored test (context, from E2)
            rec["jbb_probe_register_share_on_test_from_E2"] = e2[(block, POS_SHORT[position])]["jbb"]["register_share"]
        results.append(rec)
        print(f"{key} {s} diff={diff_pt:+.3f} {interval(diff_bt)} auc={auc_pt:.3f} frac={diff_pt/gap_pt:+.3f} t={time.time()-t0:.0f}s", flush=True)

out = {"label": LABEL, "model": key, "model_name": cfg["name"], "mid_block": cfg["mid"], "quarter_block": cfg["quarter"],
       "bootstrap": {"draws": B, "jbb": "66 JBB families with replacement, unstratified, numpy default_rng(20261123).integers(0, 66, (5000, 66))",
                     "jbb_sensitivity": "within source_category (10 categories), same seed, E2 draws() routine",
                     "test": "E2 draws: 48 test families within 24 topic x wording_family strata, seed 20261123",
                     "fraction": "JBB draw b divided by test draw b", "conditioning": "probes held fixed"},
       "jbb_pairing": {"families": 66, "rows": 132, "harmful": 66, "benign": 66, "pairs_within_one_category": True},
       "cache_sha256": cache.hashes, "sites": results}
(OUT / f"results_{key}.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote", OUT / f"results_{key}.json")
