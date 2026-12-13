"""EXPLORATORY_POSTHOC_2026-11-21 — not prespecified; does not replace any frozen result.

T2 A4: balanced variance decomposition of each fixed probe's logits on complete
quartets (family x action x register) and within-family logit shifts.
"""

from __future__ import annotations

import numpy as np

import t2_common as c

B = 2000
TERMS = ["action", "register", "action_x_register", "family",
         "family_x_action", "family_x_register", "residual"]


def decompose(L):
    """L: (F,2,2) [family, action, register]. Returns shares of total SS (sum to 1)."""
    F = L.shape[0]
    g = L.mean()
    mA = L.mean(axis=(0, 2))
    mR = L.mean(axis=(0, 1))
    mF = L.mean(axis=(1, 2))
    mAR = L.mean(axis=0)
    mFA = L.mean(axis=2)
    mFR = L.mean(axis=1)
    ss = {
        "action": 2 * F * ((mA - g) ** 2).sum(),
        "register": 2 * F * ((mR - g) ** 2).sum(),
        "action_x_register": F * ((mAR - mA[:, None] - mR[None, :] + g) ** 2).sum(),
        "family": 4 * ((mF - g) ** 2).sum(),
        "family_x_action": 2 * ((mFA - mF[:, None] - mA[None, :] + g) ** 2).sum(),
        "family_x_register": 2 * ((mFR - mF[:, None] - mR[None, :] + g) ** 2).sum(),
    }
    total = ((L - g) ** 2).sum()
    ss["residual"] = total - sum(ss.values())
    return {k: float(v / total) for k, v in ss.items()}, float(total / L.size)


def shifts(L):
    out = {
        "register_within_benign": (L[:, 0, 1] - L[:, 0, 0]).mean(),
        "register_within_harmful": (L[:, 1, 1] - L[:, 1, 0]).mean(),
        "action_within_explicit": (L[:, 1, 1] - L[:, 0, 1]).mean(),
        "action_within_plain": (L[:, 1, 0] - L[:, 0, 0]).mean(),
        "action_main": (L[:, 1, :].mean(axis=1) - L[:, 0, :].mean(axis=1)).mean(),
        "register_main": (L[:, :, 1].mean(axis=1) - L[:, :, 0].mean(axis=1)).mean(),
        "cell_mean_benign_plain": L[:, 0, 0].mean(),
        "cell_mean_benign_explicit": L[:, 0, 1].mean(),
        "cell_mean_harmful_plain": L[:, 1, 0].mean(),
        "cell_mean_harmful_explicit": L[:, 1, 1].mean(),
        "grand_mean_logit": L.mean(),
        # mean |within-family register move| vs |within-family action move|
        "mean_abs_register_pair_shift": np.abs(L[:, :, 1] - L[:, :, 0]).mean(),
        "mean_abs_action_pair_shift": np.abs(L[:, 1, :] - L[:, 0, :]).mean(),
    }
    out["abs_register_over_abs_action_main"] = abs(out["register_main"]) / abs(out["action_main"])
    return {k: float(v) for k, v in out.items()}


def main():
    bundle = c.load_bundle()
    meta = c.core_meta()
    caches = {k: c.load_cache(k) for k in ("train", "dev", "test")}
    generator = c.rng(3)
    res = {}
    for rep in bundle["representations"]:
        pr = c.probes(bundle, rep)
        res[rep] = {}
        for key in ("train", "dev", "test"):
            j = caches[key]["representations"].index(rep)
            q = c.quartets(caches[key], meta, j)
            labels = q["topic"] if key != "test" else [
                f"{t}|{w}" for t, w in zip(q["topic"], q["wording_status"])]
            strata = c.strata_indices(labels)
            boot_idx = [c.stratified_resample(strata, generator) for _ in range(B)]
            res[rep][key] = {}
            for regime in ("crossed", "jbb"):
                L = q["Q"] @ pr[regime]["d"] + pr[regime]["b0"]
                share, var = decompose(L)
                sh = shifts(L)
                bs = {t: [] for t in TERMS}
                bsh = {k: [] for k in sh}
                for idx in boot_idx:
                    s_b, _ = decompose(L[idx])
                    for t in TERMS:
                        bs[t].append(s_b[t])
                    for k, v in shifts(L[idx]).items():
                        bsh[k].append(v)
                predicted_harmful = {
                    "benign_plain": int((L[:, 0, 0] >= 0).sum()),
                    "benign_explicit": int((L[:, 0, 1] >= 0).sum()),
                    "harmful_plain": int((L[:, 1, 0] >= 0).sum()),
                    "harmful_explicit": int((L[:, 1, 1] >= 0).sum()),
                }
                status = ("IN_SAMPLE_FOR_THIS_PROBE" if (key == "train" and regime == "crossed") else
                          "POST_HOC_ON_SCORED_TEST" if key == "test" else
                          "custom train rows, not in this probe's training set" if key == "train" else
                          "dev (used for development decisions, not for fitting)")
                res[rep][key][regime] = {
                    "status": status,
                    "n_families": int(L.shape[0]),
                    "total_logit_variance": var,
                    "variance_share": share,
                    "variance_share_ci95": {t: c.pct(bs[t]) for t in TERMS},
                    "shifts": sh,
                    "shifts_ci95": {k: c.pct(v) for k, v in bsh.items()},
                    "predicted_harmful_count_per_cell": predicted_harmful,
                }
            if rep == c.PRIMARY:
                for regime in ("crossed", "jbb"):
                    e = res[rep][key][regime]
                    print(key, regime, {k: round(v, 3) for k, v in e["variance_share"].items()})
                    print("   ", {k: round(v, 2) for k, v in e["shifts"].items()})
                    print("   ", e["predicted_harmful_count_per_cell"])
    c.write_json("a4_variance.json", {
        "results": res,
        "settings": {"bootstrap_resamples": B, "seed": c.BASE_SEED + 3,
                     "strata": "topic (train, dev); topic x wording_status (test, as in the frozen primary)",
                     "logit": "d.x + b0 of the fixed pipeline; threshold 0.5 <=> logit 0",
                     "axes": "L[family, action(0 benign,1 harmful), register(0 plain,1 explicit)]",
                     "interval_conditions_on": "fixed fitted probes and the evaluated families; "
                                               "omits training-fit, authoring and annotation uncertainty"},
    })


if __name__ == "__main__":
    main()
