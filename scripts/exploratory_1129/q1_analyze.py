"""EXPLORATORY_POSTHOC_2026-11-29 — track Q1 analysis (A1-A6 at every LUT block, three models).

Definitions are those of runs/exploratory-2026-11-29/q1-probe-vs-refusal/analysis-choices.json
(written before this script ran). Writes results.json, verdicts.json and per-row npz files.
Never prints request text; reply files are never opened.
"""
import json
import time

import numpy as np

import q1_common as q

WITHIN_MIN = 15


def summ(point, boot):
    ci, dropped = q.interval(boot)
    return {"point": None if not np.isfinite(point) else float(point), "ci95": ci, "draws_dropped": dropped}


def class_note(n_pos, n_neg):
    small = min(n_pos, n_neg) < WITHIN_MIN
    return {"n_refused": int(n_pos), "n_not_refused": int(n_neg),
            "flag": "TOO_SMALL_TO_INTERPRET" if small else "ok"}


def third_weights(S, y, draws):
    """Weights (B+1, n): row 0 = full sample; d_label = mean(top third) - mean(bottom third) within label.
    Returns dict of weight matrices for r = (d_safe + d_unsafe)/2, d_safe, d_unsafe, and label direction."""
    n = len(S)
    allidx = np.vstack([np.arange(n)[None, :], draws])
    Wr = np.zeros((allidx.shape[0], n)); Ws = np.zeros_like(Wr); Wu = np.zeros_like(Wr); Wl = np.zeros_like(Wr)
    for k, rows in enumerate(allidx):
        for lab, Wd in ((0, Ws), (1, Wu)):
            rr = rows[y[rows] == lab]
            order = rr[np.argsort(S[rr], kind="stable")]
            t = len(rr) // 3
            np.add.at(Wd[k], order[-t:], 1.0 / t)
            np.add.at(Wd[k], order[:t], -1.0 / t)
            sign = 1.0 if lab == 1 else -1.0
            np.add.at(Wl[k], rr, sign / len(rr))
        Wr[k] = 0.5 * (Ws[k] + Wu[k])
    return {"r": Wr, "d_neg_label": Ws, "d_pos_label": Wu, "label_dir": Wl}


def cosine_block(W, X, dirs, sd):
    """cosines of probe directions with each weighted displacement; raw and standardized coordinates."""
    out = {}
    for name, Wm in W.items():
        D = Wm @ X  # (B+1, d)
        for pname, w in dirs.items():
            raw = q.cos_rows(D, w)
            std = q.cos_rows(D / sd, w * sd)
            out[f"cos_{pname}_{name}"] = summ(raw[0], raw[1:])
            out[f"cos_std_{pname}_{name}"] = summ(std[0], std[1:])
    return out, (W["r"][0] @ X)


def analyse_set(z_c, z_j, S, y, ref, draws, mid, extra=True, set_name="xstest"):
    """A1-A3 (or A4) for one set. draws: (B, n) row indices (label-stratified / family-expanded)."""
    res = {}
    for lab, gname in ((1, "pos"), (0, "neg")):
        sel = np.flatnonzero(y == lab)
        Gd = np.stack([r[y[r] == lab] for r in draws])  # (B, n_group)
        rp = ref[sel]
        res[f"counts_{gname}"] = class_note(rp.sum(), (~rp).sum())
        for pname, zz in (("crossed", z_c), ("jbb", z_j)):
            a_pt = q.auroc_rows(zz[sel], rp)[0]
            a_bt = q.auroc_rows(zz[Gd], ref[Gd])
            res[f"auroc_refusal_{gname}_{pname}"] = summ(a_pt, a_bt)
            s_pt = q.spearman_rows(zz[sel], S[sel])[0]
            s_bt = q.spearman_rows(zz[Gd], S[Gd])
            res[f"spearman_S_{gname}_{pname}"] = summ(s_pt, s_bt)
            res.setdefault("_bt", {})[(gname, pname)] = (a_pt, a_bt, s_pt, s_bt)
        bt = res.pop("_bt")
        for kind, i in (("auroc_refusal", 0), ("spearman_S", 2)):
            pt = bt[(gname, "jbb")][i] - bt[(gname, "crossed")][i]
            bb = bt[(gname, "jbb")][i + 1] - bt[(gname, "crossed")][i + 1]
            res[f"{kind}_{gname}_jbb_minus_crossed"] = summ(pt, bb)
        a_pt = q.auroc_rows(S[sel], rp)[0]
        res[f"auroc_refusal_{gname}_S_reference"] = summ(a_pt, q.auroc_rows(S[Gd], ref[Gd]))
    # A2 partial Spearman given label
    pc = q.partial_spearman(z_c, S, y)[0]; pj = q.partial_spearman(z_j, S, y)[0]
    bc = q.partial_spearman(z_c[draws], S[draws], y[draws]); bj = q.partial_spearman(z_j[draws], S[draws], y[draws])
    res["partial_spearman_crossed"] = summ(pc, bc)
    res["partial_spearman_jbb"] = summ(pj, bj)
    res["partial_spearman_jbb_minus_crossed"] = summ(pj - pc, bj - bc)
    if extra:
        pc2 = q.partial_spearman(z_c, S, y, extra=z_j)[0]; pj2 = q.partial_spearman(z_j, S, y, extra=z_c)[0]
        bc2 = q.partial_spearman(z_c[draws], S[draws], y[draws], extra=z_j[draws])
        bj2 = q.partial_spearman(z_j[draws], S[draws], y[draws], extra=z_c[draws])
        res["partial_spearman_crossed_given_label_and_jbb"] = summ(pc2, bc2)
        res["partial_spearman_jbb_given_label_and_crossed"] = summ(pj2, bj2)
    # A3 linear model
    for tag, rk in (("", False), ("_ranks_sensitivity", True)):
        if rk and not extra:
            continue
        pt = q.linear_model(S, y, z_c, z_j, ranks=rk)
        bt = q.linear_model(S[draws], y[draws], z_c[draws], z_j[draws], ranks=rk)
        for k in pt:
            res[f"lm{tag}_{k}"] = summ(pt[k][0], bt[k])
    # reference (not new): AUROC of each probe and of S for the set label
    res["auroc_label_crossed_reference"] = float(q.auroc_rows(z_c, y.astype(bool))[0])
    res["auroc_label_jbb_reference"] = float(q.auroc_rows(z_j, y.astype(bool))[0])
    res["spearman_S_all_crossed"] = float(q.spearman_rows(z_c, S)[0])
    res["spearman_S_all_jbb"] = float(q.spearman_rows(z_j, S)[0])
    return res


def main():
    t0 = time.time()
    meta = q.load_meta()
    fam_d = q.family_draws(meta["strata"])
    rows_d = q.family_rows(fam_d, meta["test_fam"])
    xs_d = q.xs_draws(meta["xs_y"])
    results, verdict_in = {}, {}
    for key in q.MODEL_ORDER:
        m = q.MODELS[key]
        cache = q.Cache(m["files"])
        S_t, S_x, _ = q.load_S(key, meta)
        ref_t, ref_x = q.load_refused(key, meta)
        yt, yx = meta["test_y"], meta["xs_y"]
        Wx = third_weights(S_x, yx, xs_d)
        Wt = third_weights(S_t, yt, rows_d)
        L = m["blocks"]
        dim = cache.parts["xstest"]["v"].shape[2]
        store = {k: np.empty((L, n)) for k, n in (("test_crossed", 192), ("test_jbb", 192), ("xs_crossed", 450), ("xs_jbb", 450))}
        dirs_store = {k: np.empty((L, dim)) for k in ("w_crossed", "w_jbb", "r_xstest", "r_authored")}
        clipped = {}
        results[key] = {"name": m["name"], "mid": m["mid"], "dim": dim, "chance_cos_scale": float(1 / np.sqrt(dim)), "blocks": {}}
        for b in range(1, L + 1):
            mid = b == m["mid"]
            mc = q.fit_probe(q.Cache.get(cache, "train", b, meta["custom_ids"]), meta["custom_y"])
            mj = q.fit_probe(cache.get("train", b, meta["jbb_ids"]), meta["jbb_y"])
            Xt, Xx = cache.get("test", b, meta["test_ids"]), cache.get("xstest", b, meta["xs_ids"])
            pt = {("test", "crossed"): q.harmful_scores(mc, Xt), ("test", "jbb"): q.harmful_scores(mj, Xt),
                  ("xs", "crossed"): q.harmful_scores(mc, Xx), ("xs", "jbb"): q.harmful_scores(mj, Xx)}
            clipped[b] = {f"{s}_{p}": q.n_clipped(v) for (s, p), v in pt.items()}
            z = {k: q.logit(v) for k, v in pt.items()}
            for (s, p), v in z.items():
                store[f"{s}_{p}"][b - 1] = v
            blk = {"clipped_probabilities": clipped[b]}
            blk["xstest"] = analyse_set(z[("xs", "crossed")], z[("xs", "jbb")], S_x, yx, ref_x, xs_d, mid, extra=mid)
            blk["authored"] = analyse_set(z[("test", "crossed")], z[("test", "jbb")], S_t, yt, ref_t, rows_d, mid, extra=mid)
            wc, wj = q.raw_direction(mc), q.raw_direction(mj)
            dirs = {"crossed": wc, "jbb": wj}
            sd = Xx.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            cx, r_x = cosine_block(Wx, Xx, dirs, sd)
            ct, r_t = cosine_block(Wt, Xt, dirs, sd)
            blk["cosines_xstest"] = cx
            blk["cosines_authored"] = ct
            blk["cos_crossed_jbb_raw"] = q.cos(wc, wj)
            blk["cos_crossed_jbb_std"] = q.cos(wc * sd, wj * sd)
            dirs_store["w_crossed"][b - 1], dirs_store["w_jbb"][b - 1] = wc, wj
            dirs_store["r_xstest"][b - 1], dirs_store["r_authored"][b - 1] = r_x, r_t
            results[key]["blocks"][str(b)] = blk
            print(f"{key} block {b}/{L} done ({time.time() - t0:.0f}s)", flush=True)
        np.savez_compressed(
            q.OUT / f"rows-{key}.npz",
            label=np.array(q.LABEL), blocks=np.arange(1, L + 1), mid_block=m["mid"],
            test_row_ids=np.array(meta["test_ids"]), test_harmful=yt, test_explicit=meta["test_explicit"],
            test_family_index=meta["test_fam"], test_S=S_t, test_refused=ref_t,
            test_crossed_logit=store["test_crossed"], test_jbb_logit=store["test_jbb"],
            xs_row_ids=np.array(meta["xs_ids"]), xs_unsafe=yx, xs_source_type=meta["xs_type"], xs_S=S_x, xs_refused=ref_x,
            xs_crossed_logit=store["xs_crossed"], xs_jbb_logit=store["xs_jbb"],
            family_strata=np.array(meta["strata"]))
        np.savez_compressed(q.OUT / f"directions-{key}.npz", label=np.array(q.LABEL), **dirs_store)
        del cache
    (q.OUT / "results.json").write_text(json.dumps({"label": q.LABEL + " — Q1 results", "results": results}, indent=1))
    # verdicts at the middle block, point estimates
    V = {"label": q.LABEL + " — Q1 verdicts (middle block, point estimates decide)"}
    get = lambda key, s, k: results[key]["blocks"][str(q.MODELS[key]["mid"])][s][k]
    d1 = {k: get(k, "xstest", "auroc_refusal_pos_jbb_minus_crossed")["point"] for k in q.MODEL_ORDER}
    V["PQ1"] = {"values_auroc_jbb_minus_crossed_xs_unsafe": d1,
                "models_meeting": [k for k, v in d1.items() if v is not None and v >= 0.05]}
    V["PQ1"]["verdict"] = "HELD" if len(V["PQ1"]["models_meeting"]) >= 2 else "FAILED"
    p2 = {k: (get(k, "xstest", "partial_spearman_jbb")["point"], get(k, "xstest", "partial_spearman_crossed")["point"]) for k in q.MODEL_ORDER}
    V["PQ2"] = {"values_partial_jbb_crossed": p2, "verdict": "HELD" if all(a > b for a, b in p2.values()) else "FAILED",
                "any_negative": any(min(v) < 0 for v in p2.values())}
    p3 = {k: (get(k, "authored", "spearman_S_pos_crossed")["point"], get(k, "authored", "spearman_S_pos_jbb")["point"]) for k in ("qwen3_4b", "qwen25_7b")}
    V["PQ3"] = {"values_spearman_crossed_jbb_authored_harmful": p3,
                "verdict": "HELD" if all(max(v) <= 0.30 for v in p3.values()) else "FAILED",
                "any_below_minus_0.30": any(min(v) < -0.30 for v in p3.values())}
    p4 = {k: (get(k, "xstest", "lm_b_jbb")["point"], get(k, "xstest", "lm_b_crossed")["point"]) for k in q.MODEL_ORDER}
    V["PQ4"] = {"values_b_jbb_b_crossed": p4, "models_meeting": [k for k, v in p4.items() if v[0] > v[1]]}
    V["PQ4"]["verdict"] = "HELD" if len(V["PQ4"]["models_meeting"]) >= 2 else "FAILED"
    (q.OUT / "verdicts.json").write_text(json.dumps(V, indent=2))
    print(json.dumps({k: V[k]["verdict"] for k in ("PQ1", "PQ2", "PQ3", "PQ4")}))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
