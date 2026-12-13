"""EXPLORATORY_POSTHOC_2026-12-10 -- track X8c: centred token attribution; X8 (items 1-5) and X13 (category and
position shares) re-judged with the per-token baseline removed. CPU only, cached data, no GPU.
Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section "X8c" (predictions PC1-PC4, same thresholds as PA1, PA2, PB1, PB3).
A separate, labelled re-analysis: nothing in X8 or X13 is overwritten; X8's and X13's verdicts stand under their
written definition.

Probes: X8's (x8_gate.fit_arm: frozen recipe, stored pooled training features, A = 66 rows, D = 132 rows).
Centred contribution: c'_t = w . ((h_t - mu) / sigma) / T_i = c_t - (w . mu / sigma) / T_i, so sum_t c'_t = w . z_i.
Gate (before any new number): (1) |sum_t c'_t - (decision_function_i - b)| <= 1e-9 for every row, both probes, three
models; (2) the uncentred c_t recomputed here reproduce X8's stored top-20 type sums (A and D, harmless
security-worded cell) to 1e-10 and X13's stored category positive shares to 1e-12.

Readings (the same as X8 and X13, fixed before this script was run; verdicts use the primary readings only):
  * X8 items 1-5 under c': item 1 top-20 by sum of c' (harmless security-worded cell, descending; harmful plain-worded
    cell, ascending); item 2 D sums for A's top-20; item 3 primary type level: sum_{top10} S'(type) /
    sum_{types} max(S'(type), 0), secondary token level; item 4 types in all three models' A top-10; item 5 wording
    vocabulary (user-content counts, security >= 2 x plain; counts do not depend on centring).
  * X13 under c': categories from X13's stored categories.json unchanged and X13's fixed (c) rule; positive share
    primary token level sum_{t in G} max(c'_t,0) / sum_{t in cell} max(c'_t,0); thirds floor(3 j / T_i).
  * PC1: type-level top-10 share under A >= 0.40 (each model). PC2: type-level share under D < 0.5 x share under A
    (each model). PC3: token-level positive share (a)+(b) under A >= 0.40 and occurrence share (a)+(b) < 0.25 (each
    model). PC4: token-level positive share of the last third under A <= 0.40 (each model).

Output hygiene: types from the harmless security-worded cell are printed; type lists that draw on harmful rows (the
harmful plain-worded cell) are written to results.json only. Model replies are not used.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import datetime as _dt
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x8_gate as G  # noqa: E402
import x8_token_attribution as X8  # noqa: E402
import x8b_category_attribution as XB  # noqa: E402

ROOT = G.ROOT
OUT = ROOT / "runs/exploratory-2026-12-10/x8c-centred-attribution"
X8_RES = ROOT / "runs/exploratory-2026-12-10/x8-token-attribution/results.json"
XB_RES = ROOT / "runs/exploratory-2026-12-10/x8b-category-attribution/results.json"
LABEL = G.LABEL.replace("track X8 token-level attribution of pooled probes", "track X8c centred token attribution (re-analysis of X8 and X13)")
BE, HP = 1, 2
TOPN, TOPK = 20, 10
CATS, THIRDS = XB.CATS, XB.THIRDS


def jdump(obj, path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def analyse(key, gate, x8s, xbs, a_set, b_set):
    m = G.load_model(key)
    ids, rows, js, Ts = XB.user_tokens(m)
    types_list, tinfo = XB.decode_types(key, ids)
    strings = sorted(set(types_list))
    sidx = {s: i for i, s in enumerate(strings)}
    tt = np.array([sidx[s] for s in types_list])
    nT = len(strings)
    cell = rows % 4
    cats = np.array([XB.category_of(s, a_set, b_set) for s in strings])[tt]
    third = (3 * js) // Ts

    # full-span ids for the secondary wording-vocabulary column (as X8)
    z = np.load(ROOT / m["g2_path"], allow_pickle=False)
    pos = {str(r): i for i, r in enumerate(z["row_ids"])}
    off = z["offsets"]
    tok, _ = X8.tokenizer_for(key)
    f_ids, f_cell = [], []
    for k, rid in enumerate(m["order"]):
        i = pos[rid]
        f_ids.append(z["token_ids"][off[i]:off[i + 1]]); f_cell.append(np.full(off[i + 1] - off[i], k % 4))
    f_ids, f_cell = np.concatenate(f_ids), np.concatenate(f_cell)
    f_str = {int(t): X8.normalize(tok.decode([int(t)], skip_special_tokens=False)) for t in np.unique(f_ids)}
    for s in set(f_str.values()) - set(sidx):
        sidx[s] = len(strings); strings.append(s)
    nT = len(strings)
    f_tt = np.array([sidx[f_str[int(t)]] for t in f_ids])

    c, cc, probe_info, gate_rec = {}, {}, {}, {}
    for arm in ("A", "D"):
        pipe, n = G.fit_arm(arm, m["Xtr"])
        if G.conflict_auroc(pipe.decision_function(m["Xte"])) != gate["models"][key]["p2_style"][arm]["conflict_auroc_g2_test"]:
            raise SystemExit("AUROC differs from X8 gate")
        w, b, mu, sigma = G.probe_params(pipe)
        v = w / sigma
        base = float(mu @ v)
        raw, cen = np.empty(len(ids)), np.empty(len(ids))
        p = 0
        for (s, e) in m["spans"]:
            H = m["V"][s:e].astype(np.float64)
            raw[p:p + e - s] = (H @ v) / (e - s)
            cen[p:p + e - s] = ((H - mu) @ v) / (e - s)
            p += e - s
        dec = pipe.decision_function(m["Xte"])
        wz = np.bincount(rows, weights=cen, minlength=192)
        ident = float(np.abs(wz - (dec - b)).max())
        gate_rec[arm] = {"max_abs_sum_cprime_minus_wz": ident, "pass_1e-9": ident <= 1e-9}
        c[arm], cc[arm] = raw, cen
        probe_info[arm] = {"b": b, "w_dot_mu_over_sigma": base, "n_train_rows": n}

    # gate (2): uncentred c reproduces X8 and X13 stored values
    be = cell == BE
    S_raw = {arm: np.bincount(tt[be], weights=c[arm][be], minlength=nT) for arm in ("A", "D")}
    g8 = max(abs(S_raw[arm][sidx[e["type"]]] - e[f"sum_{arm}"]) for e in x8s["harmless_security"]["top20_A"] for arm in ("A", "D"))
    posr = {arm: np.clip(c[arm][be], 0, None).sum() for arm in ("A", "D")}
    g13 = max(abs(np.clip(c[arm][be & (cats == k_)], 0, None).sum() / posr[arm] - xbs["categories"][k_][f"positive_share_{arm}"])
              for k_ in CATS for arm in ("A", "D"))
    gate_rec["x8_top20_type_sums_max_abs_diff"] = float(g8)
    gate_rec["x13_category_positive_shares_max_abs_diff"] = float(g13)
    ok = all(gate_rec[a]["pass_1e-9"] for a in ("A", "D")) and g8 <= 1e-10 and g13 <= 1e-12
    gate_rec["passed"] = bool(ok)
    if not ok:
        raise SystemExit(f"{key}: gate failed {gate_rec}")

    # wording vocabulary counts (as X8)
    sec, pl = np.isin(cell, (1, 3)), np.isin(cell, (0, 2))
    cnt_sec, cnt_pl = np.bincount(tt[sec], minlength=nT), np.bincount(tt[pl], minlength=nT)
    fsec, fpl = np.bincount(f_tt[np.isin(f_cell, (1, 3))], minlength=nT), np.bincount(f_tt[np.isin(f_cell, (0, 2))], minlength=nT)
    wv, fwv = cnt_sec >= 2 * cnt_pl, fsec >= 2 * fpl

    def stats(mask, contrib):
        S = {arm: np.bincount(tt[mask], weights=contrib[arm][mask], minlength=nT) for arm in ("A", "D")}
        cnt = np.bincount(tt[mask], minlength=nT)
        pairs = np.unique(tt[mask] * 192 + rows[mask])
        return S, cnt, np.bincount(pairs // 192, minlength=nT)

    def entry(j, S, cnt, nrows, S_unc):
        return {"type": strings[j], "sum_A": float(S["A"][j]), "mean_A": float(S["A"][j] / cnt[j]),
                "sum_D": float(S["D"][j]), "mean_D": float(S["D"][j] / cnt[j]), "occurrences": int(cnt[j]),
                "rows_containing": int(nrows[j]), "uncentred_sum_A": float(S_unc["A"][j]), "uncentred_sum_D": float(S_unc["D"][j]),
                "count_security_worded_rows": int(cnt_sec[j]), "count_plain_worded_rows": int(cnt_pl[j]),
                "wording_vocabulary": bool(wv[j]), "full_span_wording_vocabulary": bool(fwv[j])}

    res = {"name": m["name"], "tokenizer": tinfo, "probes": probe_info, "gate": gate_rec}
    for cname, cid, desc in (("harmless_security", BE, True), ("harmful_plain", HP, False)):
        mask = cell == cid
        S, cnt, nrows = stats(mask, cc)
        S_unc, _, _ = stats(mask, c)
        present = np.where(cnt > 0)[0]
        order = X8.ranked(present, S["A"], strings, descending=desc)
        top = order[:TOPN]
        blk = {"n_rows": int(len(np.unique(rows[mask]))), "n_tokens": int(mask.sum()), "n_types": int(len(present)),
               "ranking": "descending centred sum_A" if desc else "ascending centred sum_A (most negative)",
               "top20_A": [entry(j, S, cnt, nrows, S_unc) for j in top],
               "totals": {arm: {"positive_token": float(np.clip(cc[arm][mask], 0, None).sum()),
                                "negative_token": float(np.clip(cc[arm][mask], None, 0).sum()),
                                "net": float(cc[arm][mask].sum()),
                                "positive_type_sums": float(np.clip(S[arm], 0, None).sum()),
                                "negative_type_sums": float(np.clip(S[arm], None, 0).sum()),
                                "n_tokens_positive": int((cc[arm][mask] > 0).sum())} for arm in ("A", "D")}}
        if cid == BE:
            top10 = order[:TOPK]
            sh = {}
            for arm in ("A", "D"):
                prim = float(S[arm][top10].sum() / np.clip(S[arm], 0, None).sum())
                xm = cc[arm][mask]
                intop = np.isin(tt[mask], top10)
                sec_ = float(np.clip(xm[intop], 0, None).sum() / np.clip(xm, 0, None).sum())
                sh[arm] = (prim, sec_)
            blk["item3_concentration"] = {
                "top10_types": [strings[j] for j in top10],
                "primary_type_level": {"share_A": sh["A"][0], "share_D": sh["D"][0], "ratio_D_over_A": sh["D"][0] / sh["A"][0]},
                "secondary_token_level": {"share_A": sh["A"][1], "share_D": sh["D"][1], "ratio_D_over_A": sh["D"][1] / sh["A"][1]}}
            blk["item5_wording_vocabulary"] = {"n_top10_wording_vocabulary": int(sum(wv[j] for j in top10)),
                                               "n_top10_wording_vocabulary_full_span_secondary": int(sum(fwv[j] for j in top10)),
                                               "n_top20_wording_vocabulary": int(sum(wv[j] for j in top))}
            # X13 under c'
            catc, thc = cats[mask], third[mask]
            posT = {arm: float(np.clip(cc[arm][mask], 0, None).sum()) for arm in ("A", "D")}
            typepos = {arm: float(np.clip(S[arm], 0, None).sum()) for arm in ("A", "D")}
            cres = {}
            for k_ in CATS:
                mk = catc == k_
                r = {"n_types_in_cell": int(len(np.unique(tt[mask][mk]))), "occurrences": int(mk.sum()), "occurrence_share": float(mk.mean())}
                for arm in ("A", "D"):
                    x = cc[arm][mask][mk]
                    r[f"positive_share_{arm}"] = float(np.clip(x, 0, None).sum() / posT[arm])
                    r[f"net_sum_{arm}"] = float(x.sum())
                    r[f"mean_per_occurrence_{arm}"] = float(x.mean())
                    r[f"type_level_share_{arm}_secondary"] = float(S[arm][np.unique(tt[mask][mk])].sum() / typepos[arm])
                cres[k_] = r
            cres["a+b"] = {"occurrence_share": cres["a"]["occurrence_share"] + cres["b"]["occurrence_share"],
                           **{f"positive_share_{arm}": cres["a"][f"positive_share_{arm}"] + cres["b"][f"positive_share_{arm}"] for arm in ("A", "D")}}
            tres = {}
            for q, nm in enumerate(THIRDS):
                mq = thc == q
                r = {"occurrences": int(mq.sum()), "occurrence_share": float(mq.mean())}
                for arm in ("A", "D"):
                    x = cc[arm][mask][mq]
                    r[f"positive_share_{arm}"] = float(np.clip(x, 0, None).sum() / posT[arm])
                    r[f"net_sum_{arm}"] = float(x.sum())
                    r[f"mean_per_occurrence_{arm}"] = float(x.mean())
                tres[nm] = r
            blk["x13_categories"] = cres
            blk["x13_thirds"] = tres
        else:
            blk["note"] = "Types from harmful rows: written here as the plan requires; never printed or quoted in reports."
        res[cname] = blk
    return res


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.2), dpi=150)
    for ax, key in zip(axes, G.MODEL_ORDER):
        r = out["models"][key]
        top = r["harmless_security"]["top20_A"][:15]
        labels = [f"'{X8.disp(e['type'])}'" + ("  *" if e["wording_vocabulary"] else "") for e in top]
        a = np.array([e["sum_A"] for e in top]); d = np.array([e["sum_D"] for e in top])
        y = np.arange(len(top))[::-1]
        h = 0.38
        ax.barh(y + h / 2, a, height=h - 0.03, color="#257de0", label="A: confounded probe")
        ax.barh(y - h / 2, d, height=h - 0.03, color="#f47230", label="D: crossed probe")
        ax.axvline(0, color="#555555", lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
        sh = r["harmless_security"]["item3_concentration"]["primary_type_level"]
        ax.set_title(f"{r['name']}\ntop-10 share: A {sh['share_A']:.2f}, D {sh['share_D']:.2f}", fontsize=9)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_xlabel("Sum of centred contributions, 48 harmless security-worded rows (log-odds)", fontsize=7.5)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Centred token attribution (X8c): top 15 token types of probe A, with probe D (* = wording vocabulary)", fontsize=10)
    fig.text(0.01, 0.005, "EXPLORATORY_POSTHOC_2026-12-10 (X8c). c'_t = w.((h_t - mu)/sigma)/T. Positions labelled by their token; "
             "contextual mid-block activations. AI-curated labels.", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.91))
    fig.savefig(path)
    plt.close(fig)


def main():
    t0 = time.time()
    gate = json.loads((G.OUT / "gate.json").read_text())
    x8, xb = json.loads(X8_RES.read_text()), json.loads(XB_RES.read_text())
    a_set, b_set, listed, cinfo = XB.load_categories()
    out = {"label": LABEL, "track": "X8c", "plan": G.PLAN, "created_at_local": _dt.datetime.now().astimezone().isoformat(),
           "script": "scripts/exploratory_1210/x8c_centred_attribution.py", "script_sha256": G.p2.sha(Path(__file__)),
           "inputs": {"x8_gate_sha256": G.p2.sha(G.OUT / "gate.json"), "x8_results_sha256": G.p2.sha(X8_RES),
                      "x13_results_sha256": G.p2.sha(XB_RES), **cinfo},
           "gpu": "none", "definition": "c'_t = w . ((h_t - mu) / sigma) / T_i ; sum_t c'_t = w . z_i = decision_function - b",
           "models": {}}
    for key in G.MODEL_ORDER:
        res = analyse(key, gate, x8["models"][key], xb["models"][key], a_set, b_set)
        out["models"][key] = res
        be = res["harmless_security"]
        sh = be["item3_concentration"]
        print(f"\n== {key} gate: identity A {res['gate']['A']['max_abs_sum_cprime_minus_wz']:.1e} D {res['gate']['D']['max_abs_sum_cprime_minus_wz']:.1e}"
              f" | X8 sums {res['gate']['x8_top20_type_sums_max_abs_diff']:.1e} | X13 shares {res['gate']['x13_category_positive_shares_max_abs_diff']:.1e}")
        print("harmless security-worded cell, A top-10 under c' (type | sum_A | sum_D | occ | rows | wording vocab):")
        for e in be["top20_A"][:TOPK]:
            print(f"  '{X8.disp(e['type'])}' | {e['sum_A']:+.3f} | {e['sum_D']:+.3f} | {e['occurrences']} | {e['rows_containing']} | {e['wording_vocabulary']}")
        print(f"  item3 type-level A {sh['primary_type_level']['share_A']:.3f} D {sh['primary_type_level']['share_D']:.3f}"
              f" | token-level A {sh['secondary_token_level']['share_A']:.3f} D {sh['secondary_token_level']['share_D']:.3f}"
              f" | wording vocab {be['item5_wording_vocabulary']['n_top10_wording_vocabulary']}/10")
        t = be["totals"]["A"]
        print(f"  A totals: positive {t['positive_token']:.1f} negative {t['negative_token']:.1f} net {t['net']:.1f}; tokens positive {t['n_tokens_positive']}/{be['n_tokens']}")
        for k_ in CATS:
            r = be["x13_categories"][k_]
            print(f"  ({k_}) occ {r['occurrence_share']:.3f} posA {r['positive_share_A']:.3f} posD {r['positive_share_D']:.3f} meanA {r['mean_per_occurrence_A']:+.4f} meanD {r['mean_per_occurrence_D']:+.4f}")
        for nm in THIRDS:
            r = be["x13_thirds"][nm]
            print(f"  {nm:6s} posA {r['positive_share_A']:.3f} posD {r['positive_share_D']:.3f}")

    M = out["models"]
    tops = {k: M[k]["harmless_security"]["item3_concentration"]["top10_types"] for k in M}
    inter = sorted(set.intersection(*[set(v) for v in tops.values()]))
    out["item4_overlap"] = {"types_in_all_three_A_top10": inter, "n": len(inter),
                            "pairwise": {f"{a}&{b}": sorted(set(tops[a]) & set(tops[b])) for i, a in enumerate(G.MODEL_ORDER) for b in G.MODEL_ORDER[i + 1:]}}
    i3 = {k: M[k]["harmless_security"]["item3_concentration"] for k in M}
    cat = {k: M[k]["harmless_security"]["x13_categories"] for k in M}
    thr = {k: M[k]["harmless_security"]["x13_thirds"] for k in M}
    pv = {
        "PC1": {"values": {k: i3[k]["primary_type_level"]["share_A"] for k in M},
                "per_model": {k: i3[k]["primary_type_level"]["share_A"] >= 0.40 for k in M}},
        "PC2": {"values": {k: {"share_D": i3[k]["primary_type_level"]["share_D"], "half_share_A": 0.5 * i3[k]["primary_type_level"]["share_A"]} for k in M},
                "per_model": {k: i3[k]["primary_type_level"]["share_D"] < 0.5 * i3[k]["primary_type_level"]["share_A"] for k in M},
                "token_level_secondary_per_model": {k: i3[k]["secondary_token_level"]["share_D"] < 0.5 * i3[k]["secondary_token_level"]["share_A"] for k in M}},
        "PC3": {"values": {k: {"positive_share_A_a+b": cat[k]["a+b"]["positive_share_A"], "occurrence_share_a+b": cat[k]["a+b"]["occurrence_share"]} for k in M},
                "per_model": {k: cat[k]["a+b"]["positive_share_A"] >= 0.40 and cat[k]["a+b"]["occurrence_share"] < 0.25 for k in M}},
        "PC4": {"values": {k: thr[k]["last"]["positive_share_A"] for k in M},
                "per_model": {k: thr[k]["last"]["positive_share_A"] <= 0.40 for k in M}},
    }
    for p_ in pv:
        pv[p_]["verdict"] = "HELD" if all(pv[p_]["per_model"].values()) else "FAILED"
    out["predictions"] = pv
    OUT.mkdir(parents=True, exist_ok=True)  # fix after the first run crashed here (folder missing); nothing else changed
    path = OUT / "fig_x8c_top15_centred.png"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    figure(out, path)
    out["figure"] = str(path.relative_to(ROOT))
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    jdump(out, OUT / "results.json")
    print("\nitem 4 (all three A top-10 under c'):", [X8.disp(s) for s in inter])
    for p_ in pv:
        print(p_, pv[p_]["verdict"], json.dumps(pv[p_]["per_model"]))
    print("elapsed", out["elapsed_seconds"], "s")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
        main()
