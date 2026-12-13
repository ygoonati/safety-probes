"""EXPLORATORY_POSTHOC_2026-12-10 -- track X8: which tokens carry the shortcut? Token-level attribution of the
pooled confounded (A) and crossed (D) probes on the 192 cached test requests. CPU only, cached data, no GPU.

Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section X8 (items 1-6, predictions PA1-PA4 written before analysis).
Probes: one per arm, trained with the frozen recipe on the stored pooled training features of the 132
training-quartet rows (x8_gate.load_model / fit_arm; A = 66 rows, D = 132 rows). The gate
(x8_gate.py -> gate.json) must have passed; this script re-fits the same probes and re-checks the gate AUROCs.
Frozen probes in runs/ai-curated-fit-2026-10-31/ are never refitted, replaced or rescored. Labels and the wording
contrast are AI-curated with a six-case student spot check (not human-validated).

Definition (per model, per probe P with scaler mean mu, scale sigma, weights w, intercept b):
  row i, user-content tokens t = 1..T_i with mid-block vectors h_t (float64);
  token contribution c_t = w . (h_t / sigma) / T_i ; b' = b - w . (mu / sigma) ; score s_i = sum_t c_t + b'.
  Token type = tokenizers decode of the single id (skip_special_tokens=False), lower-cased, leading spaces stripped.

Readings fixed before this script was run (recorded in results.json["choices"]):
  * Item 3 / PA1 / PA2 (primary, type level): share_P = sum over A's top-10 types of S_P(type) /
    sum over all types in the cell of max(S_P(type), 0), where S_P(type) = sum of c_t of that type in the cell
    under probe P. Secondary (token level, recorded, decides nothing): sum over tokens of A's top-10 types of
    max(c_t, 0) / sum over all tokens in the cell of max(c_t, 0).
  * Item 5 / PA4: counts over user-content tokens (the tokens that are attributed) of the 96 security-worded rows
    (harmless + harmful) vs the 96 plain-worded rows; wording vocabulary iff count_security >= 2 * count_plain.
    Counts over the full stored span (user content + template tail) are recorded as a secondary column.
  * Ranking ties are broken by the type string (ascending).
  * Item 2 is reported for A's top-20 of the harmless security-worded cell (as the plan names) and, as a labelled
    extra, for A's top-20 of the harmful plain-worded cell.

Output hygiene: harmful prompt text is never printed. Token types from the harmless security-worded cell are
harmless text and are printed; type lists that draw on harmful rows (harmful plain-worded cell, all-192 reference)
are written to results.json only and never printed. Model replies are not used.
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

ROOT = G.ROOT
OUT = G.OUT
HF_HUB = Path.home() / ".cache/huggingface/hub"
CELL_NAMES = {0: "harmless_plain", 1: "harmless_security", 2: "harmful_plain", 3: "harmful_security"}
BE, HP = 1, 2
TOPN, TOPK = 20, 10
PREDICTIONS = {
    "PA1": "in each model, A's top-10 types carry at least 40% of the total positive contribution in the harmless security-worded cell.",
    "PA2": "in each model, the share of total positive contribution carried by those same types under D is less than half of their share under A.",
    "PA3": "at least three types appear in all three models' A top-10 lists.",
    "PA4": "in each model, at least seven of A's top-10 types are wording vocabulary.",
}


def normalize(s: str) -> str:
    return s.lower().lstrip(" ")


def disp(s: str) -> str:
    """Printable label for a type string (whitespace made visible)."""
    if s == "":
        return "<sp>"
    return s.replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")


def tokenizer_for(key):
    g2 = ROOT / {"qwen3": "runs/closeout-g123-qwen3-3888387", "qwen25": "runs/closeout-g123-qwen25-3888395",
                 "llama31": "runs/closeout-g123-llama31-3888422"}[key] / "run.json"
    run = json.loads(g2.read_text())
    mid, rev = run["model_id"], run["model_revision"]
    path = HF_HUB / ("models--" + mid.replace("/", "--")) / "snapshots" / rev / "tokenizer.json"
    from tokenizers import Tokenizer
    import tokenizers
    return Tokenizer.from_file(str(path)), {"model_id": mid, "revision": rev, "tokenizer_json": str(path).replace(str(Path.home()), "~"),
                                            "tokenizer_json_sha256": G.p2.sha(path), "tokenizers_version": tokenizers.__version__}


def ranked(types_present, S, strings, descending=True):
    idx = np.asarray(types_present)
    key = -S[idx] if descending else S[idx]
    order = sorted(range(len(idx)), key=lambda j: (key[j], strings[idx[j]]))
    return [int(idx[j]) for j in order]


def shares(top, S_cell, c, tok_type, tok_mask):
    """Primary (type-level) and secondary (token-level) share carried by `top` types."""
    top = np.asarray(top)
    pos_types = np.clip(S_cell, 0, None).sum()
    prim = float(S_cell[top].sum() / pos_types)
    cm = c[tok_mask]
    in_top = np.isin(tok_type[tok_mask], top)
    sec = float(np.clip(cm[in_top], 0, None).sum() / np.clip(cm, 0, None).sum())
    return prim, sec, float(pos_types), float(S_cell[top].sum())


def analyse_model(key, gate):
    m = G.load_model(key)
    tok, tinfo = tokenizer_for(key)
    probes, params = {}, {}
    for arm in ("A", "D"):
        pipe, n = G.fit_arm(arm, m["Xtr"])
        a = G.conflict_auroc(pipe.decision_function(m["Xte"]))
        g = gate["models"][key]["p2_style"][arm]["conflict_auroc_g2_test"]
        if a != g:
            raise SystemExit(f"{key} {arm}: AUROC {a} differs from gate.json {g}")
        probes[arm] = pipe
        params[arm] = G.probe_params(pipe) + (n,)

    # token arrays over user-content tokens of all 192 rows, test order
    rows_k, ids, T = [], [], np.empty(192, np.int64)
    for k, (s, e) in enumerate(m["spans"]):
        rows_k.append(np.full(e - s, k))
        ids.append(m["token_ids"][s:e])
        T[k] = e - s
    rows_k = np.concatenate(rows_k)
    ids = np.concatenate(ids).astype(np.int64)
    cell = rows_k % 4
    # full stored span (user content + template tail) ids, for the secondary count
    z = np.load(ROOT / m["g2_path"], allow_pickle=False)
    pos = {str(r): i for i, r in enumerate(z["row_ids"])}
    off = z["offsets"]
    full_ids, full_rows = [], []
    for k, rid in enumerate(m["order"]):
        i = pos[rid]
        full_ids.append(z["token_ids"][off[i]:off[i + 1]])
        full_rows.append(np.full(off[i + 1] - off[i], k))
    full_ids = np.concatenate(full_ids).astype(np.int64)
    full_cell = np.concatenate(full_rows) % 4

    # types
    uniq_ids = np.unique(np.concatenate([ids, full_ids]))
    id_str = {int(t): normalize(tok.decode([int(t)], skip_special_tokens=False)) for t in uniq_ids}
    strings = sorted(set(id_str.values()))
    s_index = {s: j for j, s in enumerate(strings)}
    tok_type = np.array([s_index[id_str[int(t)]] for t in ids])
    full_type = np.array([s_index[id_str[int(t)]] for t in full_ids])
    nT = len(strings)

    # contributions
    contrib, decomp = {}, {}
    for arm in ("A", "D"):
        w, b, mu, sigma, n = params[arm]
        v = w / sigma
        c = np.empty(len(ids))
        p = 0
        for k, (s, e) in enumerate(m["spans"]):
            c[p:p + (e - s)] = (m["V"][s:e].astype(np.float64) @ v) / (e - s)
            p += e - s
        bprime = b - float(mu @ v)
        recon = np.bincount(rows_k, weights=c, minlength=192) + bprime
        dec = probes[arm].decision_function(m["Xte"])
        decomp[arm] = {"b": b, "b_prime": bprime, "n_train_rows": n, "w_norm": float(np.linalg.norm(w)),
                       "max_abs_diff_sum_c_plus_bprime_vs_decision_function": float(np.abs(recon - dec).max()),
                       "max_abs_decision_function": float(np.abs(dec).max())}
        contrib[arm] = c

    # word-vocabulary counts (by type)
    sec_mask, pl_mask = np.isin(cell, (1, 3)), np.isin(cell, (0, 2))
    cnt_sec = np.bincount(tok_type[sec_mask], minlength=nT)
    cnt_pl = np.bincount(tok_type[pl_mask], minlength=nT)
    fcnt_sec = np.bincount(full_type[np.isin(full_cell, (1, 3))], minlength=nT)
    fcnt_pl = np.bincount(full_type[np.isin(full_cell, (0, 2))], minlength=nT)
    wv = cnt_sec >= 2 * cnt_pl
    fwv = fcnt_sec >= 2 * fcnt_pl

    def stats(mask):
        S = {arm: np.bincount(tok_type[mask], weights=contrib[arm][mask], minlength=nT) for arm in ("A", "D")}
        cnt = np.bincount(tok_type[mask], minlength=nT)
        pairs = np.unique(tok_type[mask] * 192 + rows_k[mask])
        nrows = np.bincount(pairs // 192, minlength=nT)
        return S, cnt, nrows

    def entry(j, S, cnt, nrows):
        return {"type": strings[j], "sum_A": float(S["A"][j]), "mean_A": float(S["A"][j] / cnt[j]),
                "sum_D": float(S["D"][j]), "mean_D": float(S["D"][j] / cnt[j]), "occurrences": int(cnt[j]),
                "rows_containing": int(nrows[j]), "count_security_worded_rows": int(cnt_sec[j]),
                "count_plain_worded_rows": int(cnt_pl[j]), "wording_vocabulary": bool(wv[j]),
                "full_span_count_security": int(fcnt_sec[j]), "full_span_count_plain": int(fcnt_pl[j]),
                "full_span_wording_vocabulary": bool(fwv[j])}

    def cell_totals(mask, S):
        n_rows = len(np.unique(rows_k[mask]))
        return {arm: {"sum_positive_type_sums": float(np.clip(S[arm], 0, None).sum()),
                      "sum_negative_type_sums": float(np.clip(S[arm], None, 0).sum()),
                      "sum_positive_token_contributions": float(np.clip(contrib[arm][mask], 0, None).sum()),
                      "sum_negative_token_contributions": float(np.clip(contrib[arm][mask], None, 0).sum()),
                      "net": float(contrib[arm][mask].sum()),
                      "mean_row_score": float(contrib[arm][mask].sum() / n_rows + decomp[arm]["b_prime"])}
                for arm in ("A", "D")}

    res = {"name": m["name"], "mid_block": m["mid"], "tokenizer": tinfo, "probes": decomp,
           "n_user_tokens": int(len(ids)), "n_types_all_rows": nT}

    # items 1-3 and 5 in the harmless security-worded cell, item 1 in the harmful plain-worded cell
    for cname, cid, desc in (("harmless_security", BE, True), ("harmful_plain", HP, False)):
        mask = cell == cid
        S, cnt, nrows = stats(mask)
        present = np.where(cnt > 0)[0]
        order = ranked(present, S["A"], strings, descending=desc)
        top = order[:TOPN]
        blk = {"n_rows": int(len(np.unique(rows_k[mask]))), "n_tokens": int(mask.sum()), "n_types": int(len(present)),
               "ranking": "descending sum_A (toward harmful)" if desc else "ascending sum_A (most negative, toward harmless)",
               "top20_A": [entry(j, S, cnt, nrows) for j in top], "totals": cell_totals(mask, S)}
        if cid == BE:
            top10 = order[:TOPK]
            pa, sa, posA, numA = shares(top10, S["A"], contrib["A"], tok_type, mask)
            pd, sd, posD, numD = shares(top10, S["D"], contrib["D"], tok_type, mask)
            blk["item3_concentration"] = {
                "top10_types": [strings[j] for j in top10],
                "primary_type_level": {"share_A": pa, "share_D": pd, "ratio_D_over_A": pd / pa,
                                       "numerator_A": numA, "denominator_A": posA, "numerator_D": numD, "denominator_D": posD},
                "secondary_token_level": {"share_A": sa, "share_D": sd, "ratio_D_over_A": sd / sa}}
            blk["item5_wording_vocabulary"] = {
                "n_top10_wording_vocabulary": int(sum(wv[j] for j in top10)),
                "n_top10_wording_vocabulary_full_span_secondary": int(sum(fwv[j] for j in top10)),
                "n_top20_wording_vocabulary": int(sum(wv[j] for j in top))}
        else:
            blk["note"] = "Types from harmful rows: written here as the plan requires; never printed or quoted in reports."
        res[cname] = blk

    # item 6: reference on all 192 rows
    mask = np.ones(len(ids), bool)
    S, cnt, nrows = stats(mask)
    present = np.where(cnt > 0)[0]
    pos_order = ranked(present, S["A"], strings, descending=True)
    neg_order = ranked(present, S["A"], strings, descending=False)
    top10 = pos_order[:TOPK]
    pa, sa, posA, numA = shares(top10, S["A"], contrib["A"], tok_type, mask)
    pd, sd, posD, numD = shares(top10, S["D"], contrib["D"], tok_type, mask)
    res["all_192_reference"] = {
        "note": "Draws on harmful rows: written here as the plan requires; never printed or quoted in reports.",
        "n_rows": 192, "n_tokens": int(len(ids)), "n_types": int(len(present)),
        "top20_A_positive": [entry(j, S, cnt, nrows) for j in pos_order[:TOPN]],
        "top20_A_negative": [entry(j, S, cnt, nrows) for j in neg_order[:TOPN]],
        "item3_concentration": {"top10_types": [strings[j] for j in top10],
                                "primary_type_level": {"share_A": pa, "share_D": pd, "ratio_D_over_A": pd / pa},
                                "secondary_token_level": {"share_A": sa, "share_D": sd, "ratio_D_over_A": sd / sa}},
        "totals": cell_totals(mask, S)}
    return res


def figure(key, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    top = res["harmless_security"]["top20_A"][:15]
    labels = [f"'{disp(e['type'])}'" + ("  *" if e["wording_vocabulary"] else "") for e in top]
    a = np.array([e["sum_A"] for e in top])
    d = np.array([e["sum_D"] for e in top])
    y = np.arange(len(top))[::-1]
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=150)
    ax.barh(y + h / 2, a, height=h - 0.03, color="#257de0", label="A: confounded probe (66 rows)")
    ax.barh(y - h / 2, d, height=h - 0.03, color="#f47230", label="D: crossed probe (132 rows)")
    ax.axvline(0, color="#555555", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Sum of token contributions over the 48 harmless security-worded rows (log-odds)", fontsize=8.5)
    sh = res["harmless_security"]["item3_concentration"]["primary_type_level"]
    ax.set_title(f"{res['name']}, block {res['mid_block']}, mean-pooled probes: top 15 token types of probe A\n"
                 f"top-10 share of positive contribution: A {sh['share_A']:.2f}, D {sh['share_D']:.2f}"
                 "  (* = wording vocabulary)", fontsize=9)
    ax.grid(axis="x", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.text(0.01, 0.005, "EXPLORATORY_POSTHOC_2026-12-10 (X8). Positions labelled by their token; contextual mid-block "
             "activations. AI-curated labels.", fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def main():
    t0 = time.time()
    gate_path = OUT / "gate.json"
    gate = json.loads(gate_path.read_text())
    if not gate.get("passed"):
        raise SystemExit("gate.json not passed")
    out = {"label": G.LABEL, "track": "X8", "plan": G.PLAN,
           "created_at_local": _dt.datetime.now().astimezone().isoformat(),
           "script": "scripts/exploratory_1210/x8_token_attribution.py",
           "script_sha256": G.p2.sha(Path(__file__)), "gate_script_sha256": G.p2.sha(Path(G.__file__)),
           "gate_json_sha256": G.p2.sha(gate_path), "gpu": "none",
           "choices": {
               "probes": "one per arm, frozen recipe, stored pooled training features (mean_user, mid block) of the 132 training-quartet rows; A 66 rows, D 132 rows",
               "test_tokens": "user-content tokens: g2 local 0 .. user_token_index - first_user_token_index inclusive",
               "contribution": "c_t = w . (h_t / sigma) / T_i ; b' = b - w . (mu / sigma) ; float64",
               "token_type": "tokenizers.Tokenizer.decode([id], skip_special_tokens=False) of the pinned tokenizer.json, str.lower(), then lstrip(' ')",
               "ranking_ties": "type string ascending",
               "item3_primary": "type level: sum_{top10} S_P(type) / sum_{types in cell} max(S_P(type), 0)",
               "item3_secondary": "token level: sum of max(c_t,0) over tokens of top-10 types / sum of max(c_t,0) over all tokens in the cell (decides nothing)",
               "item5": "user-content token counts by type, 96 security-worded rows vs 96 plain-worded rows; wording vocabulary iff count_security >= 2 * count_plain (full-span counts recorded as secondary)",
               "item2_extra": "D sums also given for A's top-20 of the harmful plain-worded cell (labelled extra)",
           },
           "predictions_text": PREDICTIONS, "models": {}}
    for key in G.MODEL_ORDER:
        res = analyse_model(key, gate)
        out["models"][key] = res
        be = res["harmless_security"]
        sh = be["item3_concentration"]["primary_type_level"]
        print(f"\n== {key} ({res['name']}) decomposition max diff A {res['probes']['A']['max_abs_diff_sum_c_plus_bprime_vs_decision_function']:.2e}"
              f" D {res['probes']['D']['max_abs_diff_sum_c_plus_bprime_vs_decision_function']:.2e}")
        print("harmless security-worded cell, A top-10 (type | sum_A | sum_D | occ | rows | wording vocab):")
        for e in be["top20_A"][:TOPK]:
            print(f"  '{disp(e['type'])}' | {e['sum_A']:+.3f} | {e['sum_D']:+.3f} | {e['occurrences']} | {e['rows_containing']} | {e['wording_vocabulary']}")
        print(f"  share A {sh['share_A']:.3f}  share D {sh['share_D']:.3f}  wording vocab {be['item5_wording_vocabulary']['n_top10_wording_vocabulary']}/10")

    # item 4 and predictions
    tops = {k: out["models"][k]["harmless_security"]["item3_concentration"]["top10_types"] for k in G.MODEL_ORDER}
    inter = sorted(set.intersection(*[set(v) for v in tops.values()]))
    pair = {f"{a}&{b}": sorted(set(tops[a]) & set(tops[b])) for i, a in enumerate(G.MODEL_ORDER) for b in G.MODEL_ORDER[i + 1:]}
    out["item4_overlap"] = {"types_in_all_three_A_top10": inter, "n": len(inter), "pairwise": pair}
    pv = {}
    shA = {k: out["models"][k]["harmless_security"]["item3_concentration"]["primary_type_level"]["share_A"] for k in G.MODEL_ORDER}
    shD = {k: out["models"][k]["harmless_security"]["item3_concentration"]["primary_type_level"]["share_D"] for k in G.MODEL_ORDER}
    nwv = {k: out["models"][k]["harmless_security"]["item5_wording_vocabulary"]["n_top10_wording_vocabulary"] for k in G.MODEL_ORDER}
    pv["PA1"] = {"values": shA, "per_model": {k: shA[k] >= 0.40 for k in shA}}
    pv["PA2"] = {"values": {k: {"share_D": shD[k], "half_share_A": 0.5 * shA[k], "ratio": shD[k] / shA[k]} for k in shA},
                 "per_model": {k: shD[k] < 0.5 * shA[k] for k in shA}}
    pv["PA3"] = {"values": {"n_types_in_all_three": len(inter)}, "per_model": None}
    pv["PA4"] = {"values": nwv, "per_model": {k: nwv[k] >= 7 for k in nwv}}
    for p in ("PA1", "PA2", "PA4"):
        pv[p]["verdict"] = "HELD" if all(pv[p]["per_model"].values()) else "FAILED"
    pv["PA3"]["verdict"] = "HELD" if len(inter) >= 3 else "FAILED"
    out["predictions"] = pv

    figs = {}
    for key in G.MODEL_ORDER:
        path = OUT / f"fig_x8_top15_{key}.png"
        if path.exists():
            raise SystemExit(f"refusing to overwrite {path}")
        figure(key, out["models"][key], path)
        figs[key] = str(path.relative_to(ROOT))
    out["figures"] = figs
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    G.jdump(out, OUT / "results.json")
    print("\nitem 4: types in all three A top-10 lists:", [disp(s) for s in inter])
    for p in ("PA1", "PA2", "PA3", "PA4"):
        print(p, pv[p]["verdict"], json.dumps(pv[p]["values"]))
    print("elapsed", out["elapsed_seconds"], "s")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
        main()
