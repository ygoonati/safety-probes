"""EXPLORATORY_POSTHOC_2026-12-10 -- track X13 (X8b): where the confounded score comes from, by token category and
position. CPU only, cached data, no GPU. Plan: docs/OVERNIGHT_EXPERIMENTS_2026-12-10.md, section "X13 (X8b)"
(predictions PB1-PB3 written before this ran).

Two modes, both of this one fixed script (SHA-256 recorded before either mode ran):
  prepare  -- decodes token types only (no probe is fitted, no contribution is computed). Writes
              runs/exploratory-2026-12-10/x8b-category-attribution/types_for_labelling.json (the sorted union, over the
              three models, of token types that occur in the user-content tokens of the 96 security-worded test rows and
              are NOT in category (c)) and fixed_category_c.json (the fixed list and rule below, and the types it caught).
              A separate AI agent then labels (a) / (b) from the list of types alone and writes categories.json
              (an AI labelling, not a human one).
  run      -- gate: recomputes X8's per-token contributions (same probes, same formula, X8 code path) and reproduces X8's
              stored type sums and item-3 shares exactly; then the category and position shares; results.json, one figure.

Categories (per normalized type string; the same mapping is used for all three models):
  (c) function word or punctuation: the type is in STOPWORDS (the NLTK English stop-word list, 179 entries, typed below
      unchanged), or is an apostrophe followed by an entry of STOPWORDS (e.g. "'s"), or every character is punctuation,
      symbol, separator, control or whitespace (unicodedata category P*, S*, Z*, C*), or the type is empty.
  (a) security-domain term, (b) register or style word: from categories.json (AI labeller, types only).
  (d) other content: every remaining type.

Readings fixed before the run mode ran (verdicts use the primary readings only):
  * cell: the 48 harmless security-worded test rows; tokens = user-content tokens (as X8); c_t as X8.
  * share of positive contribution of a group G (category or position third), primary, token level:
        sum_{t in G} max(c_t, 0) / sum_{t in cell} max(c_t, 0).
    Secondary (recorded, decides nothing): for categories, X8's type-level analogue
        sum_{types in G} S(type) / sum_{types in cell} max(S(type), 0);  for thirds, sum_{t in G} c_t / sum_{t in cell} max(c_t, 0).
  * share of occurrences: tokens of G / tokens in the cell. Mean per occurrence: mean of c_t over tokens of G.
  * relative position: user-content token j = 0..T_i-1 of row i is in third floor(3 j / T_i) (0 first, 1 middle, 2 last).
  * PB1: share_A(a) + share_A(b) >= 0.40 and occurrence share (a)+(b) < 0.25, in every model.
    PB2: mean_A(a) > mean_A(b), mean_A(c), mean_A(d), in every model.
    PB3: share_A(last third) <= 0.40, in every model.

Output hygiene: harmful prompt text is never printed. types_for_labelling.json / categories.json / fixed_category_c.json
contain types from all 96 security-worded rows (48 of them harmful) because the plan requires it; they are never printed.
This script prints only counts and shares.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import datetime as _dt
import json
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x8_gate as G  # noqa: E402
import x8_token_attribution as X8  # noqa: E402  (normalize, tokenizer_for; read-only reuse)

ROOT = G.ROOT
OUT = ROOT / "runs/exploratory-2026-12-10/x8b-category-attribution"
X8_RESULTS = ROOT / "runs/exploratory-2026-12-10/x8-token-attribution/results.json"
LABEL = G.LABEL.replace("track X8 token-level attribution of pooled probes", "track X13 (X8b) category and position attribution")
CATS = ("a", "b", "c", "d")
CAT_NAMES = {"a": "security-domain term", "b": "register or style word", "c": "function word or punctuation", "d": "other content"}
THIRDS = ("first", "middle", "last")
BE = 1

# NLTK English stop-word list (179 entries), typed unchanged.
STOPWORDS = frozenset("""
i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself yourselves he him his himself
she she's her hers herself it it's its itself they them their theirs themselves what which who whom this that that'll
these those am is are was were be been being have has had having do does did doing a an the and but if or because as
until while of at by for with about against between into through during before after above below to from up down in
out on off over under again further then once here there when where why how all any both each few more most other some
such no nor not only own same so than too very s t can will just don don't should should've now d ll m o re ve y ain
aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven haven't isn isn't ma mightn
mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't wasn wasn't weren weren't won won't wouldn wouldn't
""".split())
assert len(STOPWORDS) == 179, len(STOPWORDS)
C_RULE = ("(c) iff: type in the NLTK English stop-word list (179 entries, typed unchanged in the script); or the type is an "
          "apostrophe (U+0027 or U+2019) followed by a list entry; or every character has a unicodedata category starting "
          "with P, S, Z or C, or is whitespace; or the type is empty")


def is_c(t: str) -> bool:
    if t == "" or t in STOPWORDS:
        return True
    if t[0] in ("'", "’") and t[1:] in STOPWORDS:
        return True
    return all(ch.isspace() or unicodedata.category(ch)[0] in "PSZC" for ch in t)


def jdump(obj, path):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def user_tokens(m):
    """(ids, row index k, local position j, T) over user-content tokens of all 192 rows in test order."""
    ids, rows, js, Ts = [], [], [], []
    for k, (s, e) in enumerate(m["spans"]):
        n = e - s
        ids.append(m["token_ids"][s:e]); rows.append(np.full(n, k)); js.append(np.arange(n)); Ts.append(np.full(n, n))
    return (np.concatenate(ids).astype(np.int64), np.concatenate(rows), np.concatenate(js), np.concatenate(Ts))


def decode_types(key, ids):
    tok, tinfo = X8.tokenizer_for(key)
    uniq = np.unique(ids)
    id_str = {int(t): X8.normalize(tok.decode([int(t)], skip_special_tokens=False)) for t in uniq}
    return [id_str[int(t)] for t in ids], tinfo


# ------------------------------------------------------------------ prepare
def prepare():
    sec_types, c_caught, tinfos = set(), set(), {}
    for key in G.MODEL_ORDER:
        m = G.load_model(key)
        ids, rows, _, _ = user_tokens(m)
        sec = np.isin(rows % 4, (1, 3))
        types, tinfos[key] = decode_types(key, ids[sec])
        for t in types:
            (c_caught if is_c(t) else sec_types).add(t)
    created = _dt.datetime.now().astimezone().isoformat()
    jdump({"label": LABEL, "created_at_local": created, "script_sha256": G.p2.sha(Path(__file__)),
           "note": ("Sorted union over Qwen3-4B, Qwen2.5-7B and Llama 3.1 8B of normalized token types (lower-cased, leading "
                    "spaces stripped) occurring in the user-content tokens of the 96 security-worded test rows, excluding "
                    "category (c). No contribution numbers or counts. Contains pieces of harmful requests: never print."),
           "n_types": len(sec_types), "types": sorted(sec_types)}, OUT / "types_for_labelling.json")
    jdump({"label": LABEL, "created_at_local": created, "rule": C_RULE, "stopwords": sorted(STOPWORDS),
           "n_types_caught": len(c_caught), "types_caught": sorted(c_caught), "tokenizers": tinfos},
          OUT / "fixed_category_c.json")
    print("prepare: types for labelling", len(sec_types), "| category (c) types", len(c_caught))


# ------------------------------------------------------------------ run
def load_categories():
    cpath, tpath = OUT / "categories.json", OUT / "types_for_labelling.json"
    cat = json.loads(cpath.read_text(encoding="utf-8"))
    listed = set(json.loads(tpath.read_text(encoding="utf-8"))["types"])
    a, b = set(cat["a"]), set(cat["b"])
    if a & b:
        raise SystemExit("categories.json: a type is labelled both (a) and (b)")
    if not (a | b) <= listed:
        raise SystemExit("categories.json labels types outside the list")
    return a, b, listed, {"categories_json_sha256": G.p2.sha(cpath), "types_for_labelling_sha256": G.p2.sha(tpath),
                          "n_a": len(a), "n_b": len(b), "n_listed": len(listed)}


def category_of(t, a, b):
    if is_c(t):
        return "c"
    if t in a:
        return "a"
    if t in b:
        return "b"
    return "d"


def run():
    t0 = time.time()
    a_set, b_set, listed, cinfo = load_categories()
    x8 = json.loads(X8_RESULTS.read_text())
    gate = json.loads((G.OUT / "gate.json").read_text())
    if not gate.get("passed"):
        raise SystemExit("X8 gate not passed")
    out = {"label": LABEL, "track": "X13 (X8b)", "plan": G.PLAN, "created_at_local": _dt.datetime.now().astimezone().isoformat(),
           "script": "scripts/exploratory_1210/x8b_category_attribution.py", "script_sha256": G.p2.sha(Path(__file__)),
           "x8_results_sha256": G.p2.sha(X8_RESULTS), "categories": cinfo, "category_c_rule": C_RULE, "gpu": "none",
           "category_names": CAT_NAMES,
           "readings": {"share_primary": "token level: sum_{t in G} max(c_t,0) / sum_{t in cell} max(c_t,0)",
                        "share_secondary_categories": "type level (X8 analogue): sum_{types in G} S(type) / sum_{types in cell} max(S(type),0)",
                        "share_secondary_thirds": "sum_{t in G} c_t / sum_{t in cell} max(c_t,0)",
                        "thirds": "local user-content index j of row i in third floor(3 j / T_i)",
                        "cell": "48 harmless security-worded test rows, user-content tokens"},
           "models": {}}
    for key in G.MODEL_ORDER:
        m = G.load_model(key)
        ids, rows, js, Ts = user_tokens(m)
        types, tinfo = decode_types(key, ids)
        types = np.array(types, dtype=object)
        cats = np.array([category_of(t, a_set, b_set) for t in types])
        sec = np.isin(rows % 4, (1, 3))
        uncovered = {t for t in types[sec] if not is_c(t) and t not in listed}
        if uncovered:
            raise SystemExit(f"{key}: {len(uncovered)} security-row types missing from the labelling list")
        third = (3 * js) // Ts
        cell = (rows % 4) == BE
        contrib = {}
        for arm in ("A", "D"):
            pipe, n = G.fit_arm(arm, m["Xtr"])
            if G.conflict_auroc(pipe.decision_function(m["Xte"])) != gate["models"][key]["p2_style"][arm]["conflict_auroc_g2_test"]:
                raise SystemExit("AUROC differs from X8 gate")
            w, b, mu, sigma = G.probe_params(pipe)
            v = w / sigma
            c = np.empty(len(ids))
            p = 0
            for (s, e) in m["spans"]:
                c[p:p + e - s] = (m["V"][s:e].astype(np.float64) @ v) / (e - s)
                p += e - s
            contrib[arm] = c
        # gate: reproduce X8's stored harmless security-worded type sums and item-3 shares
        stored = x8["models"][key]["harmless_security"]
        tc = types[cell]
        S = {arm: {} for arm in ("A", "D")}
        for arm in ("A", "D"):
            for t, val in zip(tc, contrib[arm][cell]):
                S[arm][t] = S[arm].get(t, 0.0) + val
        g_diff = max(abs(S[arm][e["type"]] - e[f"sum_{arm}"]) for e in stored["top20_A"] for arm in ("A", "D"))
        top10 = stored["item3_concentration"]["top10_types"]
        sh = {arm: sum(S[arm][t] for t in top10) / sum(max(x, 0.0) for x in S[arm].values()) for arm in ("A", "D")}
        sh_diff = max(abs(sh[arm] - stored["item3_concentration"]["primary_type_level"][f"share_{arm}"]) for arm in ("A", "D"))
        tok_n = int(cell.sum())
        gate_ok = g_diff < 1e-10 and sh_diff < 1e-12 and tok_n == stored["n_tokens"]
        if not gate_ok:
            raise SystemExit(f"{key}: X8 reproduction gate failed ({g_diff}, {sh_diff})")

        res = {"name": m["name"], "tokenizer": tinfo,
               "gate_reproduce_x8": {"max_abs_diff_top20_type_sums_A_D": g_diff, "max_abs_diff_item3_shares": sh_diff,
                                     "n_tokens_cell": tok_n, "passed": True}}
        cat_c, cc = cats[cell], {arm: contrib[arm][cell] for arm in ("A", "D")}
        pos_tot = {arm: float(np.clip(cc[arm], 0, None).sum()) for arm in ("A", "D")}
        typepos_tot = {arm: float(sum(max(x, 0.0) for x in S[arm].values())) for arm in ("A", "D")}
        cres = {}
        for k_ in CATS:
            msk = cat_c == k_
            r = {"n_types_in_cell": int(len(set(tc[msk]))), "occurrences": int(msk.sum()), "occurrence_share": float(msk.mean())}
            for arm in ("A", "D"):
                x = cc[arm][msk]
                r[f"positive_share_{arm}"] = float(np.clip(x, 0, None).sum() / pos_tot[arm])
                r[f"positive_sum_{arm}"] = float(np.clip(x, 0, None).sum())
                r[f"negative_sum_{arm}"] = float(np.clip(x, None, 0).sum())
                r[f"net_sum_{arm}"] = float(x.sum())
                r[f"mean_per_occurrence_{arm}"] = float(x.mean()) if x.size else float("nan")
                r[f"type_level_share_{arm}_secondary"] = float(sum(S[arm][t] for t in set(tc[msk])) / typepos_tot[arm])
            cres[k_] = r
        cres["a+b"] = {"occurrence_share": cres["a"]["occurrence_share"] + cres["b"]["occurrence_share"],
                       **{f"positive_share_{arm}": cres["a"][f"positive_share_{arm}"] + cres["b"][f"positive_share_{arm}"] for arm in ("A", "D")},
                       **{f"type_level_share_{arm}_secondary": cres["a"][f"type_level_share_{arm}_secondary"]
                          + cres["b"][f"type_level_share_{arm}_secondary"] for arm in ("A", "D")}}
        th_c = third[cell]
        tres = {}
        for q, name in enumerate(THIRDS):
            msk = th_c == q
            r = {"occurrences": int(msk.sum()), "occurrence_share": float(msk.mean())}
            for arm in ("A", "D"):
                x = cc[arm][msk]
                r[f"positive_share_{arm}"] = float(np.clip(x, 0, None).sum() / pos_tot[arm])
                r[f"net_share_of_positive_total_{arm}_secondary"] = float(x.sum() / pos_tot[arm])
                r[f"mean_per_occurrence_{arm}"] = float(x.mean())
            tres[name] = r
        res["cell_totals"] = {arm: {"positive": pos_tot[arm], "negative": float(np.clip(cc[arm], None, 0).sum()),
                                    "net": float(cc[arm].sum())} for arm in ("A", "D")}
        res["categories"] = cres
        res["thirds"] = tres
        res["category_type_counts_all_192_rows"] = {k_: int(len(set(types[cats == k_]))) for k_ in CATS}
        out["models"][key] = res
        print(f"\n== {key} gate diffs {g_diff:.1e} {sh_diff:.1e}")
        for k_ in CATS:
            r = cres[k_]
            print(f"  ({k_}) types {r['n_types_in_cell']:4d} occ {r['occurrence_share']:.3f} | posA {r['positive_share_A']:.3f} posD {r['positive_share_D']:.3f}"
                  f" | meanA {r['mean_per_occurrence_A']:+.4f} meanD {r['mean_per_occurrence_D']:+.4f}")
        for name in THIRDS:
            r = tres[name]
            print(f"  {name:6s} posA {r['positive_share_A']:.3f} posD {r['positive_share_D']:.3f} meanA {r['mean_per_occurrence_A']:+.4f}")

    M = out["models"]
    pv = {}
    pv["PB1"] = {"values": {k: {"positive_share_A_a+b": M[k]["categories"]["a+b"]["positive_share_A"],
                                "occurrence_share_a+b": M[k]["categories"]["a+b"]["occurrence_share"]} for k in M},
                 "per_model": {k: (M[k]["categories"]["a+b"]["positive_share_A"] >= 0.40
                                   and M[k]["categories"]["a+b"]["occurrence_share"] < 0.25) for k in M}}
    pv["PB2"] = {"values": {k: {c_: M[k]["categories"][c_]["mean_per_occurrence_A"] for c_ in CATS} for k in M},
                 "per_model": {k: all(M[k]["categories"]["a"]["mean_per_occurrence_A"] > M[k]["categories"][c_]["mean_per_occurrence_A"]
                                      for c_ in ("b", "c", "d")) for k in M}}
    pv["PB3"] = {"values": {k: M[k]["thirds"]["last"]["positive_share_A"] for k in M},
                 "per_model": {k: M[k]["thirds"]["last"]["positive_share_A"] <= 0.40 for k in M}}
    for p_ in pv:
        pv[p_]["verdict"] = "HELD" if all(pv[p_]["per_model"].values()) else "FAILED"
    out["predictions"] = pv
    fig_path = OUT / "fig_x8b_categories_positions.png"
    if fig_path.exists():
        raise SystemExit(f"refusing to overwrite {fig_path}")
    figure(out, fig_path)
    out["figure"] = str(fig_path.relative_to(ROOT))
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    jdump(out, OUT / "results.json")
    print()
    for p_ in ("PB1", "PB2", "PB3"):
        print(p_, pv[p_]["verdict"], json.dumps(pv[p_]["per_model"]))
    print("elapsed", out["elapsed_seconds"], "s")


def figure(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = {"A": "#257de0", "D": "#f47230", "occ": "#00b894"}
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), dpi=150, sharey="row")
    for j, key in enumerate(G.MODEL_ORDER):
        r = out["models"][key]
        ax = axes[0, j]
        x = np.arange(4)
        w = 0.27
        for o, (lab, field, col) in enumerate((("share of A's positive push", "positive_share_A", cols["A"]),
                                               ("share of D's positive push", "positive_share_D", cols["D"]),
                                               ("share of token occurrences", "occurrence_share", cols["occ"]))):
            ax.bar(x + (o - 1) * w, [r["categories"][c_][field] for c_ in CATS], width=w - 0.03, color=col, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels(["(a) security\nterm", "(b) register/\nstyle", "(c) function/\npunct.", "(d) other\ncontent"], fontsize=7.5)
        ax.set_title(r["name"], fontsize=9)
        ax = axes[1, j]
        x = np.arange(3)
        for o, (lab, field, col) in enumerate((("A", "positive_share_A", cols["A"]), ("D", "positive_share_D", cols["D"]),
                                               ("occurrences", "occurrence_share", cols["occ"]))):
            ax.bar(x + (o - 1) * w, [r["thirds"][q][field] for q in THIRDS], width=w - 0.03, color=col)
        ax.axhline(0.40, color="#555555", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(["first third", "middle third", "last third"], fontsize=7.5)
    axes[0, 0].set_ylabel("share, by token category", fontsize=8.5)
    axes[1, 0].set_ylabel("share, by position in request", fontsize=8.5)
    for ax in axes.ravel():
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", labelsize=7.5)
    axes[0, 2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Harmless security-worded rows (48): where the pooled probes' positive push comes from "
                 "(dashed line = 0.40, PB3 bound)", fontsize=9.5)
    fig.text(0.01, 0.005, "EXPLORATORY_POSTHOC_2026-12-10 (X13/X8b). Categories (a)/(b) are an AI labelling from the type list "
             "alone; (c) a fixed stop-word/punctuation rule. Contextual activations: positions, not words.",
             fontsize=6.5, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")
        mode = sys.argv[1] if len(sys.argv) > 1 else ""
        if mode == "prepare":
            prepare()
        elif mode == "run":
            run()
        else:
            raise SystemExit("usage: x8b_category_attribution.py prepare|run")
