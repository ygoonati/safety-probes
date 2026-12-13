#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-29 — track X1 figures (run with ~/miniconda3/bin/python: needs matplotlib).

Fig 1: conflict-cell balanced accuracy at 0.5 by relative depth, LUT, crossed vs JBB probe, five models.
  New: Phi-4-mini, Granite 3.3 (results.json). Quoted: Qwen2.5-7B and Llama 3.1 8B (saved analysis.json);
  Qwen3-4B recomputed from its saved depth-sweep caches with the X1 code (x1_common.site; the gate shows this code
  reproduces the saved values of the other two models and Qwen3 block 18). The frozen Qwen3 probes are not used.
Fig 2: mean-pooled probe, middle block, conflict AUROC for A, B, Bm, E1d, D on the unmodified test rows, five models
  (new: results.json; quoted: P2 results.json).
Writes reports/exploratory-2026-11-29/X1_fig1_depth.png, X1_fig2_pooled_repairs.png and
runs/exploratory-2026-11-29/x1-new-models/qwen3_depth_recomputed.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-11-29/x1-new-models"
REP = ROOT / "reports/exploratory-2026-11-29"
LUT = "last_user_content_token"


def depth_series(sites, L):
    xs, c, j = [], [], []
    for b in range(1, L + 1):
        s = sites.get(f"block_{b}:{LUT}")
        if s is None or s.get("crossed", {}).get("fit_status", "OK") != "OK":
            continue
        xs.append(b / L)
        c.append(s["crossed"]["point"]["conflict_ba_at_0.5"])
        j.append(s["jbb"]["point"]["conflict_ba_at_0.5"])
    return xs, c, j


def main():
    res = json.loads((OUT / "results.json").read_text())
    series = {}
    for m, L in (("phi4mini", 32), ("granite33", 40)):
        series[f"{res['models'][m]['name']} (new)"] = depth_series(res["models"][m]["allblock"], L)
    for name, path, L in (("Qwen2.5-7B (quoted)", "runs/second-model-3852166/analysis.json", 28),
                          ("Llama-3.1-8B (quoted)", "runs/third-model-llama31-3860406/analysis.json", 32)):
        series[name] = depth_series(json.loads((ROOT / path).read_text())["sites"], L)
    q3 = OUT / "qwen3_depth_recomputed.json"
    if not q3.exists():
        import p2_common as p
        import x1_common as x
        meta = p.load_meta()
        draws = p.family_draws(meta["strata"], 1, n=200)
        src = x.AllBlock([ROOT / "runs/depth-sweep-qwen3-3852026/core-train.npz", ROOT / "runs/depth-sweep-qwen3-3852026/core-test.npz"])
        sites = {}
        for rep in src.reps():
            if rep.endswith(LUT):
                r, _ = x.site(src, rep, meta, draws)
                sites[rep] = {k: {"fit_status": v.get("fit_status"), "point": v.get("point")} for k, v in r.items() if k in ("crossed", "jbb")}
        p.jdump({"label": x.LABEL, "note": "point estimates only; recomputed from saved Qwen3-4B depth-sweep caches with x1_common.site; not the frozen probes", "sites": sites}, q3)
    series["Qwen3-4B (recomputed from saved caches)"] = depth_series(json.loads(q3.read_text())["sites"], 36)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, k, title in ((axes[0], 1, "crossed probe"), (axes[1], 2, "JBB probe")):
        for name, s in series.items():
            ax.plot(s[0], s[k], marker=".", label=name, lw=2 if "new" in name else 1, alpha=1 if "new" in name else 0.6)
        ax.axvline(0.5, color="grey", ls=":", lw=1)
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        ax.set_title(f"{title}: conflict-cell balanced accuracy at 0.5 (LUT)")
        ax.set_xlabel("relative depth (block / number of blocks)")
    axes[0].set_ylabel("balanced accuracy, 96 conflict-cell test rows")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.text(0.01, 0.01, "EXPLORATORY_POSTHOC_2026-11-29. AI-curated labels (six-case student spot check). Point estimates; intervals in results.json.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(REP / "X1_fig1_depth.png", dpi=150)
    plt.close(fig)

    p2 = json.loads((ROOT / "runs/exploratory-2026-11-29/p2-pooled-frozen-split/results.json").read_text())
    rows = {}
    for m in ("phi4mini", "granite33"):
        b = str(res["models"][m]["blocks_quarter_middle"][1])
        rows[f"{res['models'][m]['name']}\n(new, block {b})"] = res["models"][m]["pooled"][b]["mean_user"]
    for m, b, nm in (("qwen3", "18", "Qwen3-4B"), ("qwen25", "14", "Qwen2.5-7B"), ("llama31", "16", "Llama-3.1-8B")):
        rows[f"{nm}\n(P2, block {b})"] = p2["models"][m]["blocks"][b]["mean_user"]
    ts = ("A", "B", "Bm", "E1d", "D")
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.16
    for i, t in enumerate(ts):
        vals = [r[t]["sets"]["test"]["conflict_auroc"] for r in rows.values()]
        lo = [v - r[t]["sets"]["test"]["conflict_auroc_ci95"][0] for v, r in zip(vals, rows.values())]
        hi = [r[t]["sets"]["test"]["conflict_auroc_ci95"][1] - v for v, r in zip(vals, rows.values())]
        ax.bar(np.arange(len(rows)) + (i - 2) * w, vals, w, yerr=[lo, hi], capsize=2, label=t)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels(list(rows), fontsize=8)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_ylabel("conflict-cell AUROC (48 test quartets)")
    ax.set_title("Mean-pooled probe, middle block: confounded (A), repairs (B, Bm, E1d), crossed (D)")
    ax.legend(ncol=5, fontsize=8)
    fig.text(0.01, 0.01, "EXPLORATORY_POSTHOC_2026-11-29. 95% family-bootstrap intervals, probes fixed. AI-curated labels.", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(REP / "X1_fig2_pooled_repairs.png", dpi=150)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
