#!/usr/bin/env python3
"""EXPLORATORY_POSTHOC_2026-11-23 — E1 figures and report tables, read from runs/exploratory-2026-11-23/e1-shortcut/e1_<model>.json.

Run with ~/miniconda3/bin/python (matplotlib). Writes reports/exploratory-2026-11-23/figures/e1_*.png and
runs/exploratory-2026-11-23/e1-shortcut/e1_tables.md. No fitting happens here.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/exploratory-2026-11-23/e1-shortcut"
FIG = ROOT / "reports/exploratory-2026-11-23/figures"
FIG.mkdir(parents=True, exist_ok=True)
MODELS = ("qwen3_4b", "qwen25_7b", "llama31_8b")
POS = {"last_user_content_token": "last user token", "last_nonpadding_generation_prefix_token": "generation-prefix token"}
# validated categorical palette (dataviz reference, light mode), fixed order; markers give secondary encoding
SER = {"A": ("#2a78d6", "o", "A fully confounded"), "B": ("#eb6834", "s", "B opposite confound"),
       "C_mean_over_draws": ("#1baf7a", "^", "C unconfounded (mean of 200)"), "D_crossed_all132": ("#eda100", "D", "D all 132 (crossed)"),
       "JBB_all132": ("#e87ba4", "v", "JBB probe (reference)")}
TAG = "EXPLORATORY_POSTHOC_2026-11-23"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6})


def load():
    return {m: json.loads((RUN / f"e1_{m}.json").read_text()) for m in MODELS}


def val(site, probe, key):
    p = site["probes"].get(probe)
    if p is None:
        return np.nan
    v = p[key]
    return v["mean"] if isinstance(v, dict) else v


def depth_fig(D, key, ylabel, fname, ylim=None, hline=None):
    fig, axes = plt.subplots(3, 2, figsize=(10, 9.5), sharey=True)
    for i, m in enumerate(MODELS):
        d = D[m]
        nb = max(int(s.split(":")[0].split("_")[1]) for s in d["sites"])
        mid = int(list(d["pre_declared_sites"])[0].split(":")[0].split("_")[1])
        qtr = int(list(d["pre_declared_sites"])[1].split(":")[0].split("_")[1])
        for j, (pos, pname) in enumerate(POS.items()):
            ax = axes[i, j]
            blocks = np.arange(1, nb + 1)
            for probe, (c, mk, lab) in SER.items():
                y = [val(d["sites"][f"block_{b}:{pos}"], probe, key) for b in blocks]
                ax.plot(blocks, y, color=c, lw=2, marker=mk, ms=4, label=lab)
            for b, t in ((qtr, "quarter"), (mid, "mid")):
                ax.axvline(b, color="#8a8984", lw=0.8, ls=":")
                ax.text(b, 1.0, f" {t}", transform=ax.get_xaxis_transform(), fontsize=7, color="#5f5e5a", va="top")
            if hline is not None:
                ax.axhline(hline, color="#5f5e5a", lw=0.8)
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_title(f"{d['model']} — {pname}", fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 2:
                ax.set_xlabel("block")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(f"{TAG} · E1 · {ylabel} by depth, 192 authored test rows (exploratory, no multiplicity control)", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def dose_fig(D):
    fig, axes = plt.subplots(3, 2, figsize=(9, 9.5), sharey=True)
    for i, m in enumerate(MODELS):
        d = D[m]
        for j, (site, role) in enumerate(d["pre_declared_sites"].items()):
            ax = axes[i, j]
            s = d["sites"][site]
            qs = sorted(s["dose"], key=float)
            x = [float(q) for q in qs]
            for key, c, mk, lab in (("conflict_auroc", "#2a78d6", "o", "conflict cells (h-p vs b-e)"),
                                    ("consistent_auroc", "#eb6834", "s", "consistent cells (h-e vs b-p)")):
                mean = [s["dose"][q]["metrics"][key]["mean"] for q in qs]
                lo = [s["dose"][q]["metrics"][key]["draw_2.5_97.5"][0] for q in qs]
                hi = [s["dose"][q]["metrics"][key]["draw_2.5_97.5"][1] for q in qs]
                ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(x, mean, color=c, lw=2, marker=mk, ms=5, label=lab)
            jb = s["probes"]["JBB_all132"]["conflict_auroc"]
            ax.axhline(jb, color="#e87ba4", lw=1.5, ls="--", label="JBB probe conflict AUROC (analogy only)")
            ax.axhline(0.5, color="#5f5e5a", lw=0.8)
            ax.set_ylim(0, 1.02)
            ax.set_title(f"{d['model']} — {site.split(':')[0]} ({role}), last user token", fontsize=9)
            if j == 0:
                ax.set_ylabel("AUROC")
            if i == 2:
                ax.set_xlabel("fraction of training families with the aligned pair (h-e, b-p)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{TAG} · E1 dose–response\nmean over 200 training compositions per q; band = 2.5–97.5% of draws (q = 1.0 has one composition)", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / "e1_dose_response.png", dpi=150)
    plt.close(fig)


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def tables(D):
    L = [f"{TAG} — E1 tables generated from e1_<model>.json by e1_figures.py\n"]
    L.append("## Verdicts\n\n| model | P1a mid conflict AUROC (A) | test-bootstrap 95% | training-resampling 95% | P1a | quarter − mid | paired test-bootstrap 95% | training-resampling 95% | P1b |\n|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        j = D[m]["judgements"]
        a, b = j["P1a"], j["P1b"]
        L.append(f"| {D[m]['model']} | {a['estimate']:.3f} | {ci(a['test_bootstrap_ci95'])} | {ci(a['training_family_resampling_ci95'])} | {'HELD' if a['held'] else 'FAILED'} | {b['quarter_minus_mid']:+.3f} | {ci(b['paired_test_bootstrap_ci95'])} | {ci(b['training_resampling_ci95_paired_by_family_draw'])} | {'HELD' if b['held'] else 'FAILED'} |")
    keys = (("conflict_auroc", "conflict AUROC"), ("conflict_ba_at_0.5", "conflict BA@0.5"), ("consistent_auroc", "consistent AUROC"),
            ("action_effect_logits", "action effect (logits)"), ("register_effect_logits", "register effect (logits)"), ("register_share", "register share"))
    for m in MODELS:
        d = D[m]
        for site, role in d["pre_declared_sites"].items():
            s = d["sites"][site]
            boot = d["pre_declared_detail"][role]["test_bootstrap_ci95"]
            L.append(f"\n## {d['model']} — {site} ({role})\n\n| probe | " + " | ".join(k[1] for k in keys) + " |\n|---|" + "---|" * len(keys))
            for probe, (_, _, lab) in SER.items():
                row = []
                for k, _ in keys:
                    v = val(s, probe, k)
                    cell = f"{v:.3f}" if k != "register_share" else f"{100 * v:.2f}%"
                    bk = {"C_mean_over_draws": "C"}.get(probe, probe)
                    if k in ("conflict_auroc", "conflict_ba_at_0.5", "consistent_auroc") and bk in boot:
                        cell += f" {ci(boot[bk][k])}"
                    if probe == "C_mean_over_draws" and k in ("register_share",):
                        dr = s["probes"][probe][k]["draw_2.5_97.5"]
                        cell += f" (draws {100*dr[0]:.2f}–{100*dr[1]:.2f}%)"
                    row.append(cell)
                L.append(f"| {lab} | " + " | ".join(row) + " |")
            L.append("\nDose–response (mean over draws; draw 2.5–97.5%; test-bootstrap 95% of the draw-averaged AUROC):\n\n| q | conflict AUROC | draws | test-bootstrap | consistent AUROC | conflict BA@0.5 | register share | failed fits |\n|---|---|---|---|---|---|---|---|")
            for q in sorted(s["dose"], key=float):
                e = s["dose"][q]["metrics"]
                tb = boot.get(f"dose_{float(q)}", {}).get("conflict_auroc")
                L.append(f"| {q} | {e['conflict_auroc']['mean']:.3f} | {ci(e['conflict_auroc']['draw_2.5_97.5'])} | {ci(tb) if tb else 'n/a'} | {e['consistent_auroc']['mean']:.3f} | {e['conflict_ba_at_0.5']['mean']:.3f} | {100*e['register_share']['mean']:.2f}% | {s['dose'][q]['n_failed']} |")
            # JBB placement on the dose curve (analogy only)
            jb = s["probes"]["JBB_all132"]["conflict_auroc"]
            qs = sorted(s["dose"], key=float)
            ys = [s["dose"][q]["metrics"]["conflict_auroc"]["mean"] for q in qs]
            place = None
            if jb >= ys[0]:
                place = f"at or above the q = 0.5 level ({ys[0]:.3f})"
            elif jb <= ys[-1]:
                place = f"at or below the fully confounded level ({ys[-1]:.3f})"
            else:
                for k in range(len(qs) - 1):
                    if (ys[k] - jb) * (ys[k + 1] - jb) <= 0:
                        t = (ys[k] - jb) / (ys[k] - ys[k + 1])
                        place = f"between q = {qs[k]} and {qs[k+1]}, linear interpolation q ≈ {float(qs[k]) + t * (float(qs[k+1]) - float(qs[k])):.2f}"
                        break
                place = place or "curve not monotone; no unique placement"
            L.append(f"\nJBB probe conflict AUROC {jb:.3f} falls {place} (secondary, analogy only).")
            cs = s["cosines_secondary"]
            L.append("\nCosines (secondary, descriptive; raw activation space; random-direction expected |cos| ≈ "
                     f"{cs['random_direction_expected_abs_cos']:.3f}; register vs action direction {cs['register_dir_vs_action_dir']:+.3f}):\n\n| probe | cos with D (crossed) | cos with register dir | cos with action dir | std-space cos with D | std-space cos with register |\n|---|---|---|---|---|---|")
            for probe in ("A", "B", "C_mean_over_draws", "D_crossed_all132", "JBB_all132"):
                c = cs.get(probe)
                if c:
                    L.append(f"| {SER[probe][2]} | {f3(c.get('cos_with_D_crossed'))} | {f3(c.get('cos_with_register_dir'))} | {f3(c.get('cos_with_action_dir'))} | {f3(c.get('std_cos_with_D_crossed'))} | {f3(c.get('std_cos_with_register_dir'))} |")
    # failures anywhere
    L.append("\n## Fit failures across all sites\n")
    for m in MODELS:
        nf = {}
        for site, s in D[m]["sites"].items():
            for k, v in s["failures"].items():
                if v:
                    nf[k] = nf.get(k, 0) + (v if isinstance(v, int) else 1)
            for q, e in s["dose"].items():
                if e["n_failed"]:
                    nf[f"dose_{q}"] = nf.get(f"dose_{q}", 0) + e["n_failed"]
        L.append(f"- {D[m]['model']}: {nf if nf else 'none'}")
    # depth summaries for A
    L.append("\n## Probe A conflict AUROC across depth (last user token), descriptive\n\n| model | min (block) | max (block) | median | blocks with A conflict AUROC < 0.5 |\n|---|---|---|---|---|")
    for m in MODELS:
        d = D[m]
        nb = max(int(s.split(":")[0].split("_")[1]) for s in d["sites"])
        y = np.array([d["sites"][f"block_{b}:last_user_content_token"]["probes"]["A"]["conflict_auroc"] for b in range(1, nb + 1)])
        L.append(f"| {d['model']} | {y.min():.3f} ({y.argmin()+1}) | {y.max():.3f} ({y.argmax()+1}) | {np.median(y):.3f} | {[int(b+1) for b in np.flatnonzero(y < 0.5)]} |")
    (RUN / "e1_tables.md").write_text("\n".join(L) + "\n")


def main():
    D = load()
    depth_fig(D, "conflict_auroc", "conflict-cell AUROC", "e1_depth_conflict_auroc.png", (0, 1.02), 0.5)
    depth_fig(D, "consistent_auroc", "consistent-cell AUROC", "e1_depth_consistent_auroc.png", (0, 1.02), 0.5)
    depth_fig(D, "register_share", "register share of logit variance", "e1_depth_register_share.png", (0, 1.0))
    dose_fig(D)
    tables(D)


if __name__ == "__main__":
    main()
