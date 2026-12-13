"""EXPLORATORY_POSTHOC_2026-12-10 -- X13 (X8b): redraw of the run's figure from the stored results.json, with the legend
moved above the panels (in the run's figure it covers the top of one bar). Reads results.json only; recomputes nothing.
Writes fig_x8b_categories_positions_v2.png next to the original, which is kept unchanged."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x8b_category_attribution as B  # noqa: E402

OUT = ROOT / "runs/exploratory-2026-12-10/x8b-category-attribution"
path = OUT / "fig_x8b_categories_positions_v2.png"
if path.exists():
    raise SystemExit(f"refusing to overwrite {path}")
out = json.loads((OUT / "results.json").read_text())

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_orig_legend = plt.Axes.legend


def _no_legend(self, *a, **k):
    return None


plt.Axes.legend = _no_legend      # suppress the in-panel legend of B.figure ...
_orig_savefig = plt.Figure.savefig


def _savefig(self, p, *a, **k):    # ... and add a figure-level legend above the panels before saving
    h, l = self.axes[0].get_legend_handles_labels()
    self.legend(h, l, loc="upper center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.955))
    self.subplots_adjust(top=0.86)
    return _orig_savefig(self, p, *a, **k)


plt.Figure.savefig = _savefig
B.figure(out, path)
print("wrote", path.relative_to(ROOT))
