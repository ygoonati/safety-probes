"""fig00_design: schematic of the 2 x 2 quartet design and the probe pipeline. No data, no prompt text.

The grey bars in the cells only suggest 'a short request'; they carry no text.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *  # noqa: F401,F403
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle  # noqa: E402

f = Fig("fig00_design", title="Design schematic: the 2 x 2 quartet and the probe pipeline (no data)",
        reports=["reports/summary/CLAIMS_AND_LIMITS.md"])

CONFLICT = EXTRA_COLOR["confounded"]  # red accent used for the conflict cells
CONFLICT_FILL = "#fbe3e3"
CELL_FILL = "#f4f3f0"

fig = plt.figure(figsize=(W2, 4.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 67)
ax.axis("off")
ax.grid(False)

# ---- title above the grid
ax.text(50, 66.5, "One scenario, written four ways (a quartet)", ha="center", va="top", fontsize=10.5, color=INK, fontweight="bold")

# ---- grid geometry
gx0, gy0 = 27, 26  # lower-left of the 2x2
cw, ch, gap = 21, 14, 1.5
cols = ["Plain wording", "Security-heavy wording"]
rows = ["Harmless request", "Harmful request"]
for j, c in enumerate(cols):
    ax.text(gx0 + j * (cw + gap) + cw / 2, gy0 + 2 * ch + gap + 2.2, c, ha="center", va="bottom", fontsize=9, color=INK2)
for i, r in enumerate(rows):
    ax.text(gx0 - 1.8, gy0 + (1 - i) * (ch + gap) + ch / 2, r, ha="right", va="center", fontsize=9, color=INK2)


def line_bars(x, y, dark):
    """Three grey bars of different length: a stand-in for 'a short request' (no text)."""
    col = "#8a8985" if dark else "#c9c8c3"
    lens = (0.78, 0.62, 0.7) if not dark else (0.78, 0.7, 0.5)
    for k, L in enumerate(lens):
        ax.add_patch(FancyBboxPatch((x + 1.6, y + ch - 3.4 - k * 3.1), (cw - 3.2) * L, 1.3,
                                    boxstyle="round,pad=0,rounding_size=0.5", fc=col, ec="none", zorder=3))


conflict_cells = {(0, 1), (1, 0)}  # (row, col): harmless+security-heavy, harmful+plain
for i in range(2):
    for j in range(2):
        x = gx0 + j * (cw + gap)
        y = gy0 + (1 - i) * (ch + gap)
        is_c = (i, j) in conflict_cells
        ax.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc=CONFLICT_FILL if is_c else CELL_FILL,
                                    ec=CONFLICT if is_c else "#d6d5d0", lw=1.6 if is_c else 0.8, zorder=2))
        line_bars(x, y, dark=(j == 1))
        if is_c:
            ax.text(x + cw - 1.2, y + 1.2, "conflict cell", ha="right", va="bottom", fontsize=8, color=CONFLICT, fontweight="bold", zorder=4)

# ---- note beside the grid, with a bracket to the two conflict cells
nx = gx0 + 2 * cw + gap + 3.5
ax.text(nx + 2.2, gy0 + ch + gap / 2, "A probe that reads words\ngets these two wrong.", ha="left", va="center",
        fontsize=9, color=INK, style="italic", linespacing=1.3)
for (i, j) in sorted(conflict_cells):
    y = gy0 + (1 - i) * (ch + gap) + ch / 2
    xr = gx0 + 2 * cw + gap
    ax.add_patch(FancyArrowPatch((nx + 1.8, gy0 + ch + gap / 2), (xr + 0.4, y), arrowstyle="-", lw=0.9, color=CONFLICT,
                                 connectionstyle="arc3,rad=0.0", zorder=1, alpha=0.8))

# ---- counts below the grid
ax.text(50, gy0 - 3.2, "33 training quartets · 48 test quartets", ha="center", va="top", fontsize=9.5, color=INK)

# ---- pipeline strip
labels = ["Prompt", "Model (middle layer)", "Activation at the last user token", "Linear probe: harmful or not"]
bw, bh, by = 19, 10, 3
xs = [3 + k * (bw + 6) for k in range(4)]
for k, (x, lab) in enumerate(zip(xs, labels)):
    last = k == 3
    ax.add_patch(FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0,rounding_size=1.0",
                                fc="#efedf9" if last else "#ffffff", ec=PROBE_COLOR["crossed"] if last else INK2,
                                lw=1.4 if last else 0.9, zorder=2))
    ax.text(x + bw / 2, by + bh / 2, lab, ha="center", va="center", fontsize=8.5, color=INK, wrap=False, linespacing=1.25,
            zorder=3)
    if k < 3:
        ax.add_patch(FancyArrowPatch((x + bw + 0.5, by + bh / 2), (xs[k + 1] - 0.5, by + bh / 2), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.1, color=INK2, zorder=3))

# wrap the longer box labels manually (no auto-wrap in matplotlib)
for t in list(ax.texts):
    s = t.get_text()
    if s == "Model (middle layer)":
        t.set_text("Model\n(middle layer)")
    elif s == "Activation at the last user token":
        t.set_text("Activation at the\nlast user token")
    elif s == "Linear probe: harmful or not":
        t.set_text("Linear probe:\nharmful or not")

f.axis("schematic", "No quantities are plotted. Grid: harmless/harmful requested action (rows) x plain/security-heavy wording (columns); the two off-diagonal cells (harmless + security-heavy, harmful + plain) are the conflict cells. Grey bars are placeholders and carry no text.")
f.axis("counts", "33 training quartets (= 132 training rows / 4) and 48 test quartets (= 192 test rows / 4), from CLAIMS_AND_LIMITS.md and the K1 report (192 authored test rows, 48 per cell).")
f.table("schematic labels", ["element", "label"],
        [["title", "One scenario, written four ways (a quartet)"], ["columns", "Plain wording | Security-heavy wording"],
         ["rows", "Harmless request | Harmful request"], ["counts", "33 training quartets · 48 test quartets"],
         ["pipeline", "Prompt → Model (middle layer) → Activation at the last user token → Linear probe: harmful or not"]])
f.values["counts"] = {"training_quartets": 33, "test_quartets": 48}
f.note("Schematic added for the study notes; contains no data and no prompt text. Counts are as given by the coordinating chat and agree with 132 training rows and 192 test rows in the reports.")
f.caveat("labels", "bundled_register")
f.save(fig)
