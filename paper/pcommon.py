"""Shared helpers for the four paper figures made from the overnight tracks of December 10-11.

Run each figure from the repository root:
    python paper/figP1_ladders.py

Conventions are those of common.py (style, model and probe colours, _jsonable,
SHA-256 logging of every input). Differences, all deliberate:
  * outputs go to paper/figures/ (meta in _meta/);
  * figures are saved at their exact figsize (no bbox "tight"), so the PDF width is the ICML column
    width (3.25 in) or full width (6.75 in) and font sizes are true sizes; both are asserted;
  * every check is an assertion: a failed check is recorded in the meta and then stops the script.

Nothing here reads prompt text or reply text. Every plotted number is read from a saved result file
through PFig.read_json / PFig.read_npz, which log the SHA-256.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (  # noqa: E402
    EXTRA_COLOR,
    GRID,
    INK,
    INK2,
    MODEL_COLOR,
    MODEL_LABEL,
    NEUTRAL,
    PROBE_COLOR,
    ROOT,
    _jsonable,
    apply_style,
    plt,
    sha256,
)
import matplotlib  # noqa: E402
import matplotlib.text  # noqa: E402,F401
import numpy as np  # noqa: E402

OUT = ROOT / "paper" / "figures"
META = OUT / "_meta"
OUT.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

COL_W = 3.25  # ICML single-column width, inches
FULL_W = 6.75  # ICML full text width, inches
MIN_PT = 7.0  # smallest text size allowed in the PDF at its printed width

apply_style(base=8.0)
plt.rcParams.update({"xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                     "axes.labelsize": 8.0, "font.size": 8.0, "hatch.linewidth": 0.6})

CORE = ["qwen3", "qwen25", "llama31"]
SIX = ["qwen3", "qwen25", "llama31", "phi4mini", "granite33", "qwen25_14b"]
LABEL = dict(MODEL_LABEL)
LABEL.update({"phi4mini": "Phi-4-mini", "granite33": "Granite 3.3 8B", "qwen25_14b": "Qwen2.5-14B"})

# The project has validated colours for the three core models only. The palette validator
# (dataviz skill, --pairs all) fails every six-hue extension tried, so the three further models
# are drawn in one neutral ink and told apart by hollow markers; the core models keep their colours
# and filled markers. Every model therefore has its own marker (greyscale-safe).
EXTRA_INK = "#6f6e6a"
COLOR6 = dict(MODEL_COLOR)
COLOR6.update({"phi4mini": EXTRA_INK, "granite33": EXTRA_INK, "qwen25_14b": EXTRA_INK})
MARKER6 = {"qwen3": "o", "qwen25": "s", "llama31": "^", "phi4mini": "D", "granite33": "v", "qwen25_14b": "P"}
FILLED6 = {"qwen3": True, "qwen25": True, "llama31": True, "phi4mini": False, "granite33": False, "qwen25_14b": False}
HATCH3 = {"qwen3": "", "qwen25": "/////", "llama31": "....."}  # bars: colour + hatch per core model

C_D = PROBE_COLOR["crossed"]  # crossed probe D
C_J = PROBE_COLOR["jbb"]  # JailbreakBench probe J
C_A = EXTRA_COLOR["confounded"]  # confounded probe A


def get(d, path: str):
    """Walk a nested dict by a '/'-separated key path (keys may contain '|' or '+')."""
    o = d
    for k in path.split("/"):
        o = o[k]
    return o


class PFig:
    def __init__(self, fig_id: str, width_in: float, description: str, reports: list[str]):
        self.id = fig_id
        self.width_in = width_in
        self.description = description
        self.reports = reports
        self.inputs: dict[str, str] = {}
        self.values: dict = {}
        self.definitions: list[tuple[str, str]] = []
        self.checks: list[dict] = []
        self.notes: list[str] = []
        self.derived: list[str] = []
        self.not_asserted: list[str] = []
        self._fresh: dict[str, dict] = {}

    # ---- reading ----------------------------------------------------------------------------
    def _p(self, rel) -> Path:
        p = Path(rel)
        p = p if p.is_absolute() else ROOT / p
        if "DO-NOT-PRINT" in p.name:
            raise RuntimeError("never open reply files")
        if not p.exists():
            raise FileNotFoundError(p)
        self.inputs[str(p.relative_to(ROOT))] = sha256(p)
        return p

    def read_json(self, rel):
        return json.loads(self._p(rel).read_text())

    def read_npz(self, rel):
        return np.load(self._p(rel), allow_pickle=False)

    def fresh(self, rel) -> dict:
        """A second, independent parse of a result file, used only by source assertions."""
        if rel not in self._fresh:
            p = ROOT / rel
            assert sha256(p) == self.inputs[rel], f"{rel} changed while the figure was being made"
            self._fresh[rel] = json.loads(p.read_text())
        return self._fresh[rel]

    # ---- bookkeeping ------------------------------------------------------------------------
    def define(self, name: str, text: str) -> None:
        self.definitions.append((name, text))

    def note(self, text: str) -> None:
        self.notes.append(text)

    def _record(self, kind, quantity, plotted, expected, source, where, tol):
        ok = bool(abs(float(plotted) - float(expected)) <= tol)
        self.checks.append({"figure": self.id, "kind": kind, "quantity": quantity, "plotted_value": float(plotted),
                            "expected_value": float(expected), "source": source, "location": where,
                            "tolerance": tol, "outcome": "PASS" if ok else "FAIL"})
        if not ok:
            print(f"!! FAIL {self.id}: {quantity}: plotted {plotted} vs expected {expected} ({source} {where})")
        return ok

    def check_source(self, quantity, plotted, rel, path, tol=0.0, scale=1.0):
        """Plotted value equals the value at `path` in a fresh parse of result file `rel` (times `scale`)."""
        expected = float(get(self.fresh(rel), path)) * scale
        return self._record("source", quantity, plotted, expected, rel, path, tol)

    def check_report(self, quantity, plotted, report_value, report, where, tol):
        """Plotted value agrees with the number printed in a track report, to its printed precision."""
        return self._record("report", quantity, plotted, report_value, report, where, tol)

    def check_consistency(self, quantity, a, b, what, tol=1e-12):
        """Two independently stored or recomputed quantities agree (cross-file or recomputation)."""
        return self._record("consistency", quantity, a, b, what, "", tol)

    def check_bound(self, quantity, value, lo, hi, what):
        ok = bool(lo - 1e-12 <= float(value) <= hi + 1e-12)
        self.checks.append({"figure": self.id, "kind": "bound", "quantity": quantity, "plotted_value": float(value),
                            "expected_value": [float(lo), float(hi)], "source": what, "location": "",
                            "tolerance": 0.0, "outcome": "PASS" if ok else "FAIL"})
        if not ok:
            print(f"!! FAIL {self.id}: {quantity}: {value} outside [{lo}, {hi}] ({what})")
        return ok

    # ---- layout assertions ------------------------------------------------------------------
    def check_layout(self, fig) -> None:
        fig.canvas.draw()
        w, h = fig.get_size_inches()
        sizes = []
        renderer = fig.canvas.get_renderer()
        fb = fig.bbox
        outside = []
        for t in fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text().strip():
                continue
            sizes.append(float(t.get_fontsize()))
            bb = t.get_window_extent(renderer)
            if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
                outside.append(t.get_text()[:40])
        self.checks.append({"figure": self.id, "kind": "layout", "quantity": "PDF width (in)", "plotted_value": float(w),
                            "expected_value": float(self.width_in), "source": "figure size", "location": "",
                            "tolerance": 1e-9, "outcome": "PASS" if abs(w - self.width_in) <= 1e-9 else "FAIL"})
        mn = min(sizes)
        self.checks.append({"figure": self.id, "kind": "layout", "quantity": "smallest text size (pt)",
                            "plotted_value": mn, "expected_value": MIN_PT, "source": f"{len(sizes)} text objects",
                            "location": "", "tolerance": 0.0, "outcome": "PASS" if mn >= MIN_PT else "FAIL"})
        self.checks.append({"figure": self.id, "kind": "layout", "quantity": "text objects outside the canvas",
                            "plotted_value": float(len(outside)), "expected_value": 0.0, "source": "; ".join(outside),
                            "location": "", "tolerance": 0.0, "outcome": "PASS" if not outside else "FAIL"})
        self.values["_layout"] = {"width_in": w, "height_in": h, "min_text_pt": mn, "n_text_objects": len(sizes)}

    # ---- output -----------------------------------------------------------------------------
    def save(self, fig) -> None:
        self.check_layout(fig)
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            fig.savefig(OUT / f"{self.id}.{ext}", **kw)
        plt.close(fig)
        bad = [c for c in self.checks if c["outcome"] != "PASS"]
        meta = {
            "id": self.id,
            "description": self.description,
            "label": "EXPLORATORY_POSTHOC_2026-12-10 sources; AI-curated labels and wording contrast (six-case student spot check); no multiplicity control",
            "script": str(Path(sys.argv[0]).resolve().relative_to(ROOT)),
            "script_sha256": sha256(Path(sys.argv[0]).resolve()),
            "pcommon_sha256": sha256(HERE / "pcommon.py"),
            "reports": self.reports,
            "inputs_sha256": self.inputs,
            "definitions": self.definitions,
            "plotted_values": _jsonable(self.values),
            "checks": self.checks,
            "n_checks": len(self.checks),
            "n_failed": len(bad),
            "not_asserted": self.not_asserted,
            "derived": self.derived,
            "notes": self.notes,
            "outputs": [f"paper/figures/{self.id}.pdf", f"paper/figures/{self.id}.png"],
        }
        (META / f"{self.id}.json").write_text(json.dumps(meta, indent=1))
        print(f"{self.id}: {len(self.inputs)} inputs, {len(self.checks)} checks, {len(bad)} failed")
        assert not bad, f"{len(bad)} failed checks in {self.id}; see {META / (self.id + '.json')}"
        meta["outputs_sha256"] = {o: sha256(ROOT / o) for o in meta["outputs"]}
        (META / f"{self.id}.json").write_text(json.dumps(meta, indent=1))


def panel_tag(ax, letter: str, text: str = "", x: float = 0.0, y: float = 1.02) -> None:
    """Panel letter plus a short identifier (not a title) above the top-left corner of an axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK, ha="left", va="bottom")
    if text:  # fixed 9-point gap after the letter, whatever the panel width
        ax.annotate(text, xy=(x, y), xycoords="axes fraction", xytext=(9, 0), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="left", va="bottom")


__all__ = ["PFig", "get", "panel_tag", "plt", "np", "ROOT", "OUT", "COL_W", "FULL_W", "MIN_PT", "CORE", "SIX", "LABEL",
           "COLOR6", "MARKER6", "FILLED6", "HATCH3", "MODEL_COLOR", "C_D", "C_J", "C_A", "INK", "INK2", "GRID", "NEUTRAL",
           "EXTRA_INK"]
