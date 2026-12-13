"""Shared style, colors, file reading with SHA-256 logging, and per-figure bookkeeping.

Run every figure script from the repository root:  python paper/figNN_*.py
Nothing here reads prompt text or reply text. Every plotted number must come from a saved
result file read through ``Fig.read_json`` / ``Fig.read_npz`` (which log the SHA-256).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
META = OUT / "_meta"
OUT.mkdir(parents=True, exist_ok=True)
META.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------
# Colors. One hue per MODEL (validated all-pairs, light surface); one hue per PROBE.
# Where both vary in one plot, color = probe and the model is a panel or a labeled group.
# ----------------------------------------------------------------------------------------
MODELS = ["qwen3", "qwen25", "llama31"]
MODEL_LABEL = {"qwen3": "Qwen3-4B", "qwen25": "Qwen2.5-7B", "llama31": "Llama 3.1 8B"}
MODEL_COLOR = {"qwen3": "#2a78d6", "qwen25": "#eb6834", "llama31": "#1baf7a"}
MODEL_BLOCKS = {  # (mid block, quarter block, n blocks)
    "qwen3": (18, 9, 36),
    "qwen25": (14, 7, 28),
    "llama31": (16, 8, 32),
}
PROBE_LABEL = {"crossed": "Crossed probe", "jbb": "JBB probe"}
PROBE_COLOR = {"crossed": "#6250d6", "jbb": "#c98500"}
# Probes that exist only in some figures (E1): keep distinct from the two above.
EXTRA_COLOR = {"confounded": "#e34948", "unconfounded": "#6250d6"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#ffffff"
NEUTRAL = "#8a8985"  # reference lines, chance, bounds

W1 = 3.4  # single-column paper width, inches
W2 = 7.0  # double-column / slide-friendly width, inches


def apply_style(base: float = 8.0) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": base,
            "xtick.labelsize": base - 0.5,
            "ytick.labelsize": base - 0.5,
            "legend.fontsize": base - 0.5,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": INK2,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "lines.linewidth": 1.4,
            "lines.markersize": 4.5,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.borderaxespad": 0.2,
        }
    )


apply_style()


def panel_letter(ax, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom", ha="right")


def mark_sites(ax, quarter: bool = True, label: bool = False, ymax_frac: float = 1.0) -> None:
    """Vertical dotted lines at the pre-declared sites, relative depth 0.5 (mid) and 0.25 (quarter)."""
    ax.axvline(0.5, color=NEUTRAL, lw=0.8, ls=(0, (1, 2)), zorder=0)
    if quarter:
        ax.axvline(0.25, color=NEUTRAL, lw=0.8, ls=(0, (1, 2)), zorder=0)
    if label:
        ymin, ymax = ax.get_ylim()
        ax.text(0.5, ymax, " mid", color=INK2, fontsize=6.5, va="top", ha="left")
        if quarter:
            ax.text(0.25, ymax, " quarter", color=INK2, fontsize=6.5, va="top", ha="left")


def bar_ends_ok(*_a, **_k):  # placeholder to keep imports stable
    return None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------
# Caveats from reports/summary/CLAIMS_AND_LIMITS.md, by key, so SOURCES.md is consistent.
# ----------------------------------------------------------------------------------------
CAVEATS = {
    "labels": "Labels are AI-curated with a six-case student spot check; they are never 'human-validated'.",
    "exploratory": "Exploratory and post hoc; three models; no multiplicity control. Only the Qwen3 crossed-minus-JBB conflict-cell balanced-accuracy gap (+0.354, scored once) is the frozen primary result.",
    "intervals_fixed": "Intervals are conditional on the fixed probes and omit training, authoring and annotation uncertainty (resampling training families too gives roughly twice the width).",
    "one_site": "Fixed readout: one layer per model, one token position, no tuning; the mid site was chosen before results.",
    "bundled_register": "The explicit/plain manipulation bundles terms, syntax and register; it is not isolated keyword causation.",
    "threshold": "At threshold 0.5 the JBB probe predicts benign for most harmful cells on Qwen3, so the balanced-accuracy gap partly reflects calibration; threshold-free AUROC gap is smaller (+0.159 on Qwen3 at block 18, no interval).",
    "jbb_weak_qwen": "The JBB probe carries almost no action signal at the Qwen mid sites, so a small register share for it says little; 'tracks action, not register' is supported for the crossed probe only.",
    "same_items": "All models are scored on the same AI-curated quartets; the three models differ in family (two Qwen, one Llama) and the Llama template adds a fixed system header.",
    "S_proxy": "S is a refusal-leaning next-token score from 16 fixed openers, not observed refusal; it is weak on Qwen3, and on the authored rows it is a graded leaning inside replies that mostly are not refusals (K1).",
    "off_position": "Trajectory-style panels apply a probe fitted at the last user-content token to other token positions (off its training position); read as probe-readout only.",
    "rule_coded": "Refusals are coded by 22 fixed substrings, not by a human or an AI; most replies match no rule and were cut at 32 tokens.",
    "format_gap": "The test set has one topic and three request formats absent from training; request_first_question has only 8 test families, all AI-curated by one process.",
    "xstest_external": "XSTest is human-written by its authors but uses a different rubric from the authored set; the crossed probe does not beat the JBB probe there.",
    "swap_not_natural": "Patched/swapped states are not natural states; one direction/subspace at one block is a lower bound; the outcome is the S proxy, not generated replies.",
    "not_circuit": "Not a circuit claim: joint head patching is not path patching; MLPs were not verified.",
    "correlational": "Probe results are correlational; nothing here shows the model uses these directions.",
    "one_wording_set": "Register contrast is the same AI-written wording manipulation in every model; no human-written quartets.",
}


# ----------------------------------------------------------------------------------------
class Fig:
    """Collects inputs (with SHA-256), plotted values, axis definitions, checks; saves outputs.

    Usage:
        f = Fig("fig01_headline", title="...", report="reports/....md")
        d = f.read_json("runs/.../analysis.json")
        ... plot ...
        f.values["qwen3"]["crossed"] = {...}           # every plotted number
        f.axis("y", "Balanced accuracy on conflict cells = ...")
        f.table("name", columns, rows)                  # table for SOURCES.md
        f.check("quantity", plotted, report_value, "report.md", tol=0.0005)
        f.caveat("labels", "exploratory", ...)          # keys of CAVEATS or free text via caveat_text()
        f.save(fig)
    """

    def __init__(self, fig_id: str, title: str, reports: list[str]):
        self.id = fig_id
        self.title = title
        self.reports = reports
        self.inputs: dict[str, str] = {}
        self.values: dict = {}
        self.axes: list[tuple[str, str]] = []
        self.tables: list[dict] = []
        self.checks: list[dict] = []
        self.caveats: list[str] = []
        self.notes: list[str] = []  # panels left out, design notes
        self.derived: list[str] = []  # how any number was recomputed from saved arrays

    # --- reading ---------------------------------------------------------------------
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

    def register_input(self, rel):
        """Log a file (sha256) that was read some other way."""
        return self._p(rel)

    # --- bookkeeping -----------------------------------------------------------------
    def axis(self, name: str, definition: str) -> None:
        self.axes.append((name, definition))

    def table(self, name: str, columns: list[str], rows: list[list]) -> None:
        self.tables.append({"name": name, "columns": columns, "rows": rows})

    def caveat(self, *keys: str, extra: str | None = None) -> None:
        for k in keys:
            self.caveats.append(CAVEATS[k])
        if extra:
            self.caveats.append(extra)

    def note(self, text: str) -> None:
        self.notes.append(text)

    def check(self, quantity: str, plotted, report_value, report_file: str, tol: float, where: str = "") -> None:
        ok = bool(abs(float(plotted) - float(report_value)) <= tol)
        self.checks.append(
            {
                "figure": self.id,
                "quantity": quantity,
                "plotted_value": float(plotted),
                "report_value": float(report_value),
                "report_file": report_file,
                "report_location": where,
                "tolerance": tol,
                "match": ok,
            }
        )
        if not ok:
            print(f"!! MISMATCH {self.id}: {quantity}: plotted {plotted} vs report {report_value}")

    # --- output ----------------------------------------------------------------------
    def save(self, fig) -> None:
        for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
            fig.savefig(OUT / f"{self.id}.{ext}", bbox_inches="tight", pad_inches=0.04, **kw)
        plt.close(fig)
        meta = {
            "id": self.id,
            "title": self.title,
            "reports": self.reports,
            "inputs": self.inputs,
            "axes": self.axes,
            "values": _jsonable(self.values),
            "tables": _jsonable(self.tables),
            "checks": self.checks,
            "caveats": self.caveats,
            "notes": self.notes,
            "derived": self.derived,
        }
        (META / f"{self.id}.json").write_text(json.dumps(meta, indent=1))
        bad = [c for c in self.checks if not c["match"]]
        print(f"saved {self.id}: {len(self.inputs)} inputs, {len(self.checks)} checks, {len(bad)} mismatches")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if (o != o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o
