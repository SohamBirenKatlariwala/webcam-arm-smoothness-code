"""Shared figure style for all four papers (IEEE: 3.5 in single column, 7.16 in double column).

Palette: validated reference categorical slots 1-3 (blue, orange, aqua; all-pairs CVD-safe in light mode, aqua < 3:1
contrast -> every series also gets a marker/line-style difference and a legend/direct label). Reference/ground truth
in primary ink. Sequential: single blue ramp. Static print figures (PDF + 300 dpi PNG).
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f7fbff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
W1, W2 = 3.5, 7.16

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7.5, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150})


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def label_box():
    return dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
