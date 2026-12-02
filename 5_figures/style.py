"""Shared style for the report figures (report/figures/*.pdf).

Built at the final printed width (11 pt single-column article, \\textwidth = 6.3 in), so the
LaTeX side uses width=\\textwidth with no further scaling. Serif text and STIX math to match
the newtx (Times) fonts of the report.

Colour code, used in every figure:
  physics / truth   black, thick
  emulator 0        blue      (Okabe-Ito 0072B2)
  emulator B        vermilion (D55E00)
  emulator C        green     (009E73)
  plain version     dashed;  DAgger version  solid
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

TEXTWIDTH = 6.3          # in
PHYS = dict(color="black", lw=1.6)
EMU = {"0": "#0072B2", "B": "#D55E00", "C": "#009E73"}
GREY = "#7f7f7f"
LS = {"plain": (0, (4, 2)), "dag": "-"}

mpl.rcParams.update({
    "figure.dpi": 150, "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "axes.labelpad": 2.5, "axes.titlepad": 3, "axes.titlelocation": "left",
    "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
    "lines.linewidth": 1.1, "lines.markersize": 3.5, "errorbar.capsize": 1.5,
    "legend.frameon": False, "legend.handlelength": 2.0, "legend.labelspacing": 0.3,
    "savefig.dpi": 350, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel_labels(axes):
    for ax, c in zip(axes, "abcdefgh"):
        ax.text(-0.02, 1.03, f"({c})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)      # preview only
    print("saved", OUT / f"{name}.pdf")
