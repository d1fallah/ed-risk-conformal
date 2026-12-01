"""Shared IEEE JBHI figure style for the M2 manuscript figures (skill ieee-plots-skills): sans-serif at 7.5 to 9.5 pt, vector PDF with TrueType fonts,
colour-blind-safe palette, light dashed grid, no top/right spines, panel letters outside the axes at (-0.18, 1.08). Single-column width 3.5 in; two panels are stacked."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

BLUE, VERM, TEAL, SLATE, PINK, AMBER = "#0072B2", "#D55E00", "#009E73", "#555555", "#CC79A7", "#E69F00"
AX, TICK, PANEL = 8.5, 7.5, 9.5
_names = {f.name for f in fm.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Helvetica") if f in _names), "DejaVu Sans")


def setup():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "font.size": TICK, "axes.labelsize": AX, "xtick.labelsize": TICK,
                         "ytick.labelsize": TICK, "legend.fontsize": TICK, "axes.linewidth": 0.7, "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "mathtext.fontset": "dejavusans"})


def style(ax, grid="both"):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.7); ax.spines[s].set_color("#333333")
    ax.grid(True, axis=grid, linestyle="--", linewidth=0.4, alpha=0.45, color="#888888")
    ax.set_axisbelow(True)
    ax.tick_params(pad=3)


def panel(ax, letter):
    ax.text(-0.18, 1.08, f"({letter})", transform=ax.transAxes, fontsize=PANEL, fontweight="bold", va="bottom", ha="left")


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
