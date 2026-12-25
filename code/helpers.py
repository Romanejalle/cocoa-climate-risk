"""Shared code for the cocoa-climate-risk notebooks in code/ (imported, never copied)."""
import matplotlib as mpl

# Colour roles: a colour-blind-checked categorical palette, always used in this fixed order
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
INK, INK_SOFT, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#efefef"
COUNTRY_COLORS = {"Ghana": BLUE, "Cote d'Ivoire": ORANGE}

FIG_WIDTH = 6.0   # inches, about the text width of a SIAM article


def set_plot_style():
    """Matplotlib style shared by every figure of the paper."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False,
    })


def save_figure(fig, root, name):
    """Save a paper figure as a vector PDF in figures/ (the format Overleaf includes best)."""
    path = root / "figures" / f"{name}.pdf"
    fig.savefig(path)
    return path