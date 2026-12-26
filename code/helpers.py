"""Shared code for the cocoa-climate-risk notebooks in code/ (imported, never copied)."""
import matplotlib as mpl
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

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


# ---------------------------------------------------------------------------
# Evaluation tools shared by 04_eda, 05_models and 06_robustness
# ---------------------------------------------------------------------------


def walk_forward_splits(index, first_test_year=2003, last_test_year=2025, gap_months=3):
    """Expanding-window walk-forward splits on a monthly DatetimeIndex.

    For each test year Y, training uses every month up to December of Y-1 minus `gap_months`
    (September with a 3-month gap): the target of a training month looks 3 months ahead, so no
    training target reaches into the test year. The last block also takes any months after
    `last_test_year`. Yields (year, train_mask, test_mask) as boolean arrays.
    """
    for year in range(first_test_year, last_test_year + 1):
        train_end = pd.Timestamp(f"{year - 1}-12-01") - pd.DateOffset(months=gap_months)
        train = np.asarray(index <= train_end)
        test = np.asarray(index.year == year) | (np.asarray(index.year > last_test_year) & (year == last_test_year))
        yield year, train, test


def block_bootstrap_indices(n, block=12, n_boot=2000, seed=42):
    """Moving-block bootstrap: each resample glues random blocks of `block` consecutive months,
    which keeps the dependence between neighbouring months (overlapping 3-month targets)."""
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        yield np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, size=n_blocks)])[:n]


def probability_scores(y, p):
    """Brier score (lower is better), PR-AUC and ROC-AUC (higher is better) of probabilities p."""
    return {"brier": brier_score_loss(y, p), "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}