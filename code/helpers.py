"""Shared code for the cocoa-climate-risk notebooks in code/ (imported, never copied)."""
import matplotlib as mpl
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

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



def score_table(pred):
    """One row per model and feature set: Brier, Brier skill against the naive forecast, PR-AUC, ROC-AUC, and
    precision / recall / F1 of an alert raised when the probability exceeds the training surge rate.
    `pred` has columns model, set, p, y, train_rate and must contain the "Naive" model."""
    naive = pred[pred["model"] == "Naive"]
    naive_brier = brier_score_loss(naive["y"], naive["p"])
    rows = []
    for (name, fs), g in pred.groupby(["model", "set"], sort=False):
        s = probability_scores(g["y"], g["p"])
        row = {"model": name, "set": fs, "brier": s["brier"], "brier_skill": 1 - s["brier"] / naive_brier}
        if name != "Naive":                                    # a constant forecast does not rank months: no AUC, no alerts
            alert = g["p"] > g["train_rate"]
            row.update(pr_auc=s["pr_auc"], roc_auc=s["roc_auc"], precision=precision_score(g["y"], alert, zero_division=0),
                       recall=recall_score(g["y"], alert), f1=f1_score(g["y"], alert))
        rows.append(row)
    return pd.DataFrame(rows)


def climate_gain(pred, block=12, n_boot=2000, seed=42, level=0.95):
    """Paired block-bootstrap test of adding climate, per model: Brier improvement (A - B) and PR-AUC gain (B - A).
    Positive = climate helps. A and B are scored on the same resampled months in every draw.
    `pred` has columns date, model, set ("A" / "B"), p, y."""
    pred = pred[pred["set"].isin(["A", "B"])]
    wide = pred.pivot_table(index=["date", "model"], columns="set", values="p").reset_index()
    wide = wide.merge(pred.drop_duplicates("date")[["date", "y"]], on="date").sort_values(["model", "date"])
    tail = (1 - level) / 2 * 100
    rows = []
    for name, g in wide.groupby("model", sort=False):
        yy, pa, pb = g["y"].to_numpy(), g["A"].to_numpy(), g["B"].to_numpy()

        def gains(i):
            a, b = probability_scores(yy[i], pa[i]), probability_scores(yy[i], pb[i])
            return a["brier"] - b["brier"], b["pr_auc"] - a["pr_auc"]

        point = gains(np.arange(len(yy)))
        boot = np.array([gains(i) for i in block_bootstrap_indices(len(yy), block, n_boot, seed) if yy[i].any()])
        for k, metric in enumerate(["Brier improvement (A - B)", "PR-AUC gain (B - A)"]):
            lo, hi = np.percentile(boot[:, k], [tail, 100 - tail])
            rows.append({"model": name, "metric": metric, "estimate": point[k], "ci_low": lo, "ci_high": hi,
                         "share_of_resamples_above_0": (boot[:, k] > 0).mean(), "ci_excludes_0": lo > 0 or hi < 0})
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# Modelling tools shared by 05_models and 06_robustness
# ---------------------------------------------------------------------------

CLIP_SD = 4          # standardized values are clipped at ±4 SD (rule fixed after the Soubré check)
PCA_VARIANCE = 0.80  # a PCA keeps as many components as needed for 80% of the training-window variance

GRIDS = {            # small grids, tuned on the last 3 years of each training window (never on the test year)
    "Logistic": [{"C": c} for c in [0.01, 0.1, 1.0, 10.0]],
    "Random forest": [{"min_samples_leaf": m} for m in [5, 20, 50]],
}


def _block(with_pca):
    """Standardize, clip at ±CLIP_SD and, optionally, reduce with a PCA."""
    steps = [("scale", StandardScaler()),
             ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -CLIP_SD, "a_max": CLIP_SD},
                                          feature_names_out="one-to-one"))]
    if with_pca:
        steps.append(("pca", PCA(n_components=PCA_VARIANCE)))
    return Pipeline(steps)


def make_preprocessor(market_cols, climate_cols=None, market_pca=False):
    """Market block (optionally reduced by PCA) plus, if given, the climate block reduced by PCA."""
    blocks = [("market", _block(market_pca), list(market_cols))]
    if climate_cols:
        blocks.append(("climate", _block(True), list(climate_cols)))
    return ColumnTransformer(blocks)


def make_model(name, n_inputs, gp_kernel="ard", **params):
    """The four models of the study. gp_kernel: "ard" (one length scale per input) or "iso" (one shared length scale)."""
    if name == "Naive":
        return DummyClassifier(strategy="prior")                      # training base rate, always
    if name == "Logistic":
        return LogisticRegression(C=params["C"], max_iter=2000)       # L2 penalty (ridge)
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=params["min_samples_leaf"],
                                      random_state=0, n_jobs=-1)
    if name == "GP":
        scale = np.ones(n_inputs) if gp_kernel == "ard" else 1.0
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * RBF(length_scale=scale, length_scale_bounds=(1e-1, 1e3))
        return GaussianProcessClassifier(kernel=kernel, n_restarts_optimizer=1, random_state=0)
    raise ValueError(name)


def fit_predict(name, feat, y, train, test, market_cols, climate_cols=None, market_pca=False, gp_kernel="ard"):
    """Tune (if the model has a grid) on the last 3 years of the training window, with a 3-month gap,
    refit preprocessing and model on the whole window, and return the test-month probabilities."""
    spec = dict(market_cols=market_cols, climate_cols=climate_cols, market_pca=market_pca)
    best = {}
    if name in GRIDS:
        tr_idx = np.flatnonzero(train)
        inner_val, inner_tr = tr_idx[-36:], tr_idx[:-39]
        scores = []
        for params in GRIDS[name]:
            prep = make_preprocessor(**spec).fit(feat.iloc[inner_tr])
            Xi, Xv = prep.transform(feat.iloc[inner_tr]), prep.transform(feat.iloc[inner_val])
            m = make_model(name, Xi.shape[1], gp_kernel, **params).fit(Xi, y[inner_tr])
            scores.append(brier_score_loss(y[inner_val], m.predict_proba(Xv)[:, 1]))
        best = GRIDS[name][int(np.argmin(scores))]
    prep = make_preprocessor(**spec).fit(feat[train])
    Xtr, Xte = prep.transform(feat[train]), prep.transform(feat[test])
    model = make_model(name, Xtr.shape[1], gp_kernel, **best).fit(Xtr, y[train])
    return model.predict_proba(Xte)[:, 1], best, model, prep


def walk_forward_predict(name, feat, y, market_cols, climate_cols=None, market_pca=False, gp_kernel="ard"):
    """Run fit_predict on every walk-forward fold. Returns the out-of-sample predictions (date, p, y, train_rate)
    and, per fold, the fitted objects (year, best hyperparameters, model, preprocessor)."""
    rows, fits = [], []
    for year, train, test in walk_forward_splits(feat.index):
        p, best, model, prep = fit_predict(name, feat, y, train, test, market_cols, climate_cols, market_pca, gp_kernel)
        rows.append(pd.DataFrame({"date": feat.index[test], "p": p, "y": y[test], "train_rate": y[train].mean()}))
        fits.append({"year": year, "best": best, "model": model, "prep": prep})
    return pd.concat(rows, ignore_index=True), fits

def realtime_anomaly(x, min_years=5):
    """Real-time anomaly: value minus the mean of the same calendar month in PREVIOUS years only.

    Needs at least `min_years` earlier years of that calendar month (NaN before), so no value
    uses information from its own year or later. Used by 03 (features) and 07 (C4).
    """
    past_mean = x.groupby(x.index.month).transform(
        lambda s: s.shift(1).expanding(min_periods=min_years).mean())
    return x - past_mean