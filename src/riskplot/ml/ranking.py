"""Rank-ordering diagnostics for scorecards and binary risk models.

Credit-risk and fraud models are usually judged on how well they *rank*
cases, not on a single threshold.  This module provides the standard
validation views used for that:

- :func:`gains_table` -- decile (or ``n_bins``) table of counts, event rates,
  capture rates, lift and the KS separation at each cut-off;
- :func:`cumulative_gains` -- the cumulative gains / CAP curve with the random
  and perfect-model references and the accuracy ratio (Gini);
- :func:`lift_chart` -- per-bucket or cumulative lift bars;
- :func:`ks_plot` -- cumulative event / non-event distributions with the
  Kolmogorov-Smirnov statistic marked where they separate most.

Everything is computed in numpy from arrays of labels and scores (higher
score = more likely to be an event).  Tied scores are always kept together --
in the same bucket and at the same curve point -- so results never depend on
the input row order.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._common import as_1d_float, ensure_ax

__all__ = [
    "gains_table",
    "cumulative_gains",
    "lift_chart",
    "ks_plot",
    "ks_statistic",
]


def _prepare(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate inputs and return ``(y, score)`` sorted by descending score.

    Rows with a missing label or a non-finite score are dropped with a
    warning.  The sort is stable, but nothing downstream depends on the order
    *within* a group of tied scores.
    """
    y_raw = np.asarray(y_true, dtype=object).ravel()
    score = as_1d_float(y_score)
    if y_raw.size != score.size:
        raise ValueError(
            f"y_true and y_score must have the same length ({y_raw.size} != {score.size})"
        )
    missing = pd.isna(y_raw) | ~np.isfinite(score)
    if missing.any():
        warnings.warn(
            f"dropping {int(missing.sum())} row(s) with a missing label or non-finite score",
            UserWarning,
            stacklevel=3,
        )
        y_raw = y_raw[~missing]
        score = score[~missing]
    if score.size == 0:
        raise ValueError("no rows left after dropping missing labels / scores")
    try:
        y_vals = y_raw.astype(float)
    except (TypeError, ValueError):
        y_vals = y_raw.astype(str)
    labels = np.unique(y_vals)
    if labels.size > 2:
        raise ValueError(f"Binary targets expected; found {labels.size} unique values")
    # The larger label (numerically, or lexically for strings) is the event.
    y = (y_vals == labels[-1]).astype(float)
    n_pos = y.sum()
    if n_pos == 0 or n_pos == y.size:
        raise ValueError("rank-ordering diagnostics need both events and non-events")
    order = np.argsort(-score, kind="mergesort")
    return y[order], score[order]


def _curve(y: np.ndarray, score: np.ndarray):
    """Cumulative population / event / non-event fractions at distinct scores.

    Returns arrays with a leading ``0`` point; one point per distinct score,
    so tied rows move the curve together.
    """
    last_of_tie = np.r_[np.flatnonzero(np.diff(score)), y.size - 1]
    cum_n = last_of_tie + 1.0
    cum_pos = np.cumsum(y)[last_of_tie]
    cum_neg = cum_n - cum_pos
    n, n_pos = float(y.size), float(y.sum())
    n_neg = n - n_pos
    return (
        np.r_[0.0, cum_n / n],
        np.r_[0.0, cum_pos / n_pos],
        np.r_[0.0, cum_neg / n_neg],
        np.r_[np.inf, score[last_of_tie]],
    )


def ks_statistic(y_true: Any, y_score: Any) -> tuple[float, float]:
    """Kolmogorov-Smirnov separation between event and non-event scores.

    Parameters
    ----------
    y_true : array-like
        Binary labels (the larger value is the event / positive class;
        numeric, boolean or string labels).
    y_score : array-like
        Scores where higher means more likely to be an event.

    Returns
    -------
    ks, threshold : float
        ``max |F_event - F_non-event|`` over all cut-offs (identical to
        ``scipy.stats.ks_2samp(events, non_events).statistic``) and the score
        at which it is attained (cases scoring ``>= threshold`` are the
        "flagged" side of the best cut).
    """
    y, score = _prepare(y_true, y_score)
    _, tpr, fpr, thr = _curve(y, score)
    sep = np.abs(tpr - fpr)
    i = int(np.argmax(sep))
    return float(sep[i]), float(thr[i])


def gains_table(y_true: Any, y_score: Any, *, n_bins: int = 10) -> pd.DataFrame:
    """Decile-style gains / lift table, highest scores first.

    Rows are bucketed into ``n_bins`` groups of (as nearly as ties allow)
    equal size by descending score.  Tied scores always share a bucket, so
    with heavy ties some buckets are larger and fewer than ``n_bins`` may be
    returned.

    Parameters
    ----------
    y_true : array-like
        Binary labels (the larger value is the event).
    y_score : array-like
        Scores where higher means more likely to be an event.
    n_bins : int, default 10
        Number of buckets (10 = deciles, 20 = ventiles, ...).

    Returns
    -------
    pandas.DataFrame
        One row per bucket with columns ``bucket`` (1 = highest scores),
        ``n``, ``min_score``, ``max_score``, ``events``, ``non_events``,
        ``event_rate``, ``pct_population`` / ``cum_pct_population``,
        ``pct_events`` / ``cum_pct_events`` (capture rate),
        ``cum_pct_non_events``, ``lift`` / ``cum_lift`` (event rate relative
        to the overall rate) and ``ks`` (``cum_pct_events -
        cum_pct_non_events`` at the bucket's lower edge).
    """
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins < 1
    ):
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    y, score = _prepare(y_true, y_score)
    n = y.size
    # Rank by descending score with ties sharing their highest position, so a
    # tie group never straddles two buckets.
    tie_end = np.r_[np.flatnonzero(np.diff(score)), n - 1]
    group = np.repeat(np.arange(tie_end.size), np.diff(np.r_[-1, tie_end]))
    rank_max = (tie_end + 1)[group]
    bucket = np.ceil(rank_max * n_bins / n).astype(int)
    _, bucket = np.unique(bucket, return_inverse=True)  # renumber 0..k-1
    bucket = bucket.ravel() + 1

    frame = pd.DataFrame({"bucket": bucket, "y": y, "score": score})
    g = frame.groupby("bucket", sort=True)
    table = pd.DataFrame(
        {
            "n": g.size(),
            "min_score": g["score"].min(),
            "max_score": g["score"].max(),
            "events": g["y"].sum().astype(int),
        }
    )
    table["non_events"] = table["n"] - table["events"]
    total_events = table["events"].sum()
    total_non = table["non_events"].sum()
    overall_rate = total_events / n
    table["event_rate"] = table["events"] / table["n"]
    table["pct_population"] = table["n"] / n
    table["cum_pct_population"] = table["n"].cumsum() / n
    table["pct_events"] = table["events"] / total_events
    table["cum_pct_events"] = table["events"].cumsum() / total_events
    table["cum_pct_non_events"] = table["non_events"].cumsum() / total_non
    table["lift"] = table["event_rate"] / overall_rate
    table["cum_lift"] = (table["events"].cumsum() / table["n"].cumsum()) / overall_rate
    table["ks"] = table["cum_pct_events"] - table["cum_pct_non_events"]
    return table.reset_index()


def cumulative_gains(
    y_true: Any,
    y_score: Any,
    *,
    show_perfect: bool = True,
    label: str | None = None,
    ax: Any = None,
):
    """Plot the cumulative gains (CAP) curve.

    The x-axis is the share of the population targeted (highest scores
    first), the y-axis the share of all events captured.

    Parameters
    ----------
    y_true, y_score : array-like
        Binary labels and scores (higher = more likely an event).
    show_perfect : bool, default True
        Draw the perfect-model reference (all events ranked first).
    label : str, optional
        Legend label for the model curve.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        With attributes ``accuracy_ratio`` (area between the model and random
        curves over the area between perfect and random; equals the ROC Gini
        ``2 * AUC - 1``) and ``event_rate``.
    """
    y, score = _prepare(y_true, y_score)
    pop, cap, _, _ = _curve(y, score)
    rate = float(y.mean())

    area_model = float(np.trapezoid(cap, pop)) - 0.5
    area_perfect = 0.5 * (1.0 - rate)  # area under perfect CAP minus 0.5
    accuracy_ratio = area_model / area_perfect

    ax = ensure_ax(ax)
    ax.plot(pop, cap, lw=2, label=label or f"model (AR = {accuracy_ratio:.3f})")
    if show_perfect:
        ax.plot([0, rate, 1], [0, 1, 1], color="0.3", lw=1, ls=":", label="perfect")
    ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, label="random")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of population targeted (highest scores first)")
    ax.set_ylabel("Share of events captured")
    ax.set_title("Cumulative gains")
    ax.legend(loc="lower right", frameon=False)
    ax.accuracy_ratio = accuracy_ratio
    ax.event_rate = rate
    return ax


def lift_chart(
    y_true: Any,
    y_score: Any,
    *,
    n_bins: int = 10,
    cumulative: bool = False,
    ax: Any = None,
):
    """Bar chart of lift by score bucket (bucket 1 = highest scores).

    Parameters
    ----------
    y_true, y_score : array-like
        Binary labels and scores (higher = more likely an event).
    n_bins : int, default 10
        Number of buckets, see :func:`gains_table`.
    cumulative : bool, default False
        Plot cumulative lift (event rate of the top ``k`` buckets relative to
        the overall rate) instead of per-bucket lift.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        With the :func:`gains_table` attached as ``ax.gains_table``.
    """
    table = gains_table(y_true, y_score, n_bins=n_bins)
    col = "cum_lift" if cumulative else "lift"
    values = table[col].to_numpy()

    ax = ensure_ax(ax)
    colors = np.where(values >= 1.0, "#c0392b", "#7f8c8d")
    ax.bar(table["bucket"], values, color=colors, edgecolor="white")
    ax.axhline(1.0, ls="--", color="0.4", lw=1, label="no lift")
    for x, v in zip(table["bucket"], values):
        ax.annotate(
            f"{v:.2f}",
            (x, v),
            ha="center",
            va="bottom",
            fontsize=8,
            xytext=(0, 2),
            textcoords="offset points",
        )
    ax.set_xticks(table["bucket"])
    ax.set_xlabel("Score bucket (1 = highest scores)")
    ax.set_ylabel("Cumulative lift" if cumulative else "Lift")
    ax.set_title("Cumulative lift" if cumulative else "Lift by bucket")
    ax.set_ylim(0, max(1.1, float(values.max()) * 1.15))
    ax.legend(loc="upper right", frameon=False)
    ax.gains_table = table
    return ax


def ks_plot(y_true: Any, y_score: Any, *, ax: Any = None):
    """Plot cumulative event and non-event shares with the KS statistic.

    Both curves are plotted against the share of the population targeted
    (highest scores first); the vertical gap between them at each cut-off is
    the separation, and its maximum is the KS statistic.

    Parameters
    ----------
    y_true, y_score : array-like
        Binary labels and scores (higher = more likely an event).
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        With attributes ``ks_statistic``, ``ks_threshold`` (score cut-off)
        and ``ks_population`` (share of the population at or above it).
    """
    y, score = _prepare(y_true, y_score)
    pop, tpr, fpr, thr = _curve(y, score)
    sep = np.abs(tpr - fpr)
    i = int(np.argmax(sep))

    ax = ensure_ax(ax)
    ax.plot(pop, tpr, lw=2, color="#c0392b", label="events")
    ax.plot(pop, fpr, lw=2, color="#2c3e50", label="non-events")
    ax.vlines(
        pop[i],
        min(tpr[i], fpr[i]),
        max(tpr[i], fpr[i]),
        colors="0.2",
        lw=1.5,
        linestyles="--",
        label=f"KS = {sep[i]:.3f}",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of population targeted (highest scores first)")
    ax.set_ylabel("Cumulative share")
    ax.set_title("Kolmogorov-Smirnov separation")
    ax.legend(loc="lower right", frameon=False)
    ax.ks_statistic = float(sep[i])
    ax.ks_threshold = float(thr[i])
    ax.ks_population = float(pop[i])
    return ax
