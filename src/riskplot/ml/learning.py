"""Learning- and validation-curve plots.

Framework-agnostic curve plots.  Inputs are the score arrays produced by a
learning/validation sweep -- never model objects.  Score arrays are shaped
``(n_points, n_folds)`` as returned by scikit-learn's ``learning_curve`` and
``validation_curve``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import ensure_ax

__all__ = ["learning_curve", "validation_curve"]


def learning_curve(
    train_sizes: np.ndarray,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    *,
    ax: Any = None,
    log_x: bool | None = None,
):
    """Plot a learning curve with variability bands.

    Parameters
    ----------
    train_sizes : array-like
        Training-set sizes at which scores were measured.
    train_scores, val_scores : array-like
        Score arrays of shape ``(n_sizes, n_folds)`` (or 1-D if single-fold).
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    log_x : bool, optional
        Use a logarithmic x-axis.  By default this is chosen automatically:
        log scale when all x values are positive and span at least two orders
        of magnitude (e.g. ``np.logspace`` sweeps of ``C`` or ``alpha``).

    Notes
    -----
    Folds with non-finite scores (scikit-learn records ``nan`` when a fit
    fails under ``error_score=np.nan``) are ignored when computing the mean
    and band, rather than blanking out the whole point.

    Returns
    -------
    matplotlib.axes.Axes
    """
    x = np.asarray(train_sizes, dtype=float).ravel()
    train = _as_score_matrix(train_scores, x.size, "train_scores")
    val = _as_score_matrix(val_scores, x.size, "val_scores")
    ax = ensure_ax(ax, figsize=(6.5, 4.5))
    _plot_band(ax, x, train, "Training score", "#4c72b0")
    _plot_band(ax, x, val, "Validation score", "#dd8452")
    _maybe_log_x(ax, x, log_x)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Score")
    ax.set_title("Learning curve")
    ax.legend(loc="best", frameon=False)
    return ax


def validation_curve(
    param_range: np.ndarray,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    *,
    ax: Any = None,
    log_x: bool | None = None,
):
    """Plot a validation curve over a hyperparameter range.

    Parameters
    ----------
    param_range : array-like
        Hyperparameter values swept.
    train_scores, val_scores : array-like
        Score arrays of shape ``(n_params, n_folds)`` (or 1-D if single-fold).
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    log_x : bool, optional
        Use a logarithmic x-axis.  By default this is chosen automatically:
        log scale when all x values are positive and span at least two orders
        of magnitude (e.g. ``np.logspace`` sweeps of ``C`` or ``alpha``).

    Notes
    -----
    Folds with non-finite scores (scikit-learn records ``nan`` when a fit
    fails under ``error_score=np.nan``) are ignored when computing the mean
    and band, rather than blanking out the whole point.

    Returns
    -------
    matplotlib.axes.Axes
    """
    x = np.asarray(param_range, dtype=float).ravel()
    train = _as_score_matrix(train_scores, x.size, "train_scores")
    val = _as_score_matrix(val_scores, x.size, "val_scores")
    ax = ensure_ax(ax, figsize=(6.5, 4.5))
    _plot_band(ax, x, train, "Training score", "#4c72b0")
    _plot_band(ax, x, val, "Validation score", "#dd8452")
    _maybe_log_x(ax, x, log_x)
    ax.set_xlabel("Parameter value")
    ax.set_ylabel("Score")
    ax.set_title("Validation curve")
    ax.legend(loc="best", frameon=False)
    return ax


def _as_score_matrix(scores, n_points: int, name: str) -> np.ndarray:
    """Return ``scores`` as a ``(n_points, n_folds)`` float array.

    1-D input is treated as a single fold.  A ``(n_folds, n_points)`` array is
    rejected with a hint rather than being silently averaged over the wrong
    axis.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 1-D or 2-D; got shape {arr.shape}")
    if arr.shape[0] != n_points:
        hint = " (did you pass it transposed?)" if arr.shape[1] == n_points else ""
        raise ValueError(
            f"{name} has {arr.shape[0]} rows but there are {n_points} x values; "
            f"expected shape ({n_points}, n_folds){hint}"
        )
    return arr


def _maybe_log_x(ax, x: np.ndarray, log_x: bool | None) -> None:
    finite = x[np.isfinite(x)]
    if log_x is None:
        log_x = bool(
            finite.size >= 2 and finite.min() > 0 and finite.max() / finite.min() >= 100
        )
    if log_x:
        if finite.size and finite.min() <= 0:
            raise ValueError("log_x=True requires all x values to be positive")
        ax.set_xscale("log")


def _plot_band(ax, x: np.ndarray, scores: np.ndarray, label: str, color: str) -> None:
    # nan-aware mean/std over folds; rows with no finite folds stay NaN (gap).
    finite = np.isfinite(scores)
    counts = finite.sum(axis=1)
    filled = np.where(finite, scores, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = filled.sum(axis=1) / counts
        sq = np.where(finite, (filled - mean[:, None]) ** 2, 0.0)
        std = np.sqrt(sq.sum(axis=1) / counts)
    ax.plot(x, mean, marker="o", color=color, lw=2, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)
