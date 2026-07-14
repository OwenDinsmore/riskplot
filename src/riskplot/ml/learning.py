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

    Returns
    -------
    matplotlib.axes.Axes
    """
    x = np.asarray(train_sizes, dtype=float).ravel()
    ax = ensure_ax(ax, figsize=(6.5, 4.5))
    _plot_band(ax, x, train_scores, "Training score", "#4c72b0")
    _plot_band(ax, x, val_scores, "Validation score", "#dd8452")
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

    Returns
    -------
    matplotlib.axes.Axes
    """
    x = np.asarray(param_range, dtype=float).ravel()
    ax = ensure_ax(ax, figsize=(6.5, 4.5))
    _plot_band(ax, x, train_scores, "Training score", "#4c72b0")
    _plot_band(ax, x, val_scores, "Validation score", "#dd8452")
    ax.set_xlabel("Parameter value")
    ax.set_ylabel("Score")
    ax.set_title("Validation curve")
    ax.legend(loc="best", frameon=False)
    return ax


def _plot_band(ax, x: np.ndarray, scores: np.ndarray, label: str, color: str) -> None:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        mean = scores
        std = np.zeros_like(scores)
    else:
        mean = scores.mean(axis=1)
        std = scores.std(axis=1)
    ax.plot(x, mean, marker="o", color=color, lw=2, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)
