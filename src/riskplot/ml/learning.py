"""Learning- and validation-curve plots (Phase 2).

Framework-agnostic curve plots.  Inputs are the score arrays produced by a
learning/validation sweep -- never model objects.  Scaffolded with typed
signatures and docstrings; implementations land in Phase 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np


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
        Score arrays of shape ``(n_sizes, n_folds)``.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    NotImplementedError
        Scheduled for Phase 2.
    """
    raise NotImplementedError(
        "TODO(Phase 2): plot mean train/validation scores vs train_sizes with "
        "+/- 1 std bands."
    )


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
        Score arrays of shape ``(n_params, n_folds)``.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    NotImplementedError
        Scheduled for Phase 2.
    """
    raise NotImplementedError(
        "TODO(Phase 2): plot mean train/validation scores vs param_range with "
        "+/- 1 std bands."
    )
