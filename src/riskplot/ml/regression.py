"""Regression diagnostic plots (Phase 2).

Framework-agnostic regression evaluation plots.  Inputs are arrays of true and
predicted values.  Scaffolded with typed signatures and docstrings;
implementations land in Phase 2.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def residual_plot(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot residuals against predicted values.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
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
        "TODO(Phase 2): scatter residuals vs fitted values with a zero line and "
        "optional LOWESS trend."
    )


def pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot predicted against actual values.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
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
        "TODO(Phase 2): scatter predicted vs actual with the y = x reference and "
        "an R-squared annotation."
    )


def qq_residuals(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot a normal Q-Q plot of residuals.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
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
        "TODO(Phase 2): compute residual quantiles against theoretical normal "
        "quantiles (scipy) and plot with a reference line."
    )
