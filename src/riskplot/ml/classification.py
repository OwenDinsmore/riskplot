"""Classification diagnostic plots (Phase 2).

Framework-agnostic classifier evaluation plots.  Inputs are arrays of labels
and scores -- never model objects.  Metric computation uses ``scikit-learn``
when the ``[ml]`` extra is installed; trivial cases are implemented in numpy.
Scaffolded with typed signatures and docstrings; implementations land in
Phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def roc_curve(y_true: np.ndarray, y_score: np.ndarray, *, ax: Any = None):
    """Plot a receiver-operating-characteristic curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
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
        "TODO(Phase 2): compute ROC (sklearn if available, else numpy) and plot "
        "the curve with its AUC annotated."
    )


def pr_curve(y_true: np.ndarray, y_score: np.ndarray, *, ax: Any = None):
    """Plot a precision-recall curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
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
        "TODO(Phase 2): compute the precision-recall curve and average precision."
    )


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    normalize: str | None = None,
    ax: Any = None,
):
    """Plot a confusion matrix heatmap.

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.
    normalize : {"true", "pred", "all"}, optional
        Normalisation applied to counts before plotting.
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
        "TODO(Phase 2): compute the confusion matrix in numpy (no sklearn "
        "dependency) and render an annotated heatmap."
    )


def calibration_plot(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10, ax: Any = None
):
    """Plot a reliability / calibration curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_prob : array-like
        Predicted probabilities for the positive class.
    n_bins : int, default 10
        Number of probability bins.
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
        "TODO(Phase 2): bin predicted probabilities and plot observed frequency "
        "against mean predicted probability, with the diagonal reference."
    )


def threshold_analysis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    metrics: Sequence[str] = ("precision", "recall", "f1"),
    ax: Any = None,
):
    """Plot metrics as a function of the decision threshold.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
    metrics : sequence of str, default ("precision", "recall", "f1")
        Metrics to plot across thresholds.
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
        "TODO(Phase 2): sweep thresholds and plot each requested metric to aid "
        "operating-point selection."
    )
