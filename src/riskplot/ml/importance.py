"""Feature-importance plots (Phase 2).

Framework-agnostic importance plots.  Inputs are arrays of importance values
and feature names; the permutation helper additionally accepts a scikit-learn
result object for convenience.  Scaffolded with typed signatures and
docstrings; implementations land in Phase 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def feature_importance(
    importances: np.ndarray,
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    ax: Any = None,
):
    """Plot ranked feature importances.

    Parameters
    ----------
    importances : array-like
        Importance value per feature.
    feature_names : sequence of str
        Feature names aligned to ``importances``.
    top_n : int, default 20
        Number of top features to display.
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
        "TODO(Phase 2): sort importances, keep the top_n, and render a "
        "horizontal bar chart."
    )


def permutation_importance_plot(
    result: Any,
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    ax: Any = None,
    **kwargs,
):
    """Plot permutation importances with variability.

    Parameters
    ----------
    result : object
        A scikit-learn ``permutation_importance`` result (with
        ``importances_mean`` / ``importances_std``), or an equivalent mapping.
    feature_names : sequence of str
        Feature names aligned to the result.
    top_n : int, default 20
        Number of top features to display.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    **kwargs
        Additional styling options.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    NotImplementedError
        Scheduled for Phase 2.
    """
    raise NotImplementedError(
        "TODO(Phase 2): read importances_mean/std from the result object and "
        "render a bar chart with error bars."
    )
