"""Residual maps for spatially-indexed model diagnostics (Phase 3)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def residual_choropleth(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    ax: Any = None,
    **kwargs,
):
    """Map aggregated residuals by region.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    geo : pandas.Series
        Per-sample geographic key aligned to ``y_true``/``y_pred``.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    agg : str, default "mean"
        Aggregation applied to residuals within each region.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    **kwargs
        Passed to :func:`riskplot.geo.choropleth`.

    Returns
    -------
    matplotlib.axes.Axes

    Raises
    ------
    NotImplementedError
        Scheduled for Phase 3.
    """
    raise NotImplementedError(
        "TODO(Phase 3): compute residuals (y_true - y_pred), aggregate by `geo` "
        "using `agg`, and render via riskplot.geo.choropleth with a diverging cmap."
    )


def pred_vs_actual_maps(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    **kwargs,
):
    """Render side-by-side predicted and actual choropleths.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    **kwargs
        Passed to :func:`riskplot.geo.choropleth`.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        The two axes (actual, predicted).

    Raises
    ------
    NotImplementedError
        Scheduled for Phase 3.
    """
    raise NotImplementedError(
        "TODO(Phase 3): draw two choropleths sharing a colour scale for direct "
        "visual comparison of predicted vs actual by region."
    )
