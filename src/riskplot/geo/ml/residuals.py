"""Residual maps for spatially-indexed model diagnostics.

These take plain arrays/Series -- ``y_true``, ``y_pred`` -- plus a per-sample
geographic key, aggregate by region, and render choropleths.  No model object
is ever required.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..choropleth import choropleth, compute_breaks

__all__ = ["residual_choropleth", "pred_vs_actual_maps"]

_AGG = {"mean", "median", "sum", "max", "min"}


def _aggregate(values: np.ndarray, geo: pd.Series, agg: str) -> pd.Series:
    if agg not in _AGG:
        raise ValueError(f"Unknown agg {agg!r}; expected one of {sorted(_AGG)}")
    frame = pd.DataFrame(
        {"geo": np.asarray(geo).ravel(), "value": np.asarray(values, dtype=float)}
    )
    return frame.groupby("geo")["value"].agg(agg)


def residual_choropleth(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    cmap: str = "RdBu_r",
    scheme: str = "quantiles",
    k: int = 7,
    ax: Any = None,
    title: str | None = "Mean residual by region",
    **kwargs,
):
    """Map aggregated residuals (``y_true - y_pred``) by region.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values, aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key (ISO alpha-3 codes or raw names).
    location : str, default "iso_a3"
        Interpretation of the geographic key (passed to :func:`choropleth`).
    agg : {"mean", "median", "sum", "max", "min"}, default "mean"
        Aggregation applied to residuals within each region.
    cmap : str, default "RdBu_r"
        Diverging colormap, appropriate for signed residuals.
    scheme : {"quantiles", "equal", "jenks"}, default "quantiles"
        Classification scheme.
    k : int, default 7
        Number of colour classes.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    title : str, optional
        Figure title.
    **kwargs
        Forwarded to :func:`riskplot.geo.choropleth`.

    Returns
    -------
    matplotlib.axes.Axes
    """
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    by_region = _aggregate(residuals, geo, agg)
    return choropleth(
        by_region,
        location=location,
        scheme=scheme,
        k=k,
        cmap=cmap,
        ax=ax,
        title=title,
        **kwargs,
    )


def pred_vs_actual_maps(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    cmap: str = "viridis",
    scheme: str = "quantiles",
    k: int = 7,
    axes: Any = None,
    **kwargs,
):
    """Render actual and predicted choropleths side by side on a shared scale.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values, aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    agg : {"mean", "median", "sum", "max", "min"}, default "mean"
        Aggregation applied within each region.
    cmap : str, default "viridis"
        Colormap shared by both maps.
    scheme : {"quantiles", "equal", "jenks"}, default "quantiles"
        Classification scheme used to derive the shared breaks.
    k : int, default 7
        Number of colour classes.
    axes : sequence of matplotlib.axes.Axes, optional
        Two existing axes to draw on; created if omitted.
    **kwargs
        Forwarded to :func:`riskplot.geo.choropleth`.

    Returns
    -------
    numpy.ndarray of matplotlib.axes.Axes
        The two axes ``(actual, predicted)``.
    """
    import matplotlib.pyplot as plt

    actual = _aggregate(np.asarray(y_true, dtype=float), geo, agg)
    predicted = _aggregate(np.asarray(y_pred, dtype=float), geo, agg)

    # Shared breaks over the combined value range for a comparable colour scale.
    combined = np.concatenate([actual.to_numpy(), predicted.to_numpy()])
    breaks = compute_breaks(combined, scheme, k)

    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(20, 5))
    axes = np.asarray(axes).ravel()
    choropleth(
        actual,
        location=location,
        cmap=cmap,
        breaks=breaks,
        ax=axes[0],
        title="Actual",
        **kwargs,
    )
    choropleth(
        predicted,
        location=location,
        cmap=cmap,
        breaks=breaks,
        ax=axes[1],
        title="Predicted",
        **kwargs,
    )
    return axes
