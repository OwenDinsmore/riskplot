"""Visualising spatial cross-validation folds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..choropleth import choropleth

__all__ = ["plot_spatial_folds"]


def plot_spatial_folds(
    splitter: Any,
    X: Any,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    cmap: str = "tab10",
    ax: Any = None,
    title: str | None = "Spatial CV folds",
):
    """Render each CV test fold as a distinctly coloured region on a map.

    Drawing the folds geographically makes leakage between adjacent regions
    obvious: a fold that straddles a boundary is easy to spot.

    Parameters
    ----------
    splitter : object
        A splitter exposing ``split(X, groups=...)`` such as
        :class:`~riskplot.geo.ml.splitters.SpatialBlockCV`.
    X : array-like or pandas.DataFrame
        Samples passed to ``splitter.split``. The splitter reads its
        block/region labels from ``X`` or from ``geo`` (passed as ``groups``).
    geo : pandas.Series
        Per-sample geographic key (ISO alpha-3 codes or raw names).
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    cmap : str, default "tab10"
        Qualitative colormap used to distinguish folds.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes
    """
    geo = pd.Series(np.asarray(geo).ravel())
    fold_by_region: dict[Any, int] = {}
    n_folds = 0
    for fold, (_, test_index) in enumerate(splitter.split(X, groups=geo.to_numpy())):
        n_folds = fold + 1
        for key in geo.iloc[test_index].unique():
            fold_by_region[key] = fold

    if not fold_by_region:
        raise ValueError("The splitter produced no folds")

    series = pd.Series(fold_by_region, dtype=float)
    # Equal-interval breaks over the integer fold ids give one colour per fold.
    breaks = np.arange(-0.5, n_folds + 0.5, 1.0)
    return choropleth(
        series, location=location, cmap=cmap, breaks=breaks, ax=ax, title=title
    )
