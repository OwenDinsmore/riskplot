"""Visualising spatial cross-validation folds (Phase 3)."""

from __future__ import annotations

from typing import Any

import pandas as pd


def plot_spatial_folds(
    splitter: Any,
    X: Any,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    ax: Any = None,
    **kwargs,
):
    """Render each CV fold as a coloured choropleth.

    Drawing folds on a map makes leakage between adjacent regions visually
    obvious -- a fold that straddles a boundary is easy to spot.

    Parameters
    ----------
    splitter : object
        A splitter exposing ``split()`` (e.g.
        :class:`~riskplot.geo.ml.splitters.SpatialBlockCV`).
    X : array-like or pandas.DataFrame
        Samples passed to ``splitter.split``.
    geo : pandas.Series
        Per-sample geographic key (e.g. ISO alpha-3 codes).
    location : str, default "iso_a3"
        Name/interpretation of the geographic key.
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
        Scheduled for Phase 3.
    """
    raise NotImplementedError(
        "TODO(Phase 3): iterate splitter.split(X), colour each region by its "
        "test fold, and render via riskplot.geo.choropleth."
    )
