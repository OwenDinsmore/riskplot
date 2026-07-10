"""Point, bubble and hexbin maps (Phase 2).

Framework-agnostic point-geometry maps for latitude/longitude data.  These are
scaffolded with typed signatures and docstrings; implementations land in
Phase 2.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def bubble_map(
    data: pd.DataFrame,
    *,
    lat: str = "lat",
    lon: str = "lon",
    size: str | None = None,
    color: str | None = None,
    backend: str = "matplotlib",
    ax: Any = None,
    **kwargs,
):
    """Plot a bubble map of point locations.

    Parameters
    ----------
    data : pandas.DataFrame
        Point data with latitude/longitude columns.
    lat, lon : str
        Column names for latitude and longitude.
    size : str, optional
        Column used to scale marker size.
    color : str, optional
        Column used to colour markers.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    **kwargs
        Additional styling options.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure

    Raises
    ------
    NotImplementedError
        This plotter is scheduled for Phase 2.
    """
    raise NotImplementedError(
        "TODO(Phase 2): render markers over the bundled world geometry, scaling "
        "by `size` and colouring by `color`, with matplotlib and plotly backends."
    )


def hexbin_map(
    points_df: pd.DataFrame,
    *,
    lat: str,
    lon: str,
    agg: str = "count",
    gridsize: int = 40,
    backend: str = "matplotlib",
    ax: Any = None,
    **kwargs,
):
    """Plot a hexbin density map of point locations.

    Parameters
    ----------
    points_df : pandas.DataFrame
        Point data with latitude/longitude columns.
    lat, lon : str
        Column names for latitude and longitude.
    agg : str, default "count"
        Aggregation applied within each hex cell.
    gridsize : int, default 40
        Number of hexagons across the x-axis.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    **kwargs
        Additional styling options.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure

    Raises
    ------
    NotImplementedError
        This plotter is scheduled for Phase 2.
    """
    raise NotImplementedError(
        "TODO(Phase 2): aggregate points into hex cells via matplotlib hexbin "
        "(with `agg`/`gridsize`) over a coastline backdrop."
    )
