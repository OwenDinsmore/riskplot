"""Point, bubble and hexbin maps.

Framework-agnostic point-geometry maps for latitude/longitude data, drawn over
the bundled world geometry as a neutral backdrop.  No optional dependencies are
required for the matplotlib backend.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .geometry import WorldGeometry, load_world

__all__ = ["bubble_map", "hexbin_map", "draw_basemap"]

_AGG_FUNCS = {
    "count": None,
    "sum": np.sum,
    "mean": np.mean,
    "median": np.median,
    "max": np.max,
    "min": np.min,
}


def draw_basemap(
    ax,
    *,
    land_color: str = "#eaecee",
    edge_color: str = "#c4c8cc",
    linewidth: float = 0.3,
) -> None:
    """Draw the bundled world land polygons as a neutral backdrop on ``ax``."""
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon

    geometry: WorldGeometry = load_world("bundled")
    patches = []
    for feature in geometry.features:
        for ring in _rings(feature["geometry"]):
            patches.append(MplPolygon(ring, closed=True))
    ax.add_collection(
        PatchCollection(
            patches, facecolor=land_color, edgecolor=edge_color, linewidths=linewidth
        )
    )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def bubble_map(
    data: pd.DataFrame,
    *,
    lat: str = "lat",
    lon: str = "lon",
    size: str | None = None,
    color: str | None = None,
    backend: str = "matplotlib",
    cmap: str = "viridis",
    size_range: tuple[float, float] = (20.0, 400.0),
    alpha: float = 0.8,
    ax: Any = None,
    title: str | None = None,
):
    """Plot a bubble map of point locations over a world backdrop.

    Parameters
    ----------
    data : pandas.DataFrame
        Point data with latitude/longitude columns.
    lat, lon : str
        Column names for latitude and longitude.
    size : str, optional
        Column used to scale marker area; markers are constant-sized if omitted.
    color : str, optional
        Column used to colour markers (adds a colourbar).
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend. ``"plotly"`` requires the ``[plotly]`` extra.
    cmap : str, default "viridis"
        Colormap used when ``color`` is given.
    size_range : tuple of float, default (20, 400)
        Minimum and maximum marker area (points squared).
    alpha : float, default 0.8
        Marker opacity.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on (matplotlib backend).
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
    """
    for col in (lat, lon):
        if col not in data.columns:
            raise KeyError(f"Column {col!r} not found")
    if backend == "plotly":
        return _bubble_plotly(data, lat, lon, size, color, cmap, title)
    if backend != "matplotlib":
        raise ValueError(f"Unknown backend {backend!r}")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    draw_basemap(ax)

    sizes = _scaled_sizes(data[size].to_numpy(), size_range) if size else 40.0
    colors = data[color].to_numpy() if color else "#c1121f"
    scatter = ax.scatter(
        data[lon].to_numpy(),
        data[lat].to_numpy(),
        s=sizes,
        c=colors,
        cmap=cmap if color else None,
        alpha=alpha,
        edgecolor="white",
        linewidths=0.4,
        zorder=3,
    )
    if color:
        cbar = ax.figure.colorbar(scatter, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label(color)
    if title:
        ax.set_title(title)
    return ax


def hexbin_map(
    points_df: pd.DataFrame,
    *,
    lat: str,
    lon: str,
    C: str | None = None,
    agg: str = "count",
    gridsize: int = 40,
    cmap: str = "viridis",
    mincnt: int = 1,
    backend: str = "matplotlib",
    ax: Any = None,
    title: str | None = None,
):
    """Plot a hexbin density/aggregation map of point locations.

    Parameters
    ----------
    points_df : pandas.DataFrame
        Point data with latitude/longitude columns.
    lat, lon : str
        Column names for latitude and longitude.
    C : str, optional
        Column to aggregate within each hex cell. Required unless
        ``agg="count"``.
    agg : {"count", "sum", "mean", "median", "max", "min"}, default "count"
        Aggregation applied within each cell.
    gridsize : int, default 40
        Number of hexagons across the x-axis.
    cmap : str, default "viridis"
        Colormap.
    mincnt : int, default 1
        Minimum points required for a cell to be drawn.
    backend : {"matplotlib"}, default "matplotlib"
        Rendering backend.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes
    """
    for col in (lat, lon):
        if col not in points_df.columns:
            raise KeyError(f"Column {col!r} not found")
    if agg not in _AGG_FUNCS:
        raise ValueError(f"Unknown agg {agg!r}; expected one of {sorted(_AGG_FUNCS)}")
    if agg != "count" and C is None:
        raise ValueError(f"agg={agg!r} requires a `C` column to aggregate")
    if backend != "matplotlib":
        raise ValueError(f"Unknown backend {backend!r}")

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    draw_basemap(ax, land_color="#f2f3f5")

    values = points_df[C].to_numpy() if C is not None else None
    hexes = ax.hexbin(
        points_df[lon].to_numpy(),
        points_df[lat].to_numpy(),
        C=values,
        reduce_C_function=_AGG_FUNCS[agg] or np.sum,
        gridsize=gridsize,
        cmap=cmap,
        mincnt=mincnt,
        extent=(-180, 180, -90, 90),
        zorder=2,
    )
    cbar = ax.figure.colorbar(hexes, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label(agg if C is None else f"{agg}({C})")
    if title:
        ax.set_title(title)
    return ax


# -- helpers ----------------------------------------------------------------


def _scaled_sizes(values: np.ndarray, size_range: tuple[float, float]) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    smin, smax = size_range
    if hi == lo:
        return np.full(values.shape, (smin + smax) / 2.0)
    normed = (values - lo) / (hi - lo)
    return smin + normed * (smax - smin)


def _rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Polygon":
        return [coords[0]]
    if gtype == "MultiPolygon":
        return [poly[0] for poly in coords]
    return []


def _bubble_plotly(data, lat, lon, size, color, cmap, title):
    from .._optional import require

    go = require("plotly.graph_objects")
    marker = dict(
        size=_scaled_sizes(data[size].to_numpy(), (4, 30)) if size else 8,
        color=data[color].to_numpy() if color else "#c1121f",
        colorscale=cmap if color else None,
        showscale=bool(color),
    )
    figure = go.Figure(
        go.Scattergeo(lat=data[lat], lon=data[lon], mode="markers", marker=marker)
    )
    figure.update_layout(
        title=title,
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
        margin=dict(l=0, r=0, t=40 if title else 0, b=0),
    )
    return figure
