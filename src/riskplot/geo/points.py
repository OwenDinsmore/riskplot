"""Point, bubble and hexbin maps.

Framework-agnostic point-geometry maps for latitude/longitude data, drawn over
the bundled world geometry as a neutral backdrop.  No optional dependencies are
required for the matplotlib backend.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .geometry import WorldGeometry, load_world

__all__ = ["bubble_map", "hexbin_map", "draw_basemap"]

_SIZE_SCALES = ("range", "area")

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
    size_scale: str = "range",
    size_legend: bool = True,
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
    size_scale : {"range", "area"}, default "range"
        How ``size`` maps to marker area. ``"range"`` stretches the data's
        min..max onto ``size_range`` (good for spotting relative differences,
        but the smallest value always gets the minimum area). ``"area"`` makes
        marker area proportional to ``|value|`` (the largest value gets the
        maximum area and zero gets no area), so bubbles can be compared by
        area.
    size_legend : bool, default True
        When ``size`` is given, add a legend of reference bubbles that maps
        marker area back to data values (matplotlib backend).
    alpha : float, default 0.8
        Marker opacity.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on (matplotlib backend).
    title : str, optional
        Figure title.

    Rows with a missing/non-finite latitude, longitude or ``size`` value are
    dropped with a warning. Longitudes in the 0..360 convention are wrapped
    into -180..180 so they land on the map.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure

    Raises
    ------
    KeyError
        If a referenced column is missing.
    ValueError
        For an unknown backend or ``size_scale``, or latitudes outside
        [-90, 90].
    """
    for col in (lat, lon, size, color):
        if col is not None and col not in data.columns:
            raise KeyError(f"Column {col!r} not found")
    if size_scale not in _SIZE_SCALES:
        raise ValueError(
            f"Unknown size_scale {size_scale!r}; expected one of {_SIZE_SCALES}"
        )
    if backend not in ("matplotlib", "plotly"):
        raise ValueError(f"Unknown backend {backend!r}")
    data = _clean_points(data, lat, lon, required=[size] if size else [])
    if backend == "plotly":
        return _bubble_plotly(data, lat, lon, size, color, cmap, title, size_scale)

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))
    draw_basemap(ax)

    if size:
        size_values = data[size].to_numpy(dtype=float)
        sizes = _scaled_sizes(size_values, size_range, size_scale)
    else:
        sizes = 40.0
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
    if size and size_legend and len(data):
        _add_size_legend(ax, size_values, size_range, size_scale, size, alpha)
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
        ``agg="count"``; ignored (points are counted) when ``agg="count"``.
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

    Rows with a missing/non-finite latitude or longitude are dropped with a
    warning; longitudes in the 0..360 convention are wrapped into -180..180.

    Returns
    -------
    matplotlib.axes.Axes
    """
    for col in (lat, lon, C):
        if col is not None and col not in points_df.columns:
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

    points_df = _clean_points(points_df, lat, lon)
    # ``count`` counts points. Passing C through would make matplotlib *sum* C
    # (and label the result "count(C)").
    count = agg == "count"
    values = (
        points_df[C].to_numpy(dtype=float) if (C is not None and not count) else None
    )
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
    cbar.set_label("count" if count else f"{agg}({C})")
    if title:
        ax.set_title(title)
    return ax


# -- helpers ----------------------------------------------------------------


def _clean_points(
    data: pd.DataFrame, lat: str, lon: str, required: list[str] | None = None
) -> pd.DataFrame:
    """Drop rows with non-finite coordinates (or ``required`` values), validate
    latitude and wrap longitude into [-180, 180)."""
    out = data.copy()
    out[lat] = pd.to_numeric(out[lat], errors="coerce").astype(float)
    out[lon] = pd.to_numeric(out[lon], errors="coerce").astype(float)
    cols = [lat, lon, *(required or [])]
    finite = np.ones(len(out), dtype=bool)
    for col in cols:
        finite &= np.isfinite(
            pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float)
        )
    n_bad = int((~finite).sum())
    if n_bad:
        warnings.warn(
            f"Dropped {n_bad} of {len(out)} rows with missing or non-finite "
            f"{', '.join(repr(c) for c in cols)} values",
            UserWarning,
            stacklevel=3,
        )
        out = out[finite]
    lat_v = out[lat].to_numpy()
    if lat_v.size and (lat_v.min() < -90 or lat_v.max() > 90):
        raise ValueError(
            f"Latitude column {lat!r} has values outside [-90, 90] "
            f"(min {lat_v.min():g}, max {lat_v.max():g}); are lat/lon swapped?"
        )
    lon_v = out[lon].to_numpy()
    if lon_v.size and (lon_v.min() < -180 or lon_v.max() > 180):
        out[lon] = (lon_v + 180.0) % 360.0 - 180.0
    return out


def _scaled_sizes(
    values: np.ndarray, size_range: tuple[float, float], scale: str = "range"
) -> np.ndarray:
    """Map data values to marker areas (see ``bubble_map(size_scale=...)``)."""
    values = np.asarray(values, dtype=float)
    smin, smax = size_range
    if values.size == 0:
        return values
    if scale == "area":
        peak = float(np.nanmax(np.abs(values)))
        if peak == 0:
            return np.zeros(values.shape)
        return np.abs(values) / peak * smax
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if hi == lo:
        return np.full(values.shape, (smin + smax) / 2.0)
    normed = (values - lo) / (hi - lo)
    return smin + normed * (smax - smin)


def _legend_values(values: np.ndarray, scale: str) -> list[float]:
    """Up to three rounded reference values spanning the data."""
    v = np.abs(values) if scale == "area" else values
    lo, hi = float(np.min(v)), float(np.max(v))
    if scale == "area":
        candidates = [hi / 4.0, hi / 2.0, hi]
    else:
        candidates = [lo, (lo + hi) / 2.0, hi]
    out: list[float] = []
    for c in candidates:
        r = _round_within(c, lo, hi)
        if r > 0 or scale == "range":
            if not out or not np.isclose(r, out[-1]):
                out.append(r)
    return out


def _round_within(value: float, lo: float, hi: float) -> float:
    """Round to two significant figures, stepping back inside ``[lo, hi]``."""
    if value == 0 or not np.isfinite(value):
        return value
    step = 10.0 ** (np.floor(np.log10(abs(value))) - 1)
    r = round(value / step) * step
    if r > hi:
        r -= step
    if r < lo:
        r += step
    if not lo <= r <= hi:
        return value
    return float(f"{r:.12g}")


def _add_size_legend(ax, values, size_range, scale, label, alpha) -> None:
    refs = _legend_values(values, scale)
    if not refs:
        return
    lo, hi = float(np.min(values)), float(np.max(values))
    if scale == "area":
        areas = _scaled_sizes(
            np.array([*refs, np.max(np.abs(values))]), size_range, scale
        )[:-1]
    elif hi == lo:
        areas = np.full(len(refs), (size_range[0] + size_range[1]) / 2.0)
    else:
        areas = size_range[0] + (np.array(refs) - lo) / (hi - lo) * (
            size_range[1] - size_range[0]
        )
    from matplotlib.lines import Line2D

    # Unattached proxy artists (``ax.scatter`` would add empty collections to
    # the axes). Scatter ``s`` is area in pt^2; Line2D ``markersize`` is the
    # diameter in pt, so markersize = sqrt(s).
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            markersize=float(np.sqrt(a)),
            markerfacecolor="#9aa0a6",
            markeredgecolor="white",
            markeredgewidth=0.4,
            alpha=alpha,
        )
        for a in areas
    ]
    ax.legend(
        handles,
        [f"{r:g}" for r in refs],
        title=label,
        loc="lower left",
        frameon=False,
        scatterpoints=1,
        labelspacing=1.2,
        borderpad=1.0,
    )


def _rings(geometry: dict[str, Any]) -> list[list[list[float]]]:
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    if gtype == "Polygon":
        return [coords[0]]
    if gtype == "MultiPolygon":
        return [poly[0] for poly in coords]
    return []


def _bubble_plotly(data, lat, lon, size, color, cmap, title, size_scale="range"):
    from .._optional import require

    go = require("plotly.graph_objects")
    # Plotly marker ``size`` is a diameter: scale areas, then take the root so
    # a value twice as large reads as twice the area (matches matplotlib).
    marker = dict(
        size=(
            np.sqrt(_scaled_sizes(data[size].to_numpy(float), (16, 900), size_scale))
            if size
            else 8
        ),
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
