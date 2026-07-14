"""Country-level choropleth maps.

This is the v0.4 refactor of the v0.3 country-mapping code.  It renders with
matplotlib by default using the bundled simplified geometry -- no optional
dependencies required -- and can auto-resolve raw country names to ISO alpha-3
codes via :class:`riskplot.geo.countries.CountryResolver`.  A ``plotly``
backend is available for interactive output via the ``[plotly]`` extra.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .._optional import require
from .countries import CountryResolver
from .geometry import WorldGeometry, load_world

__all__ = ["choropleth", "compute_breaks"]


def compute_breaks(values: np.ndarray, scheme: str, k: int) -> np.ndarray:
    """Compute class break edges for a binning scheme.

    Parameters
    ----------
    values : numpy.ndarray
        Finite data values to classify.
    scheme : {"quantiles", "equal", "jenks"}
        Binning scheme.
    k : int
        Number of classes.

    Returns
    -------
    numpy.ndarray
        Sorted array of ``k + 1`` break edges spanning the data range.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.array([0.0, 1.0])
    lo, hi = float(values.min()), float(values.max())
    if lo == hi:
        return np.array([lo, hi + 1e-9])
    if scheme == "equal":
        return np.linspace(lo, hi, k + 1)
    if scheme == "quantiles":
        edges = np.quantile(values, np.linspace(0, 1, k + 1))
        return _dedupe_edges(edges, lo, hi)
    if scheme == "jenks":
        return _jenks_breaks(values, k)
    raise ValueError(
        f"Unknown scheme {scheme!r}; expected 'quantiles', 'equal' or 'jenks'"
    )


def choropleth(
    data: pd.DataFrame | pd.Series,
    *,
    location: str = "iso_a3",
    value: str | None = None,
    resolve: bool = True,
    scheme: str = "quantiles",
    k: int = 5,
    cmap: str = "viridis",
    missing_color: str = "#f0f0f0",
    backend: str = "matplotlib",
    ax: Any = None,
    title: str | None = None,
    legend: bool = True,
    edgecolor: str = "#666666",
    linewidth: float = 0.3,
    breaks: np.ndarray | None = None,
):
    """Render a country choropleth.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Values to map.  For a DataFrame, ``location`` and ``value`` name the
        columns.  For a Series, the index supplies locations and the values
        supply the quantity to plot.
    location : str, default "iso_a3"
        Column holding ISO alpha-3 codes, or raw country names when
        ``resolve`` is ``True``.
    value : str, optional
        Column holding the values to plot.  Required for DataFrame input.
    resolve : bool, default True
        Auto-resolve ``location`` to ISO alpha-3 via
        :class:`~riskplot.geo.countries.CountryResolver` when the values are
        not already valid alpha-3 codes.
    scheme : {"quantiles", "equal", "jenks"}, default "quantiles"
        Classification scheme for binning values into colours.
    k : int, default 5
        Number of colour classes.
    cmap : str, default "viridis"
        Matplotlib colormap name.
    missing_color : str, default "#f0f0f0"
        Fill colour for countries with no data.
    backend : {"matplotlib", "plotly"}, default "matplotlib"
        Rendering backend.  ``"plotly"`` requires the ``[plotly]`` extra.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on (matplotlib backend only).
    title : str, optional
        Figure title.
    legend : bool, default True
        Whether to draw a class legend / colourbar.
    edgecolor : str, default "#666666"
        Country border colour (matplotlib backend).
    linewidth : float, default 0.3
        Country border width (matplotlib backend).
    breaks : numpy.ndarray, optional
        Explicit class break edges. When given, ``scheme`` and ``k`` are
        ignored. Useful for rendering several maps on a shared colour scale.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        The axes (matplotlib) or figure (plotly) containing the map.
    """
    frame = _to_frame(data, location, value)
    frame = _resolve_locations(frame, resolve)
    series = frame.dropna(subset=["_iso"]).groupby("_iso")["_value"].mean()

    if backend == "plotly":
        return _choropleth_plotly(series, cmap, missing_color, title)
    if backend == "matplotlib":
        return _choropleth_matplotlib(
            series,
            scheme,
            k,
            cmap,
            missing_color,
            ax,
            title,
            legend,
            edgecolor,
            linewidth,
            breaks,
        )
    raise ValueError(f"Unknown backend {backend!r}; expected 'matplotlib' or 'plotly'")


# -- input handling ---------------------------------------------------------


def _to_frame(
    data: pd.DataFrame | pd.Series, location: str, value: str | None
) -> pd.DataFrame:
    if isinstance(data, pd.Series):
        return pd.DataFrame({"_loc": data.index.astype(str), "_value": data.to_numpy()})
    if location not in data.columns:
        raise KeyError(f"Location column {location!r} not found")
    if value is None:
        raise ValueError("`value` column is required for DataFrame input")
    if value not in data.columns:
        raise KeyError(f"Value column {value!r} not found")
    return pd.DataFrame(
        {"_loc": data[location].astype(str), "_value": data[value].to_numpy()}
    )


def _resolve_locations(frame: pd.DataFrame, resolve: bool) -> pd.DataFrame:
    codes = frame["_loc"].str.strip().str.upper()
    valid = _valid_iso3()
    is_code = codes.isin(valid)
    if bool(is_code.all()):
        frame["_iso"] = codes.where(is_code, other=None)
        return frame
    if not resolve:
        frame["_iso"] = codes.where(is_code, other=None)
        return frame
    resolver = CountryResolver()
    frame["_iso"] = [
        code if in_set else resolver.resolve(raw).iso_a3
        for raw, code, in_set in zip(frame["_loc"], codes, is_code)
    ]
    return frame


def _valid_iso3() -> set[str]:
    from .countries import _iso_index

    return _iso_index()["a3"]


# -- matplotlib backend -----------------------------------------------------


def _choropleth_matplotlib(
    series: pd.Series,
    scheme: str,
    k: int,
    cmap: str,
    missing_color: str,
    ax: Any,
    title: str | None,
    legend: bool,
    edgecolor: str,
    linewidth: float,
    breaks: np.ndarray | None = None,
):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon

    geometry: WorldGeometry = load_world("bundled")
    values = series.to_numpy(dtype=float)
    if breaks is None:
        breaks = compute_breaks(values, scheme, k)
    else:
        breaks = np.asarray(breaks, dtype=float)
    colormap = plt.get_cmap(cmap, max(len(breaks) - 1, 1))

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    patches = []
    facecolors = []
    for feature in geometry.features:
        iso = feature["properties"]["iso_a3"]
        for ring in _polygons(feature["geometry"]):
            patches.append(MplPolygon(ring, closed=True))
            if iso in series.index and np.isfinite(series[iso]):
                idx = _bin_index(float(series[iso]), breaks)
                facecolors.append(colormap(idx))
            else:
                facecolors.append(missing_color)

    collection = PatchCollection(
        patches, facecolors=facecolors, edgecolor=edgecolor, linewidths=linewidth
    )
    ax.add_collection(collection)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title)
    if legend:
        _add_legend(ax, breaks, colormap)
    return ax


def _add_legend(ax, breaks: np.ndarray, colormap) -> None:
    from matplotlib.patches import Patch

    handles = []
    for i in range(len(breaks) - 1):
        label = f"{breaks[i]:.2f} - {breaks[i + 1]:.2f}"
        handles.append(Patch(facecolor=colormap(i), edgecolor="none", label=label))
    ax.legend(
        handles=handles,
        loc="lower left",
        fontsize="small",
        frameon=False,
        title="Value",
    )


def _polygons(geometry: dict[str, Any]) -> list[list[list[float]]]:
    """Yield exterior rings from a GeoJSON Polygon/MultiPolygon geometry."""
    gtype = geometry["type"]
    coords = geometry["coordinates"]
    rings: list[list[list[float]]] = []
    if gtype == "Polygon":
        rings.append(coords[0])
    elif gtype == "MultiPolygon":
        for poly in coords:
            rings.append(poly[0])
    return rings


def _bin_index(value: float, breaks: np.ndarray) -> int:
    idx = int(np.searchsorted(breaks, value, side="right") - 1)
    return int(np.clip(idx, 0, len(breaks) - 2))


# -- plotly backend ---------------------------------------------------------


def _choropleth_plotly(
    series: pd.Series, cmap: str, missing_color: str, title: str | None
):
    go = require("plotly.graph_objects")
    figure = go.Figure(
        data=go.Choropleth(
            locations=list(series.index),
            z=series.to_numpy(dtype=float),
            locationmode="ISO-3",
            colorscale=_plotly_colorscale(cmap),
            marker_line_color="darkgray",
            marker_line_width=0.5,
        )
    )
    figure.update_layout(
        title=title,
        geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
        margin=dict(l=0, r=0, t=40 if title else 0, b=0),
    )
    return figure


def _plotly_colorscale(cmap: str) -> str:
    # Plotly accepts many matplotlib colormap names directly; fall back to a
    # sensible default when it does not.
    known = {"viridis", "plasma", "cividis", "magma", "inferno"}
    return cmap.capitalize() if cmap.lower() in known else "Viridis"


# -- helpers ----------------------------------------------------------------


def _dedupe_edges(edges: np.ndarray, lo: float, hi: float) -> np.ndarray:
    edges = np.unique(edges)
    if edges.size < 2:
        edges = np.array([lo, hi])
    return edges


def _jenks_breaks(values: np.ndarray, k: int) -> np.ndarray:
    """Fisher-Jenks natural-breaks classification.

    A compact dynamic-programming implementation suitable for country-scale
    data (``n`` up to a few hundred, ``k`` small).  Returns ``k + 1`` edges.
    """
    data = np.sort(np.asarray(values, dtype=float))
    n = data.size
    k = min(k, n)
    if k <= 1:
        return np.array([data[0], data[-1]])

    lower_class_limits = np.zeros((n + 1, k + 1), dtype=int)
    variance_combinations = np.full((n + 1, k + 1), np.inf)
    variance_combinations[0, :] = 0.0

    for i in range(1, n + 1):
        sum_ = 0.0
        sum_sq = 0.0
        w = 0
        for m in range(1, i + 1):
            lower = i - m + 1
            val = data[lower - 1]
            w += 1
            sum_ += val
            sum_sq += val * val
            variance = sum_sq - (sum_ * sum_) / w
            i4 = lower - 1
            if i4 != 0:
                for j in range(2, k + 1):
                    candidate = variance + variance_combinations[i4, j - 1]
                    if variance_combinations[i, j] >= candidate:
                        lower_class_limits[i, j] = lower
                        variance_combinations[i, j] = candidate
        lower_class_limits[i, 1] = 1
        variance_combinations[i, 1] = variance

    breaks = np.zeros(k + 1)
    breaks[k] = data[-1]
    breaks[0] = data[0]
    kk = n
    for j in range(k, 1, -1):
        idx = lower_class_limits[kk, j] - 2
        breaks[j - 1] = data[idx]
        kk = lower_class_limits[kk, j] - 1
    return _dedupe_edges(breaks, float(data[0]), float(data[-1]))
