"""Value-scaled cartograms.

Cartograms distort country geometry so that area encodes a value.  The
Dorling method is implemented: each country becomes a circle whose *area* is
proportional to its value, placed at the country's centroid and then nudged
apart until circles no longer overlap.  It uses the bundled geometry and needs
no optional dependencies.  The contiguous (shape-preserving) method is still
scaffolded.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .choropleth import _polygons, _resolve_locations, _to_frame
from .geometry import load_world

__all__ = ["cartogram", "dorling_layout", "country_centroids"]


def country_centroids() -> pd.DataFrame:
    """Return an anchor point per country in the bundled geometry.

    The anchor is the area-weighted centroid (in lon/lat degrees) of the
    country's *largest* polygon, so overseas territories (e.g. French Guiana
    for France) do not drag the anchor into the ocean.

    Returns
    -------
    pandas.DataFrame
        Indexed by ISO alpha-3 code with ``lon`` and ``lat`` columns.
    """
    rows = {}
    for feature in load_world("bundled").features:
        iso = feature["properties"]["iso_a3"]
        best = None
        for ring in _polygons(feature["geometry"]):
            area, cx, cy = _ring_centroid(np.asarray(ring, dtype=float))
            if best is None or area > best[0]:
                best = (area, cx, cy)
        if best is not None:
            rows[iso] = (best[1], best[2])
    return pd.DataFrame.from_dict(rows, orient="index", columns=["lon", "lat"])


def _ring_centroid(ring: np.ndarray) -> tuple[float, float, float]:
    """Shoelace area and centroid of a closed or open polygon ring."""
    x, y = ring[:, 0], ring[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2.0
    if abs(a) < 1e-12:
        return 0.0, float(x.mean()), float(y.mean())
    cx = ((x + x1) * cross).sum() / (6.0 * a)
    cy = ((y + y1) * cross).sum() / (6.0 * a)
    return abs(float(a)), float(cx), float(cy)


def dorling_layout(
    values: pd.Series,
    *,
    max_radius: float = 12.0,
    iterations: int = 500,
    padding: float = 0.3,
    attraction: float = 0.05,
) -> pd.DataFrame:
    """Compute a non-overlapping Dorling circle layout.

    Parameters
    ----------
    values : pandas.Series
        Non-negative values indexed by ISO alpha-3 code.  Codes without
        bundled geometry are dropped with a warning.
    max_radius : float, default 12.0
        Radius (degrees) of the circle for the largest value.  Circle *area*
        is proportional to value, so radius scales with ``sqrt(value)``.
    iterations : int, default 500
        Maximum relaxation steps.  Stops early once nothing overlaps.
    padding : float, default 0.3
        Minimum gap (degrees) kept between neighbouring circles.
    attraction : float, default 0.05
        Fraction of the displacement back toward each circle's anchor applied
        per step; higher keeps circles closer to their true location.

    Returns
    -------
    pandas.DataFrame
        Indexed by ISO code with ``value``, ``r``, ``x``, ``y`` (final
        position) and ``lon``/``lat`` (anchor) columns.
    """
    if max_radius <= 0:
        raise ValueError("max_radius must be positive")
    if iterations < 0:
        raise ValueError("iterations must be >= 0")
    values = pd.Series(values, dtype=float)
    if (values < 0).any():
        bad = list(values[values < 0].index[:5])
        raise ValueError(
            "Cartogram values must be non-negative (area encodes value); got "
            f"negative values for {bad}"
        )

    anchors = country_centroids()
    missing = [code for code in values.index if code not in anchors.index]
    if missing:
        warnings.warn(
            f"No bundled geometry for {len(missing)} location(s), dropped: "
            f"{missing[:10]}",
            UserWarning,
            stacklevel=2,
        )
    values = values[values.index.isin(anchors.index)]
    layout = anchors.loc[values.index].copy()
    layout.insert(0, "value", values.to_numpy())
    vmax = float(values.max()) if len(values) else 0.0
    if vmax > 0:
        layout["r"] = max_radius * np.sqrt(layout["value"].to_numpy() / vmax)
    else:
        layout["r"] = 0.0

    pos = layout[["lon", "lat"]].to_numpy(dtype=float).copy()
    anchor = pos.copy()
    r = layout["r"].to_numpy(dtype=float)
    n = len(r)
    if n > 1 and iterations > 0:
        # Deterministic tiny offsets so coincident anchors can separate.
        jitter = np.linspace(-1e-3, 1e-3, n)
        pos += np.column_stack([jitter, jitter[::-1]])
        need = r[:, None] + r[None, :] + padding
        active = (r[:, None] > 0) & (r[None, :] > 0)
        np.fill_diagonal(active, False)
        for step in range(iterations):
            delta = pos[:, None, :] - pos[None, :, :]
            dist = np.sqrt((delta**2).sum(axis=-1))
            overlap = np.clip(np.where(active, need - dist, 0.0), 0.0, None)
            if not (overlap > 1e-6).any():
                break
            safe = np.where(dist > 1e-12, dist, 1.0)
            unit = delta / safe[..., None]
            # Smaller circles move more than larger ones.
            weight = r[None, :] / np.maximum(r[:, None] + r[None, :], 1e-12)
            pos += (unit * (overlap * weight)[..., None]).sum(axis=1)
            # Anneal the pull toward anchors so crowded regions can settle.
            pos += attraction * (1.0 - step / iterations) * (anchor - pos)
    layout["x"] = pos[:, 0]
    layout["y"] = pos[:, 1]
    return layout[["value", "r", "x", "y", "lon", "lat"]]


def cartogram(
    data: pd.DataFrame | pd.Series,
    *,
    location: str = "iso_a3",
    value: str | None = None,
    resolve: bool = True,
    method: str = "dorling",
    ax: Any = None,
    cmap: str = "viridis",
    max_radius: float = 12.0,
    iterations: int = 500,
    padding: float = 0.3,
    basemap: bool = True,
    labels: bool | int = True,
    colorbar: bool = True,
    title: str | None = None,
    edgecolor: str = "white",
    **kwargs,
):
    """Render a value-scaled cartogram.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Values to map.  A Series is indexed by location.
    location : str, default "iso_a3"
        Column of ISO alpha-3 codes, or raw names when ``resolve``.
    value : str, optional
        Column of non-negative values used to scale geometry (required for
        DataFrame input).  Duplicate locations are summed.
    resolve : bool, default True
        Auto-resolve raw country names to ISO alpha-3 codes.
    method : {"dorling", "contiguous"}, default "dorling"
        Cartogram algorithm.  Only ``"dorling"`` is implemented.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    cmap : str, default "viridis"
        Colormap for circle fill (by value).
    max_radius, iterations, padding
        Passed to :func:`dorling_layout`.
    basemap : bool, default True
        Draw faint country outlines underneath for orientation.
    labels : bool or int, default True
        Label circles with their ISO code.  ``True`` labels the 15 largest
        circles; an int labels that many; ``False``/``0`` disables labels.
    colorbar : bool, default True
        Add a colourbar for the fill scale.
    title : str, optional
        Axes title.
    edgecolor : str, default "white"
        Circle outline colour.
    **kwargs
        Extra keyword arguments passed to :class:`matplotlib.patches.Circle`.

    Returns
    -------
    matplotlib.axes.Axes
        The axes; the computed layout is attached as ``ax.cartogram_layout``.

    Raises
    ------
    NotImplementedError
        For ``method="contiguous"``.
    ValueError
        For unknown methods, negative values, or no drawable locations.
    """
    if method == "contiguous":
        raise NotImplementedError(
            "TODO(Phase 3): contiguous (shape-preserving) cartograms are not "
            "implemented yet; use method='dorling'."
        )
    if method != "dorling":
        raise ValueError(
            f"Unknown method {method!r}; expected 'dorling' or 'contiguous'"
        )

    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Circle
    from matplotlib.patches import Polygon as MplPolygon

    frame = _to_frame(data, location, value)
    frame["_value"] = pd.to_numeric(frame["_value"], errors="coerce")
    frame = _resolve_locations(frame, resolve)
    unresolved = frame["_iso"].isna()
    if unresolved.any():
        warnings.warn(
            f"{int(unresolved.sum())} location(s) could not be resolved and "
            f"were dropped: {list(frame.loc[unresolved, '_loc'][:10])}",
            UserWarning,
            stacklevel=2,
        )
    frame = frame[~unresolved]
    finite = np.isfinite(frame["_value"].to_numpy(dtype=float))
    if not finite.all():
        warnings.warn(
            f"{int((~finite).sum())} row(s) with missing/non-finite values "
            "were dropped",
            UserWarning,
            stacklevel=2,
        )
    series = frame[finite].groupby("_iso")["_value"].sum()
    layout = dorling_layout(
        series, max_radius=max_radius, iterations=iterations, padding=padding
    )
    if layout.empty:
        raise ValueError("No locations with bundled geometry to draw")

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    if basemap:
        rings = [
            MplPolygon(ring, closed=True)
            for feature in load_world("bundled").features
            for ring in _polygons(feature["geometry"])
        ]
        ax.add_collection(
            PatchCollection(
                rings,
                facecolor="#f4f4f4",
                edgecolor="#d0d0d0",
                linewidths=0.3,
                zorder=0,
            )
        )

    colormap = plt.get_cmap(cmap)
    vmin, vmax = float(layout["value"].min()), float(layout["value"].max())
    norm = Normalize(vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1.0)
    order = layout[layout["r"] > 0].sort_values("r", ascending=False)
    for _, row in order.iterrows():
        ax.add_patch(
            Circle(
                (row["x"], row["y"]),
                row["r"],
                facecolor=colormap(norm(row["value"])),
                edgecolor=edgecolor,
                linewidth=0.6,
                zorder=2,
                **kwargs,
            )
        )

    n_labels = 15 if labels is True else int(labels or 0)
    for iso, row in order.head(n_labels).iterrows():
        red, green, blue, _ = colormap(norm(row["value"]))
        luminance = 0.299 * red + 0.587 * green + 0.114 * blue
        ax.text(
            row["x"],
            row["y"],
            iso,
            ha="center",
            va="center",
            fontsize=max(5.0, min(10.0, row["r"] * 0.9)),
            color="white" if luminance < 0.5 else "black",
            zorder=3,
        )

    ax.set_xlim(
        min(-180.0, float((layout["x"] - layout["r"]).min()) - 1),
        max(180.0, float((layout["x"] + layout["r"]).max()) + 1),
    )
    ax.set_ylim(
        min(-90.0, float((layout["y"] - layout["r"]).min()) - 1),
        max(90.0, float((layout["y"] + layout["r"]).max()) + 1),
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if colorbar:
        mappable = ScalarMappable(norm=norm, cmap=colormap)
        mappable.set_array([])
        ax.figure.colorbar(mappable, ax=ax, shrink=0.6, label=value or "Value")
    if title:
        ax.set_title(title)
    ax.cartogram_layout = layout
    return ax
