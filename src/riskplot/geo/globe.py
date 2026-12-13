"""Interactive globe plots using Plotly.

The :class:`GlobeRiskPlot` class and the :func:`country_risk_globe` /
:func:`trade_flow_globe` helpers are the v0.3 globe implementation, relocated
from ``riskplot.globe``.  The module also exposes the v0.4 :func:`globe`
functional API.

Every entry point resolves raw country names (``"United States"``,
``"Deutschland"`` ...) to ISO alpha-3 codes before handing them to Plotly,
whose ``ISO-3`` location mode silently draws nothing for anything else.
Locations that cannot be resolved, and rows with non-finite values, are
dropped with a :class:`UserWarning` instead of vanishing from the map.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..base import ColorScheme

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAS_PLOTLY = True
    PlotlyFig = go.Figure
except ImportError:
    HAS_PLOTLY = False
    go = None
    px = None
    PlotlyFig = type("Figure", (), {})


# -- shared helpers -----------------------------------------------------------

_MAX_EXAMPLES = 5


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def resolve_iso3(locations, *, resolve: bool = True) -> list:
    """Map raw location labels to ISO alpha-3 codes (``None`` if unresolved).

    Values that are already valid ISO alpha-3 codes (any case, surrounding
    whitespace ignored) are kept as-is.  When ``resolve`` is true, anything
    else is passed through :class:`~riskplot.geo.countries.CountryResolver`
    (aliases, official names, fuzzy matching).  ``None``/NaN never resolve.

    Parameters
    ----------
    locations : iterable
        Raw country labels.
    resolve : bool, default True
        Whether to resolve non-ISO labels.  When false, non-ISO labels map to
        ``None``.

    Returns
    -------
    list of str or None
        One entry per input, in order.
    """
    from .countries import CountryResolver, _iso_index

    valid = _iso_index()["a3"]
    resolver = None
    out: list = []
    cache: dict = {}
    for raw in locations:
        if _is_missing(raw):
            out.append(None)
            continue
        text = str(raw)
        if text in cache:
            out.append(cache[text])
            continue
        code = text.strip().upper()
        if code not in valid:
            if resolve:
                if resolver is None:
                    resolver = CountryResolver()
                code = resolver.resolve(text).iso_a3
            else:
                code = None
        cache[text] = code
        out.append(code)
    return out


def _examples(values) -> str:
    values = list(dict.fromkeys(str(v) for v in values))
    shown = ", ".join(repr(v) for v in values[:_MAX_EXAMPLES])
    if len(values) > _MAX_EXAMPLES:
        shown += f", ... (+{len(values) - _MAX_EXAMPLES} more)"
    return shown


def _prepare_locations(
    locations, values, *, resolve: bool = True, what: str = "value"
) -> tuple[list, np.ndarray, list]:
    """Resolve locations, drop unresolved / non-finite rows with a warning.

    Returns ``(iso_codes, values, original_labels)`` for the kept rows.
    """
    labels = list(locations)
    vals = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    if len(labels) != len(vals):
        raise ValueError(
            f"locations and values differ in length ({len(labels)} vs {len(vals)})"
        )
    iso = resolve_iso3(labels, resolve=resolve)

    unresolved = [lab for lab, code in zip(labels, iso) if code is None]
    if unresolved:
        warnings.warn(
            f"{len(unresolved)} location(s) could not be resolved to an ISO "
            f"alpha-3 code and were dropped: {_examples(unresolved)}",
            UserWarning,
            stacklevel=3,
        )
    keep = np.array([code is not None for code in iso], dtype=bool)
    bad_value = keep & ~np.isfinite(vals)
    if bad_value.any():
        warnings.warn(
            f"{int(bad_value.sum())} row(s) with a missing or non-finite {what} "
            "were dropped",
            UserWarning,
            stacklevel=3,
        )
    keep &= np.isfinite(vals)

    kept_iso = [code for code, k in zip(iso, keep) if k]
    dupes = pd.Series(kept_iso)
    dupes = dupes[dupes.duplicated()].unique().tolist()
    if dupes:
        warnings.warn(
            f"several rows resolve to the same country ({_examples(dupes)}); "
            "Plotly draws only the last one -- aggregate first",
            UserWarning,
            stacklevel=3,
        )
    kept_labels = [str(lab) for lab, k in zip(labels, keep) if k]
    return kept_iso, vals[keep], kept_labels


def _pretty(name: str) -> str:
    return str(name).replace("_", " ").strip().title()


# -- v0.3 class API -----------------------------------------------------------


class GlobeRiskPlot:
    """Interactive globe for geographic risk data."""

    def __init__(self):
        if not HAS_PLOTLY:
            raise ImportError("Plotly required. Install with: pip install plotly")
        self.fig = None

    def plot(
        self,
        data,
        country="country",
        value="value",
        risk=None,
        title="Global Risk Distribution",
        color_scale="RdYlGn_r",
        resolve=True,
        **kwargs,
    ):
        """Create globe visualization.

        Country labels may be ISO alpha-3 codes or raw names; names are
        resolved (``resolve=True``).  Unresolvable countries and rows with a
        missing/non-finite value are dropped with a warning.  Optional keyword
        arguments: ``colorbar_title``, ``center_lon``, ``center_lat``,
        ``zmin``, ``zmax``, ``width``, ``height``.  ``risk`` is accepted for
        backward compatibility and ignored.
        """
        required = [country, value]
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        iso, z, labels = _prepare_locations(data[country], data[value], resolve=resolve)

        choropleth_kw = dict(
            locations=iso,
            z=z,
            locationmode="ISO-3",
            colorscale=color_scale,
            autocolorscale=False,
            text=labels,
            marker_line_color="darkgray",
            marker_line_width=0.5,
            colorbar_title=kwargs.get("colorbar_title", _pretty(value)),
        )
        for key in ("zmin", "zmax"):
            if kwargs.get(key) is not None:
                choropleth_kw[key] = kwargs[key]

        # Create choropleth map
        fig = go.Figure(data=go.Choropleth(**choropleth_kw))

        # Update layout for globe projection
        fig.update_layout(
            title=dict(text=title, x=0.5, font=dict(size=16)),
            geo=dict(
                showframe=False,
                showcoastlines=True,
                projection_type="orthographic",
                projection_rotation=dict(
                    lon=kwargs.get("center_lon", 0), lat=kwargs.get("center_lat", 0)
                ),
                bgcolor="rgba(0,0,0,0)",
                showlakes=True,
                lakecolor="lightblue",
                showocean=True,
                oceancolor="lightblue",
            ),
            width=kwargs.get("width", 800),
            height=kwargs.get("height", 600),
            margin=dict(l=0, r=0, t=50, b=0),
        )

        self.fig = fig
        return fig

    def plot_connections(
        self,
        data,
        src_country="source_country",
        tgt_country="target_country",
        strength="strength",
        src_lat="source_lat",
        src_lon="source_lon",
        tgt_lat="target_lat",
        tgt_lon="target_lon",
        title="Global Risk Connections",
        **kwargs,
    ):
        """Create globe with connections between countries.

        Line width (1-5 px) and colour tier (green / orange / red above 0.4 /
        0.7) follow ``strength``.  Strengths already in ``[0, 1]`` are used
        as-is; larger strengths are scaled by the largest absolute strength
        so that e.g. trade volumes in dollars still give 1-5 px lines.  Rows
        with a missing strength or coordinate are dropped with a warning.
        Both source and target countries are marked.
        """
        required = [src_country, tgt_country, strength, src_lat, src_lon]
        required += [tgt_lat, tgt_lon]
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        numeric = data[[strength, src_lat, src_lon, tgt_lat, tgt_lon]].apply(
            pd.to_numeric, errors="coerce"
        )
        finite = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
        if not finite.all():
            warnings.warn(
                f"{int((~finite).sum())} connection(s) with a missing or "
                "non-finite strength/coordinate were dropped",
                UserWarning,
                stacklevel=2,
            )
        rows = data.loc[finite].copy()
        rows[[strength, src_lat, src_lon, tgt_lat, tgt_lon]] = numeric.loc[finite]

        s = rows[strength].to_numpy(dtype=float)
        scale = max(1.0, float(np.max(np.abs(s)))) if len(s) else 1.0
        norm = np.abs(s) / scale

        fig = go.Figure()

        # Add connection lines
        for (_, row), level in zip(rows.iterrows(), norm):
            fig.add_trace(
                go.Scattergeo(
                    lon=[row[src_lon], row[tgt_lon]],
                    lat=[row[src_lat], row[tgt_lat]],
                    mode="lines",
                    line=dict(
                        width=max(1.0, level * 5),
                        color=(
                            "red"
                            if level > 0.7
                            else "orange" if level > 0.4 else "green"
                        ),
                    ),
                    opacity=0.6,
                    showlegend=False,
                    hoverinfo="text",
                    text=f"{row[src_country]} → {row[tgt_country]}<br>Strength: {row[strength]:.2f}",
                )
            )

        # One marker per distinct country on each side.
        for cty, lat, lon, name, color in (
            (src_country, src_lat, src_lon, "Source Countries", "blue"),
            (tgt_country, tgt_lat, tgt_lon, "Target Countries", "purple"),
        ):
            points = rows[[cty, lat, lon]].drop_duplicates(subset=[cty])
            fig.add_trace(
                go.Scattergeo(
                    lon=points[lon],
                    lat=points[lat],
                    text=points[cty],
                    mode="markers",
                    marker=dict(size=8, color=color, sizemode="diameter"),
                    name=name,
                )
            )

        # Update layout
        fig.update_layout(
            title=dict(text=title, x=0.5, font=dict(size=16)),
            geo=dict(
                projection_type="orthographic",
                showland=True,
                landcolor="lightgray",
                showocean=True,
                oceancolor="lightblue",
                showlakes=True,
                lakecolor="lightblue",
                showframe=False,
                showcoastlines=True,
            ),
            width=kwargs.get("width", 800),
            height=kwargs.get("height", 600),
            margin=dict(l=0, r=0, t=50, b=0),
        )

        self.fig = fig
        return fig

    def plot_time_series(
        self,
        data: pd.DataFrame,
        country_col: str = "country",
        value_col: str = "value",
        time_col: str = "date",
        title: str = "Global Risk Over Time",
        resolve: bool = True,
        **kwargs,
    ):
        """
        Create an animated globe showing risk evolution over time.

        Frames are played in chronological order (sorted by ``time_col``,
        not by first appearance) and share one colour range -- the finite
        min/max over all frames unless ``range_color`` is given -- so a colour
        means the same value in every frame.

        Parameters
        ----------
        data : pd.DataFrame
            DataFrame containing time series data
        country_col : str
            Column name for countries (ISO alpha-3 codes or raw names)
        value_col : str
            Column name for values
        time_col : str
            Column name for time periods
        title : str
            Plot title
        resolve : bool, default True
            Resolve raw country names to ISO alpha-3 codes.
        **kwargs
            ``width``, ``height``, ``center_lon`` and ``center_lat`` style the
            globe; anything else is forwarded to
            :func:`plotly.express.choropleth` (e.g. ``range_color``,
            ``color_continuous_scale``, ``hover_name``).

        Returns
        -------
        fig : plotly.graph_objects.Figure
            Plotly figure object with animation
        """
        missing = [
            c for c in (country_col, value_col, time_col) if c not in data.columns
        ]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        layout_kw = {
            k: kwargs.pop(k)
            for k in ("width", "height", "center_lon", "center_lat")
            if k in kwargs
        }

        frame = data.copy()
        frame["_iso3"] = resolve_iso3(frame[country_col], resolve=resolve)
        frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
        unresolved = frame.loc[frame["_iso3"].isna(), country_col]
        if len(unresolved):
            warnings.warn(
                f"{len(unresolved)} row(s) whose location could not be resolved "
                f"to an ISO alpha-3 code were dropped: {_examples(unresolved)}",
                UserWarning,
                stacklevel=2,
            )
        frame = frame[frame["_iso3"].notna()]
        frame = frame.sort_values(time_col, kind="stable")
        if pd.api.types.is_datetime64_any_dtype(frame[time_col]):
            # Plotly frame names must be strings; keep the sorted order.
            frame[time_col] = frame[time_col].dt.strftime("%Y-%m-%d")

        finite = frame[value_col][np.isfinite(frame[value_col])]
        if "range_color" not in kwargs and len(finite):
            kwargs["range_color"] = (float(finite.min()), float(finite.max()))
        kwargs.setdefault("color_continuous_scale", "RdYlGn_r")
        kwargs.setdefault("hover_name", country_col)

        # Create animated choropleth
        fig = px.choropleth(
            frame,
            locations="_iso3",
            locationmode="ISO-3",
            color=value_col,
            animation_frame=time_col,
            title=title,
            **kwargs,
        )

        # Update layout for globe
        fig.update_layout(
            geo=dict(
                projection_type="orthographic",
                projection_rotation=dict(
                    lon=layout_kw.get("center_lon", 0),
                    lat=layout_kw.get("center_lat", 0),
                ),
                showframe=False,
                showcoastlines=True,
                showlakes=True,
                lakecolor="lightblue",
                showocean=True,
                oceancolor="lightblue",
            ),
            width=layout_kw.get("width", 800),
            height=layout_kw.get("height", 600),
        )

        self.fig = fig
        return fig

    def add_markers(
        self,
        locations: pd.DataFrame,
        lat_col: str = "latitude",
        lon_col: str = "longitude",
        text_col: str = "text",
        size_col: str | None = None,
        color_col: str | None = None,
    ) -> None:
        """
        Add markers to existing globe plot.

        Rows with a missing/non-finite latitude or longitude are dropped with a
        warning.  Marker diameter is ``10 * size``; missing or negative sizes
        are drawn at diameter 0 (hidden) with a warning rather than making
        Plotly raise.

        Parameters
        ----------
        locations : pd.DataFrame
            DataFrame with location data
        lat_col : str
            Column name for latitude
        lon_col : str
            Column name for longitude
        text_col : str
            Column name for marker text
        size_col : str, optional
            Column name for marker sizes
        color_col : str, optional
            Column name for marker colors
        """
        if self.fig is None:
            raise ValueError("No figure available. Call plot() first.")

        lat = pd.to_numeric(locations[lat_col], errors="coerce").to_numpy(float)
        lon = pd.to_numeric(locations[lon_col], errors="coerce").to_numpy(float)
        ok = np.isfinite(lat) & np.isfinite(lon)
        if not ok.all():
            warnings.warn(
                f"{int((~ok).sum())} marker(s) with missing coordinates were dropped",
                UserWarning,
                stacklevel=2,
            )
        locations = locations.loc[ok]

        if size_col:
            size = pd.to_numeric(locations[size_col], errors="coerce").to_numpy(float)
            bad = ~np.isfinite(size) | (size < 0)
            if bad.any():
                warnings.warn(
                    f"{int(bad.sum())} marker(s) with a missing or negative "
                    f"{size_col!r} were hidden (size 0)",
                    UserWarning,
                    stacklevel=2,
                )
            marker_size = np.where(bad, 0.0, size) * 10
        else:
            marker_size = 8

        marker_config = dict(
            size=marker_size,
            color=locations[color_col] if color_col else "red",
            sizemode="diameter",
        )

        self.fig.add_trace(
            go.Scattergeo(
                lon=lon[ok],
                lat=lat[ok],
                text=locations[text_col] if text_col in locations else None,
                mode="markers",
                marker=marker_config,
                showlegend=True,
                name="Risk Markers",
            )
        )

    def save_html(self, filename: str) -> None:
        """Save the interactive plot as HTML."""
        if self.fig is None:
            raise ValueError("No figure to save. Call plot() first.")
        self.fig.write_html(filename)

    def show(self) -> None:
        """Display the interactive plot."""
        if self.fig is None:
            raise ValueError("No figure to show. Call plot() first.")
        self.fig.show()


def country_risk_globe(
    data,
    country="country",
    risk="risk_score",
    title="Global Country Risk Distribution",
    **kwargs,
):
    """Country risk globe."""
    globe_plot = GlobeRiskPlot()
    return globe_plot.plot(
        data, country=country, value=risk, title=title, color_scale="RdYlGn_r", **kwargs
    )


def trade_flow_globe(
    data,
    source="source_country",
    target="target_country",
    volume="trade_volume",
    title="Global Trade Flow Risks",
    **kwargs,
):
    """Trade flow globe."""
    globe_plot = GlobeRiskPlot()

    # Aggregate trade volumes by country
    source_agg = data.groupby(source)[volume].sum().reset_index()
    source_agg.columns = ["country", "total_volume"]

    target_agg = data.groupby(target)[volume].sum().reset_index()
    target_agg.columns = ["country", "total_volume"]

    # Combine and aggregate
    combined = (
        pd.concat([source_agg, target_agg])
        .groupby("country")["total_volume"]
        .sum()
        .reset_index()
    )

    return globe_plot.plot(
        combined,
        country="country",
        value="total_volume",
        title=title,
        colorbar_title="Trade Volume",
        **kwargs,
    )


def globe(
    data: pd.DataFrame | pd.Series,
    *,
    location: str = "iso_a3",
    value: str | None = None,
    resolve: bool = True,
    projection: str = "orthographic",
    cmap: str = "Viridis",
    title: str | None = None,
    **kwargs,
):
    """Render an interactive 3D globe choropleth.

    The v0.4 functional entry point for globe maps.  Raw country names are
    auto-resolved to ISO alpha-3 codes via
    :class:`~riskplot.geo.countries.CountryResolver`; each row is resolved
    on its own, so a mix of codes and names works.  Locations that cannot be
    resolved and rows with a missing/non-finite value are dropped with a
    :class:`UserWarning` (previously they silently disappeared from the map),
    as are duplicate countries flagged.  Hover text shows the original label.

    Parameters
    ----------
    data : pandas.DataFrame or pandas.Series
        Values to map.  For a Series, the index supplies locations.
    location : str, default "iso_a3"
        Column of ISO alpha-3 codes, or raw country names when ``resolve``.
    value : str, optional
        Column of values to plot (required for DataFrame input).
    resolve : bool, default True
        Auto-resolve raw country names to ISO alpha-3 codes.  When false,
        anything that is not an ISO alpha-3 code is dropped (with a warning).
    projection : str, default "orthographic"
        Plotly geo projection type.
    cmap : str, default "Viridis"
        Plotly colourscale name.
    title : str, optional
        Figure title.
    **kwargs
        Optional styling:

        - ``zmin`` / ``zmax`` -- fix the colour range (e.g. to compare maps).
        - ``zmid`` -- centre a diverging colourscale.
        - ``colorbar_title`` -- colour bar title (default: the value name).
        - ``center`` -- ``(lon, lat)`` the globe is rotated to face.

        Unknown keywords raise :class:`TypeError`.

    Returns
    -------
    plotly.graph_objects.Figure
        The interactive globe figure.

    Raises
    ------
    ImportError
        If the ``[plotly]`` extra is not installed.
    """
    from .._optional import require

    go_mod = require("plotly.graph_objects")

    allowed = {"zmin", "zmax", "zmid", "colorbar_title", "center"}
    unknown = sorted(set(kwargs) - allowed)
    if unknown:
        raise TypeError(
            f"globe() got unexpected keyword argument(s): {unknown}; "
            f"supported: {sorted(allowed)}"
        )

    if isinstance(data, pd.Series):
        raw_locs = list(data.index)
        raw_vals = data.to_numpy()
        default_bar = data.name
    else:
        if value is None:
            raise ValueError("`value` column is required for DataFrame input")
        missing = [c for c in (location, value) if c not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        raw_locs = list(data[location])
        raw_vals = data[value].to_numpy()
        default_bar = value

    iso, vals, labels = _prepare_locations(raw_locs, raw_vals, resolve=resolve)

    trace_kw = dict(
        locations=iso,
        z=vals,
        text=labels,
        hovertemplate="%{text} (%{location})<br>%{z}<extra></extra>",
        locationmode="ISO-3",
        colorscale=cmap,
        marker_line_color="darkgray",
        marker_line_width=0.5,
    )
    for key in ("zmin", "zmax", "zmid"):
        if kwargs.get(key) is not None:
            trace_kw[key] = kwargs[key]
    bar_title = kwargs.get("colorbar_title")
    if bar_title is None and default_bar is not None:
        bar_title = str(default_bar)
    if bar_title is not None:
        trace_kw["colorbar_title"] = bar_title

    geo = dict(
        showframe=False,
        showcoastlines=True,
        projection_type=projection,
    )
    if kwargs.get("center") is not None:
        lon, lat = kwargs["center"]
        geo["projection_rotation"] = dict(lon=float(lon), lat=float(lat))

    figure = go_mod.Figure(data=go_mod.Choropleth(**trace_kw))
    figure.update_layout(
        title=title,
        geo=geo,
        margin=dict(l=0, r=0, t=40 if title else 0, b=0),
    )
    return figure
