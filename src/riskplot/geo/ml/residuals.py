"""Residual maps for spatially-indexed model diagnostics.

These take plain arrays/Series -- ``y_true``, ``y_pred`` -- plus a per-sample
geographic key, aggregate by region, and render choropleths.  No model object
is ever required.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from ..choropleth import choropleth, compute_breaks

__all__ = [
    "residual_choropleth",
    "pred_vs_actual_maps",
    "residual_summary",
    "centered_breaks",
]

_AGG = {"mean", "median", "sum", "max", "min"}
_STATS = {"residual", "t"}


def _pairs(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and align ``y_true``/``y_pred``/``geo``; drop unusable rows.

    Rows where either value is non-finite or the geographic key is missing are
    dropped *jointly* (with a warning), so actual and predicted aggregates are
    always computed over the same samples.
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    g = np.asarray(geo, dtype=object).ravel()
    if not (yt.size == yp.size == g.size):
        raise ValueError(
            "y_true, y_pred and geo must have the same length "
            f"(got {yt.size}, {yp.size}, {g.size})"
        )
    keep = np.isfinite(yt) & np.isfinite(yp) & ~pd.isna(g)
    dropped = int(keep.size - keep.sum())
    if dropped:
        warnings.warn(
            f"dropped {dropped} of {keep.size} rows with non-finite y_true/y_pred "
            "or a missing geographic key",
            stacklevel=3,
        )
    if not keep.any():
        raise ValueError("no rows with finite y_true, y_pred and a geographic key")
    return yt[keep], yp[keep], g[keep]


def _aggregate(values: np.ndarray, geo: pd.Series, agg: str) -> pd.Series:
    if agg not in _AGG:
        raise ValueError(f"Unknown agg {agg!r}; expected one of {sorted(_AGG)}")
    frame = pd.DataFrame(
        {"geo": np.asarray(geo).ravel(), "value": np.asarray(values, dtype=float)}
    )
    return frame.groupby("geo")["value"].agg(agg)


def residual_summary(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
) -> pd.DataFrame:
    """Per-region residual statistics (``residual = y_true - y_pred``).

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values, aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key.

    Returns
    -------
    pandas.DataFrame
        Indexed by region with columns ``n``, ``mean``, ``median``, ``std``
        (sample, ``ddof=1``), ``rmse``, ``mae`` and ``t`` -- the one-sample
        t-statistic of the mean residual (``mean / (std / sqrt(n))``), i.e. how
        many standard errors the regional bias is from zero. ``t`` is ``nan``
        for regions with fewer than two samples, and ``+/-inf`` when every
        residual in a region is the same non-zero value.
    """
    yt, yp, g = _pairs(y_true, y_pred, geo)
    r = yt - yp
    frame = pd.DataFrame({"geo": g, "r": r, "r2": r**2, "ar": np.abs(r)})
    grouped = frame.groupby("geo")
    out = pd.DataFrame(
        {
            "n": grouped["r"].size(),
            "mean": grouped["r"].mean(),
            "median": grouped["r"].median(),
            "std": grouped["r"].std(ddof=1),
            "rmse": np.sqrt(grouped["r2"].mean()),
            "mae": grouped["ar"].mean(),
        }
    )
    se = out["std"] / np.sqrt(out["n"])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = out["mean"] / se
    t[(se == 0) & (out["mean"] == 0)] = 0.0
    t[out["n"] < 2] = np.nan
    out["t"] = t
    return out


def centered_breaks(
    values: np.ndarray, scheme: str = "quantiles", k: int = 7, center: float = 0.0
) -> np.ndarray:
    """Class breaks symmetric about ``center``, for diverging colormaps.

    Ordinary quantile/jenks breaks over signed data put the colormap's neutral
    midpoint wherever the *median class* happens to fall, so with a diverging
    map such as ``RdBu_r`` a region with a negative residual can be drawn red.
    These breaks are mirrored around ``center``: the ``scheme`` is applied to
    ``|values - center|`` and reflected, so equal colours on either side of the
    midpoint mean equal-magnitude deviations of opposite sign.

    With an even ``k``, ``center`` is a break edge. With an odd ``k`` the middle
    class straddles ``center`` and takes the colormap's neutral colour.

    Parameters
    ----------
    values : numpy.ndarray
        Data values (non-finite values are ignored).
    scheme : {"quantiles", "equal", "jenks"}, default "quantiles"
        Scheme applied to the absolute deviations.
    k : int, default 7
        Total number of classes (``>= 2``). Fewer may be returned when the
        data has too few distinct magnitudes.
    center : float, default 0.0
        Value mapped to the colormap's midpoint.

    Returns
    -------
    numpy.ndarray
        Strictly increasing break edges, symmetric about ``center``.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2 for centered breaks, got {k}")
    v = np.asarray(values, dtype=float)
    dev = np.abs(v[np.isfinite(v)] - center)
    half = k // 2 if k % 2 == 0 else (k + 1) // 2
    pos = compute_breaks(dev, scheme, half).astype(float)
    pos[0] = 0.0
    pos = np.unique(pos)
    if pos.size < 2 or pos[-1] <= 0:
        pos = np.array([0.0, max(float(pos[-1]) if pos.size else 0.0, 1e-9)])
    if k % 2 == 0:
        edges = np.concatenate([-pos[:0:-1], pos])
    else:
        edges = np.concatenate([-pos[:0:-1], pos[1:]])
    return center + edges


def residual_choropleth(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    stat: str = "residual",
    center: float | None = 0.0,
    min_count: int = 1,
    cmap: str = "RdBu_r",
    scheme: str = "quantiles",
    k: int = 7,
    ax: Any = None,
    title: str | None = "Mean residual by region",
    **kwargs,
):
    """Map aggregated residuals (``y_true - y_pred``) by region.

    Positive values mean the model *under*-predicts in that region (red with
    the default ``RdBu_r``), negative values mean it over-predicts (blue).

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values, aligned to ``geo``. Rows with a
        non-finite value or a missing ``geo`` key are dropped with a warning.
    geo : pandas.Series
        Per-sample geographic key (ISO alpha-3 codes or raw names).
    location : str, default "iso_a3"
        Interpretation of the geographic key (passed to :func:`choropleth`).
    agg : {"mean", "median", "sum", "max", "min"}, default "mean"
        Aggregation applied to residuals within each region
        (``stat="residual"`` only).
    stat : {"residual", "t"}, default "residual"
        ``"residual"`` maps the ``agg`` of the residuals. ``"t"`` maps the
        t-statistic of each region's mean residual, so a big but noisy bias in
        a region with three samples doesn't outshine a small, systematic one
        backed by thousands (``|t| > 2`` is roughly significant at 5%).
        Regions with fewer than two samples, or an infinite t (zero spread),
        are left unfilled.
    center : float or None, default 0.0
        Value pinned to the colormap's midpoint via :func:`centered_breaks`,
        so the neutral colour means "no bias". ``None`` uses the plain
        ``scheme`` breaks (only sensible with a sequential ``cmap``). Ignored
        when ``breaks=`` is passed explicitly.
    min_count : int, default 1
        Regions with fewer samples are left unfilled (missing colour) instead
        of being coloured by a handful of noisy residuals.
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
        With a ``residual_summary`` attribute: the per-region
        :func:`residual_summary` table (all regions, before ``min_count``
        filtering) plus a ``plotted`` column holding the value drawn.
    """
    if stat not in _STATS:
        raise ValueError(f"Unknown stat {stat!r}; expected one of {sorted(_STATS)}")
    if agg not in _AGG:
        raise ValueError(f"Unknown agg {agg!r}; expected one of {sorted(_AGG)}")
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")

    yt, yp, g = _pairs(y_true, y_pred, geo)
    summary = residual_summary(yt, yp, g)
    if stat == "t":
        values = summary["t"].copy()
    else:
        values = _aggregate(yt - yp, g, agg).reindex(summary.index)
    values[summary["n"] < min_count] = np.nan
    summary["plotted"] = values
    by_region = values[np.isfinite(values.to_numpy(dtype=float))]
    if by_region.empty:
        raise ValueError(
            f"no region has a finite {stat!r} value with at least {min_count} samples"
        )

    if center is not None and kwargs.get("breaks") is None:
        kwargs["breaks"] = centered_breaks(by_region.to_numpy(), scheme, k, center)
    ax = choropleth(
        by_region,
        location=location,
        scheme=scheme,
        k=k,
        cmap=cmap,
        ax=ax,
        title=title,
        **kwargs,
    )
    if hasattr(ax, "set_title"):  # matplotlib axes (not a plotly figure)
        ax.residual_summary = summary
    return ax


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
        Ground-truth and predicted values, aligned to ``geo``. Rows where
        either is non-finite (or ``geo`` is missing) are dropped from *both*
        maps, so they always aggregate the same samples.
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

    yt, yp, g = _pairs(y_true, y_pred, geo)
    actual = _aggregate(yt, g, agg)
    predicted = _aggregate(yp, g, agg)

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
