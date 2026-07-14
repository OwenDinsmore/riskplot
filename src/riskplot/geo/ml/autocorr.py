"""Spatial autocorrelation diagnostics on residuals.

Global and local Moran's I and Getis-Ord Gi* over spatially-indexed values,
plus a LISA cluster map showing where residuals cluster.  Weights are built
from the bundled country adjacency, so these work on the core install; when the
``[spatial]`` extra (``libpysal``/``esda``) is present it can be used for
cross-validation, but it is not required.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._spatial import build_weights

__all__ = [
    "MoransResult",
    "GetisOrdResult",
    "morans_i",
    "getis_ord",
    "plot_lisa",
]


@dataclass(frozen=True)
class MoransResult:
    """Result of a Moran's I spatial-autocorrelation test.

    Attributes
    ----------
    statistic : float
        Global Moran's I.
    p_value : float
        Permutation p-value for the global statistic.
    z_score : float
        Standardised deviation of I from its permutation mean.
    n : int
        Number of regions used (after dropping isolated ones).
    local : dict of str to float
        Per-region local Moran's I (LISA) values, keyed by ISO alpha-3.
    """

    statistic: float
    p_value: float
    z_score: float
    n: int
    local: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GetisOrdResult:
    """Result of a Getis-Ord Gi* hotspot analysis.

    Attributes
    ----------
    z_scores : dict of str to float
        Per-region Gi* z-scores keyed by ISO alpha-3.
    p_values : dict of str to float
        Two-sided normal p-values per region.
    """

    z_scores: dict[str, float] = field(default_factory=dict)
    p_values: dict[str, float] = field(default_factory=dict)


def _aggregate(values, geo: pd.Series, agg: str = "mean") -> pd.Series:
    frame = pd.DataFrame(
        {"geo": np.asarray(geo).ravel(), "v": np.asarray(values, dtype=float)}
    )
    return frame.groupby("geo")["v"].agg(agg)


def _global_moran(values: np.ndarray, weights: np.ndarray) -> float:
    z = values - values.mean()
    s0 = weights.sum()
    num = z @ weights @ z
    den = np.sum(z * z)
    if den == 0 or s0 == 0:
        return 0.0
    return float((len(values) / s0) * (num / den))


def morans_i(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    permutations: int = 999,
    random_state: int | None = 0,
) -> MoransResult:
    """Compute global and local (LISA) Moran's I.

    Parameters
    ----------
    residuals : array-like
        Values (typically model residuals), aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    agg : str, default "mean"
        Aggregation applied to ``residuals`` within each region.
    permutations : int, default 999
        Number of conditional permutations for the p-value.
    random_state : int, optional
        Seed for the permutation test (deterministic by default).

    Returns
    -------
    MoransResult
    """
    by_region = _aggregate(residuals, geo, agg)
    values, weights, codes = build_weights(by_region)
    n = len(values)
    if n < 3:
        raise ValueError("Moran's I needs at least 3 connected regions")

    observed = _global_moran(values, weights)

    rng = np.random.default_rng(random_state)
    simulated = np.empty(permutations)
    for i in range(permutations):
        simulated[i] = _global_moran(rng.permutation(values), weights)
    # Pseudo p-value (two-sided via the more extreme tail).
    ge = np.sum(simulated >= observed)
    le = np.sum(simulated <= observed)
    p_value = (min(ge, le) + 1) / (permutations + 1)
    sim_std = simulated.std() or 1.0
    z_score = float((observed - simulated.mean()) / sim_std)

    # Local Moran's I (LISA).
    z = values - values.mean()
    m2 = np.sum(z * z) / n
    lag = weights @ z
    local_vals = (z / m2) * lag
    local = {code: float(v) for code, v in zip(codes, local_vals)}

    return MoransResult(
        statistic=round(observed, 6),
        p_value=round(float(p_value), 6),
        z_score=round(z_score, 4),
        n=n,
        local=local,
    )


def getis_ord(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
) -> GetisOrdResult:
    """Compute Getis-Ord Gi* hotspot z-scores per region.

    Parameters
    ----------
    residuals : array-like
        Values aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    agg : str, default "mean"
        Aggregation applied within each region.

    Returns
    -------
    GetisOrdResult
    """
    from scipy import stats

    by_region = _aggregate(residuals, geo, agg)
    # Gi* includes each region as its own neighbour; use binary weights.
    values, weights, codes = build_weights(by_region, star=True)
    binary = (weights > 0).astype(float)
    n = len(values)
    if n < 3:
        raise ValueError("Getis-Ord needs at least 3 connected regions")

    x_bar = values.mean()
    s = np.sqrt(np.sum(values**2) / n - x_bar**2) or 1.0

    z_scores: dict[str, float] = {}
    p_values: dict[str, float] = {}
    for i, code in enumerate(codes):
        w = binary[i]
        w_sum = w.sum()
        numerator = np.sum(w * values) - x_bar * w_sum
        denom = s * np.sqrt((n * np.sum(w**2) - w_sum**2) / (n - 1))
        gi = float(numerator / denom) if denom else 0.0
        z_scores[code] = round(gi, 4)
        p_values[code] = round(float(2 * stats.norm.sf(abs(gi))), 6)

    return GetisOrdResult(z_scores=z_scores, p_values=p_values)


def plot_lisa(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    agg: str = "mean",
    significance: float = 0.05,
    permutations: int = 999,
    random_state: int | None = 0,
    ax: Any = None,
    title: str | None = "LISA clusters",
):
    """Map LISA hotspot/coldspot clusters of ``residuals``.

    Regions are classified into High-High, Low-Low, High-Low and Low-High
    clusters; only regions significant at ``significance`` (by conditional
    permutation) are coloured, the rest are shown as not-significant.

    Parameters
    ----------
    residuals : array-like
        Values aligned to ``geo``.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    agg : str, default "mean"
        Aggregation applied within each region.
    significance : float, default 0.05
        P-value threshold for a region to be shown as a cluster.
    permutations : int, default 999
        Conditional permutations for local significance.
    random_state : int, optional
        Seed for the permutation test.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    title : str, optional
        Figure title.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``lisa_clusters`` (a ``{iso_a3: label}`` mapping) set as
        an attribute.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from ..choropleth import _polygons  # reuse polygon extraction
    from ..geometry import load_world

    by_region = _aggregate(residuals, geo, agg)
    values, weights, codes = build_weights(by_region)
    n = len(values)
    if n < 3:
        raise ValueError("LISA needs at least 3 connected regions")

    z = values - values.mean()
    m2 = np.sum(z * z) / n
    lag = weights @ z
    local = (z / m2) * lag

    # Conditional permutation significance for each region.
    rng = np.random.default_rng(random_state)
    p_local = np.ones(n)
    for i in range(n):
        neighbours = weights[i] > 0
        k = int(neighbours.sum())
        if k == 0:
            continue
        others = np.delete(z, i)
        w_i = weights[i][neighbours]
        sims = np.empty(permutations)
        for p in range(permutations):
            sample = rng.choice(others, size=k, replace=False)
            sims[p] = (z[i] / m2) * np.sum(w_i * sample)
        count = np.sum(np.abs(sims) >= abs(local[i]))
        p_local[i] = (count + 1) / (permutations + 1)

    labels: dict[str, str] = {}
    for i, code in enumerate(codes):
        if p_local[i] > significance:
            labels[code] = "ns"
        elif z[i] > 0 and lag[i] > 0:
            labels[code] = "HH"
        elif z[i] < 0 and lag[i] < 0:
            labels[code] = "LL"
        elif z[i] > 0 and lag[i] < 0:
            labels[code] = "HL"
        else:
            labels[code] = "LH"

    palette = {
        "HH": "#b2182b",
        "LL": "#2166ac",
        "HL": "#ef8a62",
        "LH": "#67a9cf",
        "ns": "#e8e8e8",
    }
    geometry = load_world("bundled")
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    from matplotlib.collections import PatchCollection
    from matplotlib.patches import Polygon as MplPolygon

    patches, facecolors = [], []
    for feature in geometry.features:
        code = feature["properties"]["iso_a3"]
        for ring in _polygons(feature["geometry"]):
            patches.append(MplPolygon(ring, closed=True))
            facecolors.append(palette.get(labels.get(code), "#f7f7f7"))
    ax.add_collection(
        PatchCollection(
            patches, facecolors=facecolors, edgecolor="#888", linewidths=0.3
        )
    )
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    present = {v for v in labels.values()}
    legend_labels = {
        "HH": "High-High",
        "LL": "Low-Low",
        "HL": "High-Low",
        "LH": "Low-High",
        "ns": "Not significant",
    }
    handles = [
        Patch(facecolor=palette[k], label=legend_labels[k])
        for k in ["HH", "LL", "HL", "LH", "ns"]
        if k in present
    ]
    ax.legend(handles=handles, loc="lower left", fontsize="small", frameon=False)
    if title:
        ax.set_title(title)
    ax.lisa_clusters = labels
    return ax
