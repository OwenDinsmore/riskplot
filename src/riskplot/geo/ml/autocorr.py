"""Spatial autocorrelation diagnostics on residuals (Phase 3).

Global and local Moran's I and Getis-Ord Gi* over spatially-indexed residuals,
with hotspot/coldspot maps.  Requires the ``[spatial]`` extra
(``libpysal``/``esda``).  Scaffolded with typed signatures and dataclasses;
implementations land in Phase 3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MoransResult:
    """Result of a Moran's I spatial-autocorrelation test.

    Attributes
    ----------
    statistic : float
        Global Moran's I statistic.
    p_value : float
        Significance of the global statistic.
    local : dict of str to float
        Per-region local Moran's I (LISA) values, keyed by geographic key.
    """

    statistic: float
    p_value: float
    local: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GetisOrdResult:
    """Result of a Getis-Ord Gi* hotspot analysis.

    Attributes
    ----------
    z_scores : dict of str to float
        Per-region Gi* z-scores keyed by geographic key.
    p_values : dict of str to float
        Per-region significance values.
    """

    z_scores: dict[str, float] = field(default_factory=dict)
    p_values: dict[str, float] = field(default_factory=dict)


def morans_i(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
) -> MoransResult:
    """Compute global and local (LISA) Moran's I on residuals.

    Parameters
    ----------
    residuals : array-like
        Model residuals.
    geo : pandas.Series
        Per-sample geographic key aligned to ``residuals``.
    location : str, default "iso_a3"
        Interpretation of the geographic key.

    Returns
    -------
    MoransResult

    Raises
    ------
    ImportError
        If the ``[spatial]`` extra is not installed.
    NotImplementedError
        Scheduled for Phase 3.
    """
    from ..._optional import require_extra

    require_extra("spatial")
    raise NotImplementedError(
        "TODO(Phase 3): build spatial weights from bundled adjacency (or "
        "geopandas contiguity), then compute global + local Moran's I via esda."
    )


def plot_lisa(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    ax: Any = None,
    **kwargs,
):
    """Map LISA hotspot/coldspot clusters of residuals.

    Parameters
    ----------
    residuals : array-like
        Model residuals.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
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
        "TODO(Phase 3): classify regions into HH/LL/HL/LH clusters and render a "
        "categorical choropleth of significant clusters."
    )


def getis_ord(
    residuals: np.ndarray | pd.Series,
    geo: pd.Series,
    *,
    location: str = "iso_a3",
    **kwargs,
) -> GetisOrdResult:
    """Compute Getis-Ord Gi* hotspot statistics on residuals.

    Parameters
    ----------
    residuals : array-like
        Model residuals.
    geo : pandas.Series
        Per-sample geographic key.
    location : str, default "iso_a3"
        Interpretation of the geographic key.
    **kwargs
        Additional options.

    Returns
    -------
    GetisOrdResult

    Raises
    ------
    ImportError
        If the ``[spatial]`` extra is not installed.
    NotImplementedError
        Scheduled for Phase 3.
    """
    from ..._optional import require_extra

    require_extra("spatial")
    raise NotImplementedError(
        "TODO(Phase 3): compute Gi* z-scores/p-values via esda.getisord."
    )
