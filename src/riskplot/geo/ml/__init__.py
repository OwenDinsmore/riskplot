"""Geospatial ML diagnostics for riskplot (Phase 3).

Spatial cross-validation, residual maps, and spatial-autocorrelation
diagnostics for spatially-indexed models.  These take plain arrays/Series plus
a geographic key column -- never a model object -- keeping the analysis
inspectable and the visualisation a method away.

The heavy pieces (``[spatial]`` autocorrelation) import their dependencies
lazily.  Modules are scaffolded now; implementations land in Phase 3.
"""

from __future__ import annotations

from .autocorr import (
    GetisOrdResult,
    MoransResult,
    getis_ord,
    morans_i,
    plot_lisa,
)
from .cv_plot import plot_spatial_folds
from .residuals import (
    centered_breaks,
    pred_vs_actual_maps,
    residual_choropleth,
    residual_summary,
)
from .splitters import LeaveRegionOut, SpatialBlockCV

__all__ = [
    "SpatialBlockCV",
    "LeaveRegionOut",
    "plot_spatial_folds",
    "residual_choropleth",
    "pred_vs_actual_maps",
    "residual_summary",
    "centered_breaks",
    "morans_i",
    "plot_lisa",
    "getis_ord",
    "MoransResult",
    "GetisOrdResult",
]
