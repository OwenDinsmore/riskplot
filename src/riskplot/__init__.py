"""RiskPlot: visualisation tools for risk analysis.

Version 0.4 reorganises the package into subpackages and adds geospatial
mapping (:mod:`riskplot.geo`), geospatial ML diagnostics
(:mod:`riskplot.geo.ml`) and general ML plotting (:mod:`riskplot.ml`).

Every symbol importable from ``riskplot`` in v0.3 remains importable here.  The
chart plotters now live under :mod:`riskplot.charts` and are re-exported at the
top level; the old top-level module paths (``riskplot.ridge`` etc.) continue to
work via deprecation shims.
"""

from __future__ import annotations

__version__ = "0.4.0"

# -- base classes and utilities (unchanged public location) -----------------
# -- chart plotters (relocated to riskplot.charts, re-exported here) ---------
from . import charts as charts

# -- new subpackages --------------------------------------------------------
from . import geo as geo
from . import ml as ml
from .base import (
    ColorScheme,
    DataProcessor,
    PlotConfig,
    RiskVisualization,
    ValidationHelper,
)
from .charts import *  # noqa: F401,F403  -- re-export the v0.3 chart API
from .charts import __all__ as _charts_all


def _optional_available() -> tuple[bool, bool, bool]:
    """Report availability of optional plotters (v0.3 compatibility flags)."""
    from ._optional import has

    network = has("networkx")
    plotly = has("plotly")
    return network, plotly, plotly


# Backward-compatible availability flags (were module-level in v0.3).
_NETWORK_AVAILABLE, _GLOBE_AVAILABLE, _SURFACE_AVAILABLE = _optional_available()

__all__ = [
    "__version__",
    # base
    "RiskVisualization",
    "PlotConfig",
    "ColorScheme",
    "DataProcessor",
    "ValidationHelper",
    # subpackages
    "charts",
    "geo",
    "ml",
]
__all__ += list(_charts_all)
