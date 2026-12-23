"""Chart plotters for riskplot.

These are the visualisation primitives that shipped in riskplot v0.3, now
organised under the :mod:`riskplot.charts` subpackage.  Every symbol remains
importable from the top-level :mod:`riskplot` namespace for backward
compatibility.
"""

from __future__ import annotations

from .distribution import (
    BoxPlot,
    DensityComparison,
    DistributionPlot,
    QQPlot,
    ViolinPlot,
    risk_distribution_summary,
)
from .heatmap import (
    RiskHeatmap,
    correlation_heatmap,
    exposure_heatmap,
    risk_matrix,
)
from .ridge import ridge_plot
from .stress import (
    FactorShockResult,
    HistoricalStressResult,
    ReverseStressResult,
    factor_shock,
    historical_stress,
    reverse_stress,
    reverse_stress_plot,
    scenario_pnl_plot,
    shock_plot,
    stress_contribution_heatmap,
    stress_dashboard,
    worst_windows,
)
from .timeseries import (
    DrawdownChart,
    TimeSeriesRiskPlot,
    VaRTimeSeries,
    rolling_risk_metrics,
)
from .waterfall import (
    WaterfallChart,
    pnl_waterfall,
    risk_attribution_waterfall,
    stress_test_waterfall,
    var_decomposition,
)

__all__ = [
    "ridge_plot",
    "RiskHeatmap",
    "correlation_heatmap",
    "risk_matrix",
    "exposure_heatmap",
    "WaterfallChart",
    "risk_attribution_waterfall",
    "pnl_waterfall",
    "var_decomposition",
    "stress_test_waterfall",
    "DistributionPlot",
    "ViolinPlot",
    "BoxPlot",
    "DensityComparison",
    "QQPlot",
    "risk_distribution_summary",
    "TimeSeriesRiskPlot",
    "VaRTimeSeries",
    "DrawdownChart",
    "rolling_risk_metrics",
    "worst_windows",
    "historical_stress",
    "factor_shock",
    "reverse_stress",
    "HistoricalStressResult",
    "FactorShockResult",
    "ReverseStressResult",
    "scenario_pnl_plot",
    "stress_contribution_heatmap",
    "shock_plot",
    "reverse_stress_plot",
    "stress_dashboard",
]

# Optional plotters that pull in extra dependencies.  Import failures are
# tolerated so that the core package works without networkx / plotly.
try:  # pragma: no cover - dependency-dependent
    from .network import NetworkRiskPlot, country_network, financial_network

    __all__ += ["NetworkRiskPlot", "country_network", "financial_network"]
except ImportError:
    pass

try:  # pragma: no cover - dependency-dependent
    from .surface import (
        CorrelationSurface,
        SurfaceRiskPlot,
        portfolio_optimization_surface,
        risk_landscape,
    )

    __all__ += [
        "SurfaceRiskPlot",
        "CorrelationSurface",
        "risk_landscape",
        "portfolio_optimization_surface",
    ]
except ImportError:
    pass
