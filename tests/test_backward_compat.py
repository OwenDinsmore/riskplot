"""Backward-compatibility tests for the v0.3 -> v0.4 reorganisation.

Every symbol importable from ``riskplot`` in v0.3 must still import in v0.4,
and the relocated top-level modules must keep working while emitting a
``DeprecationWarning``.
"""

from __future__ import annotations

import importlib
import warnings

import pytest

# Public API that shipped at the top level in v0.3.
V03_TOP_LEVEL = [
    "ridge_plot",
    "correlation_heatmap",
    "risk_matrix",
    "exposure_heatmap",
    "RiskHeatmap",
    "risk_attribution_waterfall",
    "pnl_waterfall",
    "var_decomposition",
    "stress_test_waterfall",
    "WaterfallChart",
    "risk_distribution_summary",
    "ViolinPlot",
    "BoxPlot",
    "DensityComparison",
    "QQPlot",
    "rolling_risk_metrics",
    "TimeSeriesRiskPlot",
    "VaRTimeSeries",
    "DrawdownChart",
    "RiskVisualization",
    "PlotConfig",
    "ColorScheme",
    "DataProcessor",
    "ValidationHelper",
]


@pytest.mark.parametrize("name", V03_TOP_LEVEL)
def test_v03_symbols_still_importable(name):
    riskplot = importlib.import_module("riskplot")
    assert hasattr(riskplot, name), name


def test_version_is_current():
    import riskplot

    assert riskplot.__version__ == "0.5.0"


def test_availability_flags_present():
    import riskplot

    assert hasattr(riskplot, "_NETWORK_AVAILABLE")
    assert hasattr(riskplot, "_GLOBE_AVAILABLE")
    assert hasattr(riskplot, "_SURFACE_AVAILABLE")


@pytest.mark.parametrize(
    "module,symbol",
    [
        ("riskplot.ridge", "ridge_plot"),
        ("riskplot.heatmap", "RiskHeatmap"),
        ("riskplot.waterfall", "WaterfallChart"),
        ("riskplot.distributions", "ViolinPlot"),
        ("riskplot.timeseries", "DrawdownChart"),
    ],
)
def test_relocated_modules_warn_and_reexport(module, symbol):
    # Force a fresh import so the shim's module-level warning fires.
    import sys

    sys.modules.pop(module, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mod = importlib.import_module(module)
    assert hasattr(mod, symbol)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_ridge_private_helper_still_available():
    # A test in the v0.3 suite imported this private helper by its old path.
    import sys

    sys.modules.pop("riskplot.ridge", None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from riskplot.ridge import _sort_rating_strings

    assert callable(_sort_rating_strings)


def test_base_module_unchanged_location():
    from riskplot.base import ColorScheme, PlotConfig

    assert PlotConfig is not None and ColorScheme is not None


def test_charts_subpackage_reexports():
    from riskplot.charts import ridge_plot

    assert callable(ridge_plot)
