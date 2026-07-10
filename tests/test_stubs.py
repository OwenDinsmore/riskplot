"""Placeholder tests for Phase 2 / Phase 3 scaffolding.

These modules ship typed signatures and docstrings now; their bodies raise
``NotImplementedError`` until implemented.  The tests below pin that contract
so the public API surface stays importable and stable, and so the tests turn
into real behavioural tests as each function is filled in.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# -- riskplot.ml (Phase 2) --------------------------------------------------


def test_ml_module_exposes_expected_api():
    import riskplot.ml as ml

    for name in [
        "roc_curve",
        "pr_curve",
        "confusion_matrix",
        "calibration_plot",
        "threshold_analysis",
        "residual_plot",
        "pred_vs_actual",
        "qq_residuals",
        "feature_importance",
        "permutation_importance_plot",
        "learning_curve",
        "validation_curve",
    ]:
        assert hasattr(ml, name)


@pytest.mark.parametrize(
    "call",
    [
        lambda: __import__(
            "riskplot.ml.classification", fromlist=["roc_curve"]
        ).roc_curve(np.array([0, 1]), np.array([0.2, 0.8])),
        lambda: __import__(
            "riskplot.ml.classification", fromlist=["confusion_matrix"]
        ).confusion_matrix(np.array([0, 1]), np.array([0, 1])),
        lambda: __import__(
            "riskplot.ml.regression", fromlist=["residual_plot"]
        ).residual_plot(np.array([1.0, 2.0]), np.array([1.1, 1.9])),
        lambda: __import__(
            "riskplot.ml.importance", fromlist=["feature_importance"]
        ).feature_importance(np.array([0.5, 0.5]), ["a", "b"]),
        lambda: __import__(
            "riskplot.ml.learning", fromlist=["learning_curve"]
        ).learning_curve(np.array([10, 20]), np.zeros((2, 3)), np.zeros((2, 3))),
    ],
)
def test_ml_functions_are_scaffolded(call):
    with pytest.raises(NotImplementedError):
        call()


# -- riskplot.geo point / cartogram maps (Phase 2 / 3) ----------------------


def test_bubble_and_hexbin_are_scaffolded():
    from riskplot.geo import bubble_map, hexbin_map

    df = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
    with pytest.raises(NotImplementedError):
        bubble_map(df)
    with pytest.raises(NotImplementedError):
        hexbin_map(df, lat="lat", lon="lon")


def test_cartogram_is_scaffolded():
    from riskplot.geo.cartogram import cartogram

    s = pd.Series({"USA": 1.0})
    with pytest.raises(NotImplementedError):
        cartogram(s)


# -- riskplot.geo.ml (Phase 3) ----------------------------------------------


def test_geo_ml_module_exposes_expected_api():
    import riskplot.geo.ml as gml

    for name in [
        "SpatialBlockCV",
        "LeaveRegionOut",
        "plot_spatial_folds",
        "residual_choropleth",
        "pred_vs_actual_maps",
        "morans_i",
        "plot_lisa",
        "getis_ord",
        "MoransResult",
        "GetisOrdResult",
    ]:
        assert hasattr(gml, name)


def test_spatial_splitters_scaffolded():
    from riskplot.geo.ml import LeaveRegionOut, SpatialBlockCV

    cv = SpatialBlockCV(n_splits=3)
    assert cv.get_n_splits() == 3
    with pytest.raises(NotImplementedError):
        list(cv.split(np.zeros((4, 2))))
    with pytest.raises(NotImplementedError):
        list(LeaveRegionOut("region").split(np.zeros((4, 2))))


def test_residual_maps_scaffolded():
    from riskplot.geo.ml import pred_vs_actual_maps, residual_choropleth

    y = np.array([1.0, 2.0])
    geo = pd.Series(["USA", "CAN"])
    with pytest.raises(NotImplementedError):
        residual_choropleth(y, y, geo)
    with pytest.raises(NotImplementedError):
        pred_vs_actual_maps(y, y, geo)


def test_autocorr_requires_spatial_extra():
    from riskplot.geo.ml import getis_ord, morans_i

    y = np.array([1.0, 2.0])
    geo = pd.Series(["USA", "CAN"])
    # libpysal/esda are not installed -> friendly ImportError before any work.
    with pytest.raises((ImportError, NotImplementedError)):
        morans_i(y, geo)
    with pytest.raises((ImportError, NotImplementedError)):
        getis_ord(y, geo)
