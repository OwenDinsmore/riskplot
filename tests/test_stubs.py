"""API-surface tests and remaining scaffolding checks.

Most of the v0.4 roadmap is now implemented (see test_ml.py, test_points.py and
test_geo_ml.py). This module pins the public API surface of the subpackages and
covers the pieces that are still scaffolded.
"""

from __future__ import annotations

import pandas as pd
import pytest

# -- riskplot.ml (implemented; behavioural tests in test_ml.py) -------------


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
        "decision_curve",
        "net_benefit",
        "treat_all_net_benefit",
        "interventions_avoided",
    ]:
        assert hasattr(ml, name)


# -- riskplot.geo.cartogram (still scaffolded, Phase 3) ---------------------


def test_cartogram_is_scaffolded():
    from riskplot.geo.cartogram import cartogram

    s = pd.Series({"USA": 1.0})
    with pytest.raises(NotImplementedError):
        cartogram(s)


# -- riskplot.geo.ml (implemented; behavioural tests in test_geo_ml.py) -----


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
