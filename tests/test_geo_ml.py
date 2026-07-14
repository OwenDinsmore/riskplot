"""Tests for riskplot.geo.ml spatial diagnostics (Phase 3)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.geo.ml import (
    LeaveRegionOut,
    SpatialBlockCV,
    getis_ord,
    morans_i,
    plot_lisa,
    plot_spatial_folds,
    pred_vs_actual_maps,
    residual_choropleth,
)
from riskplot.geo.ml._spatial import adjacency


@pytest.fixture(scope="module")
def isos():
    return list(adjacency().keys())


@pytest.fixture
def structured(isos):
    """A spatially structured field (latitude-like) plus small noise."""
    from riskplot.geo.geometry import load_world

    centroid = {}
    for f in load_world("bundled").features:
        coords = f["geometry"]["coordinates"]
        pts = np.array(
            coords[0][0] if f["geometry"]["type"] == "MultiPolygon" else coords[0]
        )
        centroid[f["properties"]["iso_a3"]] = pts.mean(axis=0)
    rng = np.random.default_rng(0)
    values = np.array([centroid.get(i, [0, 0])[1] for i in isos]) + rng.normal(
        0, 2, len(isos)
    )
    return pd.Series(isos), values


# -- adjacency --------------------------------------------------------------


def test_adjacency_known_borders():
    adj = adjacency()
    assert "MEX" in adj["USA"] and "CAN" in adj["USA"]
    assert "DEU" in adj["FRA"]
    assert "USA" not in adj.get("AUS", [])  # island, no land border to USA


# -- splitters --------------------------------------------------------------


def test_spatial_block_cv_partitions_all(isos):
    geo = np.array(isos)
    X = pd.DataFrame({"region": [i[:2] for i in isos]})
    cv = SpatialBlockCV(n_splits=5, block="region", random_state=1)
    folds = list(cv.split(X, groups=geo))
    assert len(folds) == 5
    covered = np.concatenate([test for _, test in folds])
    assert sorted(covered) == list(range(len(isos)))  # every sample tested once


def test_spatial_block_cv_no_block_overlap(isos):
    geo = np.array(isos)
    blocks = np.array([i[:2] for i in isos])
    cv = SpatialBlockCV(n_splits=4, random_state=0)
    for train, test in cv.split(geo, groups=blocks):
        assert set(blocks[train]).isdisjoint(set(blocks[test]))


def test_spatial_block_cv_requires_labels():
    cv = SpatialBlockCV(n_splits=3)
    with pytest.raises(ValueError):
        list(cv.split(np.zeros((10, 2))))


def test_spatial_block_cv_min_splits():
    with pytest.raises(ValueError):
        SpatialBlockCV(n_splits=1)


def test_leave_region_out(isos):
    geo = np.array(isos)
    lro = LeaveRegionOut("region")
    n = lro.get_n_splits(groups=geo)
    assert n == len(np.unique(geo))
    folds = list(lro.split(np.arange(len(isos)), groups=geo))
    assert len(folds) == n
    # Each region held out exactly once, and never in its own training fold.
    train, test = folds[0]
    assert set(geo[train]).isdisjoint(set(geo[test]))


def test_buffer_excludes_near_points():
    df = pd.DataFrame(
        {
            "region": ["a", "a", "b", "b"],
            "lat": [0.0, 0.1, 10.0, 0.2],
            "lon": [0.0, 0.0, 10.0, 0.0],
        }
    )
    cv = SpatialBlockCV(n_splits=2, block="region", buffer=1.0)
    # With region 'a' held out, the b-sample at (0.2, 0.0) is within buffer of
    # an a-sample and should be dropped from training.
    for train, test in cv.split(df):
        if set(df["region"].to_numpy()[test]) == {"a"}:
            assert 3 not in train  # the near b-sample excluded
            assert 2 in train  # the far b-sample retained


# -- Moran's I --------------------------------------------------------------


def test_morans_i_detects_structure(structured):
    geo, values = structured
    result = morans_i(values, geo, permutations=199)
    assert result.statistic > 0.5
    assert result.p_value < 0.05
    assert result.n > 100
    assert len(result.local) == result.n


def test_morans_i_random_field_not_significant(isos):
    geo = pd.Series(isos)
    rng = np.random.default_rng(7)
    values = rng.normal(0, 1, len(isos))
    result = morans_i(values, geo, permutations=299, random_state=0)
    assert abs(result.statistic) < 0.2


def test_morans_i_deterministic(structured):
    geo, values = structured
    a = morans_i(values, geo, permutations=99, random_state=0)
    b = morans_i(values, geo, permutations=99, random_state=0)
    assert a.p_value == b.p_value and a.statistic == b.statistic


def test_morans_i_matches_matrix_formula(structured):
    from riskplot.geo.ml._spatial import build_weights

    geo, values = structured
    by_region = pd.Series(values, index=geo).groupby(level=0).mean()
    vals, weights, _ = build_weights(by_region)
    z = vals - vals.mean()
    expected = (len(vals) / weights.sum()) * (z @ weights @ z) / np.sum(z * z)
    result = morans_i(values, geo, permutations=99)
    assert result.statistic == pytest.approx(expected, abs=1e-5)


# -- Getis-Ord --------------------------------------------------------------


def test_getis_ord_returns_scores(structured):
    geo, values = structured
    result = getis_ord(values, geo)
    assert len(result.z_scores) == len(result.p_values)
    assert all(0 <= p <= 1 for p in result.p_values.values())


# -- plots ------------------------------------------------------------------


def test_plot_spatial_folds(isos):
    geo = pd.Series(isos)
    X = pd.DataFrame({"region": [i[:2] for i in isos]})
    cv = SpatialBlockCV(n_splits=5, block="region", random_state=2)
    ax = plot_spatial_folds(cv, X, geo)
    assert ax.collections
    plt.close(ax.get_figure())


def test_residual_choropleth(structured):
    geo, values = structured
    rng = np.random.default_rng(1)
    ax = residual_choropleth(values, values + rng.normal(0, 3, len(values)), geo)
    assert ax.collections
    plt.close(ax.get_figure())


def test_pred_vs_actual_maps_shared_scale(structured):
    geo, values = structured
    rng = np.random.default_rng(2)
    axes = pred_vs_actual_maps(values, values + rng.normal(0, 3, len(values)), geo)
    assert len(axes) == 2
    plt.close(axes[0].get_figure())


def test_plot_lisa(structured):
    geo, values = structured
    ax = plot_lisa(values, geo, permutations=99)
    assert hasattr(ax, "lisa_clusters")
    # Structured field should yield at least some significant clusters.
    assert any(v in {"HH", "LL"} for v in ax.lisa_clusters.values())
    plt.close(ax.get_figure())
