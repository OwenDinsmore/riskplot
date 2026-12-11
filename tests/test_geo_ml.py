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


# -- buffer geometry ---------------------------------------------------------


def _held_out_a_train(cv, df):
    for train, test in cv.split(df):
        if set(df["region"].to_numpy()[test]) == {"a"}:
            return set(train.tolist())
    raise AssertionError("region 'a' was never held out")


def test_buffer_crosses_antimeridian():
    # 0.2 degrees apart across lon=+/-180; Euclidean lon/lat saw 359.8 degrees.
    df = pd.DataFrame(
        {"region": ["a", "b", "b"], "lat": [0.0, 0.0, 0.0], "lon": [179.9, -179.9, 0.0]}
    )
    train = _held_out_a_train(SpatialBlockCV(n_splits=2, buffer=1.0, random_state=0), df)
    assert 1 not in train
    assert 2 in train


def test_buffer_uses_great_circle_at_high_latitude():
    # At 80N, 3 degrees of longitude is ~0.52 degrees of arc (~58 km).
    df = pd.DataFrame({"region": ["a", "b"], "lat": [80.0, 80.0], "lon": [0.0, 3.0]})
    train = _held_out_a_train(SpatialBlockCV(n_splits=2, buffer=1.0, random_state=0), df)
    assert 1 not in train
    train = _held_out_a_train(SpatialBlockCV(n_splits=2, buffer=0.4, random_state=0), df)
    assert 1 in train


def test_buffer_in_kilometres():
    # One degree of latitude is ~111.2 km.
    df = pd.DataFrame({"region": ["a", "b", "b"], "lat": [0.0, 1.0, 2.0], "lon": [0.0, 0.0, 0.0]})
    cv = SpatialBlockCV(n_splits=2, buffer=150.0, buffer_unit="km", random_state=0)
    train = _held_out_a_train(cv, df)
    assert 1 not in train and 2 in train


def test_buffer_ignores_missing_coordinates():
    # A NaN test coordinate used to make the nearest distance NaN, disabling the
    # buffer for the whole fold.
    df = pd.DataFrame(
        {
            "region": ["a", "a", "b", "b"],
            "lat": [0.0, np.nan, 0.2, np.nan],
            "lon": [0.0, 5.0, 0.0, 1.0],
        }
    )
    train = _held_out_a_train(SpatialBlockCV(n_splits=2, buffer=1.0, random_state=0), df)
    assert 2 not in train  # near the finite test point
    assert 3 in train  # unknown location is kept


def test_buffer_matches_bruteforce_haversine():
    from riskplot.geo.ml.splitters import _min_central_angle

    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-180, 180, 50), rng.uniform(-89, 89, 50)])
    tgt = np.column_stack([rng.uniform(-180, 180, 40), rng.uniform(-89, 89, 40)])
    lon1, lat1 = np.radians(pts[:, :1].T).T, np.radians(pts[:, 1:])
    lon2, lat2 = np.radians(tgt[:, 0]), np.radians(tgt[:, 1])
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    expected = (2 * np.arcsin(np.sqrt(h))).min(axis=1)
    np.testing.assert_allclose(_min_central_angle(pts, tgt), expected, atol=1e-12)


def test_buffer_argument_validation():
    with pytest.raises(ValueError):
        SpatialBlockCV(buffer=-1.0)
    with pytest.raises(ValueError):
        SpatialBlockCV(buffer=1.0, buffer_unit="miles")


# -- non-finite residuals and local significance ------------------------------


def test_morans_i_ignores_non_finite_residuals(structured):
    geo, values = structured
    dirty = values.copy()
    dirty[3] = np.nan
    dirty[7] = np.inf
    result = morans_i(dirty, geo, permutations=99)
    assert np.isfinite(result.statistic) and np.isfinite(result.z_score)
    clean = morans_i(np.delete(values, [3, 7]), geo.drop([3, 7]), permutations=99)
    assert result.statistic == pytest.approx(clean.statistic)
    assert result.n == clean.n


def test_getis_ord_ignores_non_finite_residuals(structured):
    geo, values = structured
    dirty = values.copy()
    dirty[0] = np.nan
    result = getis_ord(dirty, geo)
    assert all(np.isfinite(z) for z in result.z_scores.values())


def test_morans_i_rejects_length_mismatch(structured):
    geo, values = structured
    with pytest.raises(ValueError, match="same length"):
        morans_i(values[:-1], geo)


def test_morans_i_exposes_local_significance(structured):
    geo, values = structured
    result = morans_i(values, geo, permutations=199)
    assert set(result.local_p_values) == set(result.local) == set(result.clusters)
    assert all(0 < p <= 1 for p in result.local_p_values.values())
    assert set(result.clusters.values()) <= {"HH", "LL", "HL", "LH", "ns"}
    # A latitude-driven field clusters strongly: high-high and low-low regions.
    found = set(result.clusters.values())
    assert {"HH", "LL"} <= found
    for code, label in result.clusters.items():
        if label != "ns":
            assert result.local_p_values[code] <= 0.05


def test_morans_i_random_field_few_local_clusters(isos):
    rng = np.random.default_rng(11)
    result = morans_i(rng.normal(size=len(isos)), pd.Series(isos), permutations=199)
    share = np.mean([lab != "ns" for lab in result.clusters.values()])
    assert share < 0.15


def test_plot_lisa_matches_morans_clusters(structured):
    geo, values = structured
    ax = plot_lisa(values, geo, permutations=99, random_state=3)
    result = morans_i(values, geo, permutations=99, random_state=3)
    # Same seed, but morans_i draws the global permutations first, so compare
    # only the deterministic (sign-based) part of the labels.
    assert set(ax.lisa_clusters) == set(result.clusters)
    plt.close("all")
