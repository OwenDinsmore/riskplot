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


# -- residual maps: centred breaks, validation, summaries --------------------


def _bin_colour(ax, iso):
    """Face colour drawn for the first polygon of ``iso``."""
    from riskplot.geo.choropleth import _polygons
    from riskplot.geo.geometry import load_world

    i = 0
    for f in load_world("bundled").features:
        n = len(_polygons(f["geometry"]))
        if f["properties"]["iso_a3"] == iso:
            return tuple(ax.collections[0].get_facecolors()[i])
        i += n
    raise KeyError(iso)


@pytest.mark.parametrize("k", [2, 4, 5, 6, 7])
@pytest.mark.parametrize("scheme", ["quantiles", "equal", "jenks"])
def test_centered_breaks_symmetric(k, scheme):
    from riskplot.geo.ml import centered_breaks

    rng = np.random.default_rng(k)
    values = rng.normal(3.0, 2.0, 200)  # mostly positive: plain quantiles skew
    b = centered_breaks(values, scheme, k, center=0.0)
    assert np.all(np.diff(b) > 0)
    np.testing.assert_allclose(b, -b[::-1], atol=1e-12)
    assert b[0] <= values.min() and b[-1] >= values.max()
    assert len(b) - 1 <= k
    if scheme == "equal":
        assert len(b) - 1 == k
    assert (0.0 in b) == (k % 2 == 0)


def test_centered_breaks_nonzero_center_and_degenerate():
    from riskplot.geo.ml import centered_breaks

    b = centered_breaks(np.array([10.0, 12.0, 14.0]), "equal", 4, center=10.0)
    np.testing.assert_allclose(b - 10.0, -(b - 10.0)[::-1])
    flat = centered_breaks(np.zeros(5), "quantiles", 4)
    assert np.all(np.diff(flat) > 0)
    with pytest.raises(ValueError):
        centered_breaks(np.arange(3.0), "quantiles", 1)


def test_residual_choropleth_colour_sign_matches_residual_sign():
    """Regression: quantile breaks over mostly-positive residuals put the
    RdBu_r midpoint well above zero, so under-predicted regions (positive
    residual) were drawn blue -- the colour meant for over-prediction."""
    isos = ["USA", "CAN", "MEX", "BRA", "ARG", "FRA", "DEU", "CHN", "IND", "AUS"]
    resid = np.array([-0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    geo = pd.Series(isos)
    y_pred = np.zeros(len(isos))

    def warm(ax, iso):
        r, _, b, _ = _bin_colour(ax, iso)
        return r > b

    ax = residual_choropleth(resid, y_pred, geo, k=6)
    assert not warm(ax, "USA")  # over-predicted -> blue side
    for iso in isos[1:]:
        assert warm(ax, iso), iso  # under-predicted -> red side

    # The uncentred breaks (previous behaviour) colour CAN/MEX blue.
    old = residual_choropleth(resid, y_pred, geo, k=6, center=None)
    assert not warm(old, "CAN") and not warm(old, "MEX")
    plt.close("all")


def test_residual_choropleth_summary_and_min_count():
    geo = pd.Series(["USA"] * 50 + ["FRA"] * 50 + ["BRA"] * 2)
    rng = np.random.default_rng(3)
    y_pred = rng.normal(0, 1, len(geo))
    y_true = y_pred + np.r_[rng.normal(1.0, 1, 50), rng.normal(0, 1, 50), [9.0, 11.0]]
    ax = residual_choropleth(y_true, y_pred, geo, min_count=5)
    s = ax.residual_summary
    assert list(s.columns) == [
        "n",
        "mean",
        "median",
        "std",
        "rmse",
        "mae",
        "t",
        "plotted",
    ]
    assert s.loc["BRA", "n"] == 2 and np.isnan(s.loc["BRA", "plotted"])
    assert s.loc["USA", "plotted"] == pytest.approx(s.loc["USA", "mean"])
    assert s.loc["USA", "t"] > 4
    np.testing.assert_allclose(
        s.loc["BRA", ["mean", "rmse", "mae"]].astype(float), [10.0, np.sqrt(101), 10.0]
    )
    plt.close("all")


def test_residual_choropleth_t_stat_downweights_tiny_regions():
    geo = pd.Series(["USA"] * 400 + ["BRA"] * 3)
    rng = np.random.default_rng(4)
    resid = np.r_[rng.normal(0.5, 1, 400), [8.0, -4.0, 9.0]]
    ax = residual_choropleth(resid, np.zeros_like(resid), geo, stat="t")
    s = ax.residual_summary
    # BRA has the larger mean residual but far less evidence of bias.
    assert s.loc["BRA", "mean"] > s.loc["USA", "mean"]
    assert s.loc["USA", "plotted"] > s.loc["BRA", "plotted"]
    expected = resid[:400].mean() / (resid[:400].std(ddof=1) / np.sqrt(400))
    assert s.loc["USA", "t"] == pytest.approx(expected)
    plt.close("all")


def test_residual_summary_t_edge_cases():
    from riskplot.geo.ml import residual_summary

    s = residual_summary(
        [1.0, 1.0, 2.0, 2.0, 5.0], [0.0, 0.0, 2.0, 2.0, 0.0], ["A", "A", "B", "B", "C"]
    )
    assert np.isposinf(s.loc["A", "t"])  # constant non-zero bias
    assert s.loc["B", "t"] == 0.0  # perfect predictions
    assert np.isnan(s.loc["C", "t"])  # single sample


def test_residual_inputs_validated_and_nan_dropped():
    geo = pd.Series(["USA", "FRA", "DEU", None])
    with pytest.raises(ValueError, match="same length"):
        residual_choropleth([1.0, 2.0], [1.0, 2.0, 3.0], geo)
    with pytest.raises(ValueError, match="stat"):
        residual_choropleth([1.0] * 4, [0.0] * 4, geo, stat="z")
    with pytest.raises(ValueError, match="agg"):
        residual_choropleth([1.0] * 4, [0.0] * 4, geo, agg="mode")
    with pytest.warns(UserWarning, match="dropped 2 of 4"):
        ax = residual_choropleth(
            [1.0, np.nan, 3.0, 4.0], [0.0, 0.0, -1.0, 0.0], geo, title=None
        )
    assert list(ax.residual_summary.index) == ["DEU", "USA"]
    plt.close("all")


def test_pred_vs_actual_maps_drop_nan_pairs_jointly():
    geo = pd.Series(["USA", "USA", "FRA", "FRA"])
    y_true = np.array([1.0, 100.0, 2.0, 2.0])
    y_pred = np.array([1.0, np.nan, 2.0, 2.0])
    with pytest.warns(UserWarning, match="dropped 1"):
        axes = pred_vs_actual_maps(y_true, y_pred, geo)
    # Old behaviour: actual USA mean was 50.5 (row kept) vs predicted 1.0.
    labels = [t.get_text() for t in axes[0].get_legend().get_texts()]
    assert all("100" not in lab and "50.5" not in lab for lab in labels)
    with pytest.raises(ValueError, match="same length"):
        pred_vs_actual_maps([1.0], [1.0, 2.0], geo)
    plt.close("all")
