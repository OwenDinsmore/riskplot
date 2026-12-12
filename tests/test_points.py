"""Tests for riskplot.geo point / bubble / hexbin maps (Phase 2)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.geo import bubble_map, hexbin_map


@pytest.fixture
def points():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "lat": rng.uniform(-50, 60, 200),
            "lon": rng.uniform(-150, 150, 200),
            "value": rng.gamma(2, 5, 200),
        }
    )


# -- bubble_map -------------------------------------------------------------


def test_bubble_map_basic(points):
    ax = bubble_map(points, lat="lat", lon="lon")
    # basemap collection + scatter collection.
    assert len(ax.collections) >= 2
    assert ax.get_xlim() == (-180, 180)
    plt.close(ax.get_figure())


def test_bubble_map_size_and_color(points):
    ax = bubble_map(points, lat="lat", lon="lon", size="value", color="value")
    scatter = ax.collections[-1]
    sizes = scatter.get_sizes()
    assert sizes.min() >= 20 and sizes.max() <= 400
    plt.close(ax.get_figure())


def test_bubble_map_missing_column(points):
    with pytest.raises(KeyError):
        bubble_map(points, lat="nope", lon="lon")


def test_bubble_map_unknown_backend(points):
    with pytest.raises(ValueError):
        bubble_map(points, lat="lat", lon="lon", backend="svg")


def test_bubble_map_plotly_requires_extra(points):
    with pytest.raises(ImportError):
        bubble_map(points, lat="lat", lon="lon", backend="plotly")


# -- hexbin_map -------------------------------------------------------------


def test_hexbin_count(points):
    ax = hexbin_map(points, lat="lat", lon="lon", agg="count", gridsize=20)
    assert ax.collections
    plt.close(ax.get_figure())


@pytest.mark.parametrize("agg", ["sum", "mean", "median", "max", "min"])
def test_hexbin_aggregations(points, agg):
    ax = hexbin_map(points, lat="lat", lon="lon", C="value", agg=agg, gridsize=15)
    assert ax.collections
    plt.close(ax.get_figure())


def test_hexbin_agg_requires_C(points):
    with pytest.raises(ValueError):
        hexbin_map(points, lat="lat", lon="lon", agg="mean")


def test_hexbin_unknown_agg(points):
    with pytest.raises(ValueError):
        hexbin_map(points, lat="lat", lon="lon", C="value", agg="bogus")


def test_hexbin_missing_column(points):
    with pytest.raises(KeyError):
        hexbin_map(points, lat="lat", lon="missing")


# -- data hygiene, size scaling & legends (nightly) ---------------------------


def _offsets(ax):
    """Offsets of the data scatter (the last PathCollection with points)."""
    from matplotlib.collections import PathCollection

    cols = [c for c in ax.collections if isinstance(c, PathCollection)]
    return cols[-1].get_offsets(), cols[-1]


def test_hexbin_count_ignores_C():
    df = pd.DataFrame({"lat": [10, 10.1, 10.2], "lon": [20, 20.1, 20.2], "v": [5.0, 7.0, 9.0]})
    ax = hexbin_map(df, lat="lat", lon="lon", C="v", agg="count", gridsize=10)
    hexes = ax.collections[-1]
    # Previously this summed C (21) and labelled it "count(v)".
    assert hexes.get_array().sum() == 3
    assert ax.figure.axes[-1].get_ylabel() == "count"
    plt.close("all")


def test_hexbin_drops_nan_coordinates_with_warning():
    df = pd.DataFrame({"lat": [10, np.nan, 10.2, 11], "lon": [20, 20.1, None, 21]})
    with pytest.warns(UserWarning, match="Dropped 2 of 4 rows"):
        ax = hexbin_map(df, lat="lat", lon="lon", gridsize=10)
    assert ax.collections[-1].get_array().sum() == 2
    plt.close("all")


def test_hexbin_unknown_C_column():
    df = pd.DataFrame({"lat": [1.0], "lon": [2.0]})
    with pytest.raises(KeyError):
        hexbin_map(df, lat="lat", lon="lon", C="missing", agg="mean")


def test_bubble_map_wraps_0_360_longitudes():
    df = pd.DataFrame({"lat": [0.0, 10.0, 20.0], "lon": [10.0, 190.0, 359.0]})
    ax = bubble_map(df, lat="lat", lon="lon")
    offsets, _ = _offsets(ax)
    np.testing.assert_allclose(offsets[:, 0], [10.0, -170.0, -1.0])
    plt.close("all")


def test_bubble_map_rejects_swapped_lat_lon():
    df = pd.DataFrame({"lat": [120.0, -150.0], "lon": [10.0, 20.0]})
    with pytest.raises(ValueError, match="swapped"):
        bubble_map(df, lat="lat", lon="lon")


def test_bubble_map_drops_rows_without_size(points):
    pts = points.copy()
    pts.loc[[0, 1], "value"] = np.nan
    pts.loc[2, "lat"] = np.nan
    with pytest.warns(UserWarning, match="Dropped 3 of 200"):
        ax = bubble_map(pts, lat="lat", lon="lon", size="value")
    offsets, coll = _offsets(ax)
    assert len(offsets) == 197
    assert np.isfinite(coll.get_sizes()).all()
    plt.close("all")


def test_bubble_map_missing_size_or_color_column(points):
    with pytest.raises(KeyError):
        bubble_map(points, lat="lat", lon="lon", size="nope")
    with pytest.raises(KeyError):
        bubble_map(points, lat="lat", lon="lon", color="nope")


def test_bubble_map_unknown_size_scale(points):
    with pytest.raises(ValueError, match="size_scale"):
        bubble_map(points, lat="lat", lon="lon", size="value", size_scale="log")


def test_size_scale_area_is_proportional():
    df = pd.DataFrame({"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0], "v": [10.0, 20.0, 40.0]})
    ax = bubble_map(df, lat="lat", lon="lon", size="v", size_scale="area", size_range=(0, 400))
    _, coll = _offsets(ax)
    np.testing.assert_allclose(coll.get_sizes(), [100.0, 200.0, 400.0])
    plt.close("all")

    # The default min..max stretch makes 10 vs 20 look like 20 vs 146.7.
    ax = bubble_map(df, lat="lat", lon="lon", size="v")
    _, coll = _offsets(ax)
    np.testing.assert_allclose(coll.get_sizes(), [20.0, 20 + 380 / 3, 400.0])
    plt.close("all")


def test_size_legend_matches_marker_scale():
    df = pd.DataFrame({"lat": [0.0, 1.0, 2.0], "lon": [0.0, 1.0, 2.0], "v": [10.0, 20.0, 40.0]})
    ax = bubble_map(df, lat="lat", lon="lon", size="v", size_scale="area", size_range=(0, 400))
    legend = ax.get_legend()
    assert legend is not None and legend.get_title().get_text() == "v"
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["10", "20", "40"]
    sizes = [h.get_markersize() ** 2 for h in legend.legend_handles]
    np.testing.assert_allclose(sizes, [100.0, 200.0, 400.0])
    plt.close("all")


def test_size_legend_range_scale_and_opt_out(points):
    ax = bubble_map(points, lat="lat", lon="lon", size="value")
    legend = ax.get_legend()
    assert legend is not None
    values = [float(t.get_text()) for t in legend.get_texts()]
    assert values == sorted(values)
    assert points["value"].min() <= values[0] and values[-1] <= points["value"].max()
    plt.close("all")

    ax = bubble_map(points, lat="lat", lon="lon", size="value", size_legend=False)
    assert ax.get_legend() is None
    plt.close("all")


def test_constant_size_column_and_legend():
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "v": [5.0, 5.0]})
    ax = bubble_map(df, lat="lat", lon="lon", size="v")
    _, coll = _offsets(ax)
    np.testing.assert_allclose(coll.get_sizes(), [210.0, 210.0])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["5"]
    plt.close("all")


def test_size_legend_labels_are_rounded_inside_data_range():
    from riskplot.geo.points import _legend_values

    vals = _legend_values(np.array([1.3, 7.0, 42.5425]), "area")
    assert vals == [11.0, 21.0, 42.0]
    vals = _legend_values(np.array([-3.21, 0.5, 9.87]), "range")
    assert vals[0] >= -3.21 and vals[-1] <= 9.87
    assert all(len(f"{v:g}") <= 5 for v in vals)
