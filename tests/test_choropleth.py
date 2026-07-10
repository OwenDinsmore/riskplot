"""Tests for riskplot.geo.choropleth and geometry loading (Phase 1)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.geo import choropleth, load_world
from riskplot.geo.choropleth import compute_breaks
from riskplot.geo.geometry import WorldGeometry


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": [
                "United States",
                "Brazil",
                "Germany",
                "India",
                "China",
                "Ivory Coast",
                "Burma",
                "UK",
                "Russia",
                "Nigeria",
            ],
            "risk": [10, 45, 22, 60, 33, 70, 55, 18, 40, 66],
        }
    )


# -- geometry ---------------------------------------------------------------


def test_load_world_bundled():
    geometry = load_world("bundled")
    assert isinstance(geometry, WorldGeometry)
    assert len(geometry) > 150
    codes = geometry.iso_codes()
    assert "USA" in codes and "FRA" in codes
    assert all(len(c) == 3 for c in codes)


def test_load_world_by_iso_returns_features():
    geometry = load_world("bundled")
    mapping = geometry.by_iso()
    assert mapping["USA"]["geometry"]["type"] in {"Polygon", "MultiPolygon"}


def test_load_world_unknown_source_raises():
    with pytest.raises(ValueError):
        load_world("mars")


def test_load_world_naturalearth_requires_extra():
    # geopandas is not installed in the core test environment.
    with pytest.raises((ImportError, NotImplementedError)):
        load_world("naturalearth")


# -- break computation ------------------------------------------------------


def test_equal_breaks():
    breaks = compute_breaks(np.arange(11), "equal", 5)
    assert len(breaks) == 6
    assert breaks[0] == 0 and breaks[-1] == 10


def test_quantile_breaks_span_data():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    breaks = compute_breaks(values, "quantiles", 5)
    assert breaks[0] == 1 and breaks[-1] == 10


def test_jenks_breaks_separate_clusters():
    values = np.array([1, 2, 3, 50, 51, 52, 100, 101], dtype=float)
    breaks = compute_breaks(values, "jenks", 3)
    assert breaks[0] == 1 and breaks[-1] == 101
    assert len(breaks) >= 2


def test_constant_values_do_not_crash():
    breaks = compute_breaks(np.array([5.0, 5.0, 5.0]), "quantiles", 5)
    assert breaks[0] < breaks[-1]


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        compute_breaks(np.arange(10.0), "made_up", 5)


# -- choropleth (matplotlib) ------------------------------------------------


def test_choropleth_dataframe_autoresolves(sample_df):
    ax = choropleth(sample_df, location="country", value="risk")
    assert ax.collections  # at least one PatchCollection drawn
    plt.close(ax.get_figure())


def test_choropleth_series_input():
    s = pd.Series({"USA": 1.0, "CAN": 2.0, "MEX": 3.0, "FRA": 4.0})
    ax = choropleth(s)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_accepts_existing_axes(sample_df):
    fig, ax = plt.subplots()
    returned = choropleth(sample_df, location="country", value="risk", ax=ax)
    assert returned is ax
    plt.close(fig)


@pytest.mark.parametrize("scheme", ["quantiles", "equal", "jenks"])
def test_choropleth_schemes(sample_df, scheme):
    ax = choropleth(sample_df, location="country", value="risk", scheme=scheme)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_missing_value_column_raises(sample_df):
    with pytest.raises(ValueError):
        choropleth(sample_df, location="country")


def test_choropleth_missing_location_column_raises(sample_df):
    with pytest.raises(KeyError):
        choropleth(sample_df, location="nope", value="risk")


def test_choropleth_unknown_backend_raises(sample_df):
    with pytest.raises(ValueError):
        choropleth(sample_df, location="country", value="risk", backend="svg")


def test_choropleth_iso_codes_without_resolution():
    df = pd.DataFrame({"iso_a3": ["USA", "CAN", "BRA"], "v": [1.0, 2.0, 3.0]})
    ax = choropleth(df, location="iso_a3", value="v", resolve=False)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_plotly_backend_requires_extra(sample_df):
    # plotly is not installed in the core test environment.
    with pytest.raises(ImportError):
        choropleth(sample_df, location="country", value="risk", backend="plotly")
