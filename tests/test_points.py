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
