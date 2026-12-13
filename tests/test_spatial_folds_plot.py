"""Tests for riskplot.geo.ml.plot_spatial_folds."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.geo.ml import LeaveRegionOut, SpatialBlockCV, plot_spatial_folds
from riskplot.geo.ml._spatial import adjacency


@pytest.fixture(scope="module")
def isos():
    from riskplot.geo.choropleth import _valid_iso3

    # Only codes the choropleth can colour (XKX is drawn grey on main).
    return sorted(set(adjacency()) & _valid_iso3())


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _country_colors(ax):
    """Map ISO code -> RGBA facecolour of its first polygon on the axes."""
    from riskplot.geo.choropleth import _polygons
    from riskplot.geo.geometry import load_world

    facecolors = ax.collections[0].get_facecolors()
    colors, i = {}, 0
    for feature in load_world("bundled").features:
        rings = _polygons(feature["geometry"])
        colors.setdefault(feature["properties"]["iso_a3"], tuple(facecolors[i]))
        i += len(rings)
    return colors


def _legend_labels(ax):
    return [t.get_text() for t in ax.get_legend().get_texts()]


def test_block_column_is_used_not_overridden_by_geo(isos):
    # Blocks are the first letter of the ISO code: every country in a block
    # must share a fold (and hence a colour).
    geo = pd.Series(isos)
    X = pd.DataFrame({"region": [i[0] for i in isos]})
    cv = SpatialBlockCV(n_splits=4, block="region", random_state=0)
    ax = plot_spatial_folds(cv, X, geo)
    colors = _country_colors(ax)
    for letter in set(X["region"]):
        members = [i for i in isos if i[0] == letter]
        assert len({colors[m] for m in members}) == 1, letter


def test_matches_splitter_assignment(isos):
    geo = pd.Series(isos)
    X = pd.DataFrame({"region": [i[:1] for i in isos]})
    cv = SpatialBlockCV(n_splits=3, block="region", random_state=1)
    ax = plot_spatial_folds(cv, X, geo)
    colors = _country_colors(ax)
    for _, test in cv.split(X):
        fold_colors = {colors[isos[j]] for j in test}
        assert len(fold_colors) == 1


def test_explicit_groups_override(isos):
    geo = pd.Series(isos)
    X = pd.DataFrame({"region": ["same"] * len(isos)})
    groups = [i[0] for i in isos]
    cv = SpatialBlockCV(n_splits=5, block="region", random_state=0)
    ax = plot_spatial_folds(cv, X, geo, groups=groups)
    assert _legend_labels(ax) == [f"Fold {i}" for i in range(1, 6)]


def test_leave_region_out_uses_region_col(isos):
    subset = isos[:12]
    X = pd.DataFrame({"zone": ["A"] * 4 + ["B"] * 4 + ["C"] * 4})
    ax = plot_spatial_folds(LeaveRegionOut("zone"), X, pd.Series(subset))
    assert _legend_labels(ax) == ["Fold 1", "Fold 2", "Fold 3"]
    colors = _country_colors(ax)
    assert len({colors[c] for c in subset}) == 3


def test_array_X_falls_back_to_geo_groups(isos):
    subset = isos[:6]
    X = np.zeros((6, 2))
    ax = plot_spatial_folds(LeaveRegionOut("zone"), X, subset)
    assert len(_legend_labels(ax)) == 6


def test_legend_labels_and_title(isos):
    X = pd.DataFrame({"region": [i[0] for i in isos]})
    cv = SpatialBlockCV(n_splits=3, block="region", random_state=0)
    ax = plot_spatial_folds(cv, X, pd.Series(isos))
    assert _legend_labels(ax) == ["Fold 1", "Fold 2", "Fold 3"]
    assert ax.get_legend().get_title().get_text() == "Test fold"


def test_more_folds_than_qualitative_colours_stay_distinct(isos):
    subset = isos[:14]
    ax = plot_spatial_folds(
        LeaveRegionOut("zone"), np.zeros((14, 1)), subset, cmap="tab10"
    )
    colors = _country_colors(ax)
    assert len({colors[c] for c in subset}) == 14


def test_region_split_across_folds_warns_and_is_marked(isos):
    # Two samples per country, but blocks deliberately split each country.
    subset = isos[:4]
    geo = pd.Series(subset + subset)
    X = pd.DataFrame({"region": ["a"] * 4 + ["b"] * 4})
    cv = SpatialBlockCV(n_splits=2, block="region", random_state=0)
    with pytest.warns(UserWarning, match="more than one test fold"):
        ax = plot_spatial_folds(cv, X, geo)
    assert _legend_labels(ax) == ["Fold 1", "Fold 2", "Multiple folds"]


def test_country_names_are_resolved(isos):
    geo = pd.Series(["United States", "USA", "France", "FRA"])
    X = pd.DataFrame({"region": ["x", "x", "y", "y"]})
    cv = SpatialBlockCV(n_splits=2, block="region", random_state=0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = plot_spatial_folds(cv, X, geo)
    colors = _country_colors(ax)
    assert colors["USA"] != colors["FRA"]


def test_length_mismatch_raises(isos):
    with pytest.raises(ValueError, match="align"):
        plot_spatial_folds(LeaveRegionOut("zone"), np.zeros((3, 1)), isos[:4])
    with pytest.raises(ValueError, match="groups has"):
        plot_spatial_folds(
            LeaveRegionOut("zone"), np.zeros((4, 1)), isos[:4], groups=[1, 2]
        )
