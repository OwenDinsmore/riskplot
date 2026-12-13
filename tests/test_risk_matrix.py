"""Tests for risk_matrix cell placement, scales and input handling."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import riskplot
from riskplot.charts.heatmap import _cell_offsets, _risk_axis_levels


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _points(ax):
    """Marker positions of the plotted risks (the only scatter collection)."""
    return np.asarray(ax.collections[0].get_offsets(), dtype=float)


def _cells(ax):
    return [tuple(int(round(v)) for v in xy) for xy in _points(ax)]


def test_unit_scale_is_fixed_not_stretched_to_data():
    # Two low-probability, low-impact risks used to be stretched across the
    # whole matrix (one landed in the Very High / Severe corner).
    data = pd.DataFrame({"p": [0.10, 0.12], "i": [0.10, 0.15]})
    _, ax = riskplot.risk_matrix(data, "p", "i")
    pts = _points(ax)
    # both in the bottom-left cell, offset so the markers do not overlap
    assert np.all(np.abs(pts) < 0.5)
    assert not np.allclose(pts[0], pts[1])


def test_cells_follow_right_closed_equal_width_bins():
    data = pd.DataFrame(
        {"p": [0.0, 0.2, 0.21, 0.6, 0.61, 1.0], "i": [0.5] * 6},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, ax = riskplot.risk_matrix(data, "p", "i")
    xs = sorted(int(round(x)) for x in _points(ax)[:, 0])
    assert xs == [0, 0, 1, 2, 3, 4]


def test_highest_impact_is_drawn_at_the_top():
    data = pd.DataFrame({"p": [0.5, 0.5], "i": [0.05, 0.95]})
    _, ax = riskplot.risk_matrix(data, "p", "i")
    low, high = _points(ax)[:, 1]
    assert high > low
    bottom, top = ax.get_ylim()
    assert top > bottom  # y axis not inverted
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0] == "Negligible" and labels[-1] == "Severe"


def test_non_default_index_is_supported():
    data = pd.DataFrame(
        {"p": [0.1, 0.9], "i": [0.9, 0.1], "name": ["A", "B"]},
        index=["x", "y"],
    )
    _, ax = riskplot.risk_matrix(data, "p", "i", "name")
    assert sorted(_cells(ax)) == [(0, 4), (4, 0)]
    texts = {t.get_text() for t in ax.texts}
    assert {"A", "B"} <= texts


def test_ordinal_one_to_n_scale_is_detected():
    data = pd.DataFrame({"p": [1, 3, 5], "i": [2, 4, 5]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, ax = riskplot.risk_matrix(data, "p", "i")
    assert _cells(ax) == [(0, 1), (2, 3), (4, 4)]


def test_explicit_ranges():
    data = pd.DataFrame({"p": [5.0, 95.0], "i": [1e6, 9e6]})
    _, ax = riskplot.risk_matrix(
        data, "p", "i", prob_range=(0, 100), impact_range=(0, 1e7)
    )
    assert _cells(ax) == [(0, 0), (4, 4)]


def test_observed_range_fallback_warns():
    data = pd.DataFrame({"p": [10.0, 30.0], "i": [0.1, 0.9]})
    with pytest.warns(UserWarning, match="prob_range"):
        _, ax = riskplot.risk_matrix(data, "p", "i")
    assert [c[0] for c in _cells(ax)] == [0, 4]


def test_out_of_range_values_are_clipped_with_warning():
    data = pd.DataFrame({"p": [-0.5, 1.5], "i": [0.5, 0.5]})
    with pytest.warns(UserWarning, match="clipped"):
        _, ax = riskplot.risk_matrix(data, "p", "i", prob_range=(0, 1))
    assert [c[0] for c in _cells(ax)] == [0, 4]


def test_string_levels_match_bin_labels():
    data = pd.DataFrame(
        {"p": ["very high", " Low"], "i": ["Severe", "minor"], "name": ["A", "B"]}
    )
    _, ax = riskplot.risk_matrix(data, "p", "i", "name")
    assert _cells(ax) == [(4, 4), (1, 1)]


def test_unknown_string_level_raises():
    data = pd.DataFrame({"p": ["Likely"], "i": ["Severe"]})
    with pytest.raises(ValueError, match="Likely"):
        riskplot.risk_matrix(data, "p", "i")


def test_custom_bins_change_matrix_shape():
    data = pd.DataFrame({"p": [0.9], "i": [0.1]})
    _, ax = riskplot.risk_matrix(
        data, "p", "i", prob_bins=["L", "M", "H"], impact_bins=["Lo", "Hi"]
    )
    assert ax.images[0].get_array().shape == (2, 3)
    assert _cells(ax) == [(2, 0)]
    scores = sorted(int(t.get_text()) for t in ax.texts)
    assert scores == [1, 2, 2, 3, 4, 6]


def test_missing_values_are_skipped_with_warning():
    data = pd.DataFrame({"p": [0.1, np.nan, 0.5], "i": [0.1, 0.5, None]})
    with pytest.warns(UserWarning, match="Skipped 2"):
        _, ax = riskplot.risk_matrix(data, "p", "i")
    assert _cells(ax) == [(0, 0)]


def test_all_missing_draws_empty_matrix():
    data = pd.DataFrame({"p": [np.nan], "i": [np.nan]})
    with pytest.warns(UserWarning):
        _, ax = riskplot.risk_matrix(data, "p", "i")
    assert len(ax.collections) == 0


def test_x_col_y_col_aliases_and_title():
    # the shipped example calls risk_matrix(x_col=..., y_col=..., title=...)
    data = pd.DataFrame({"p": [0.3], "i": [0.7], "name": ["R"]})
    _, ax = riskplot.risk_matrix(
        data, x_col="p", y_col="i", label_col="name", title="Risk Assessment"
    )
    assert ax.get_title() == "Risk Assessment"
    assert _cells(ax) == [(1, 3)]


def test_missing_column_arguments_and_columns():
    data = pd.DataFrame({"p": [0.3], "i": [0.7]})
    with pytest.raises(TypeError, match="probability_col"):
        riskplot.risk_matrix(data)
    with pytest.raises(ValueError, match="Missing required columns"):
        riskplot.risk_matrix(data, "p", "impact")


def test_draws_on_supplied_axes_without_colorbar():
    fig, ax = plt.subplots()
    data = pd.DataFrame({"p": [0.3], "i": [0.7]})
    out_fig, out_ax = riskplot.risk_matrix(data, "p", "i", ax=ax, colorbar=False)
    assert out_ax is ax and out_fig is fig
    assert len(fig.axes) == 1


def test_crowded_cell_markers_are_distinct():
    data = pd.DataFrame({"p": [0.5] * 4, "i": [0.5] * 4})
    _, ax = riskplot.risk_matrix(data, "p", "i")
    pts = _points(ax)
    assert len({tuple(np.round(p, 6)) for p in pts}) == 4
    assert np.all(np.abs(pts - 2) < 0.5)  # all stay inside the centre cell


def test_helpers():
    assert _cell_offsets(0) == []
    assert _cell_offsets(1) == [(0.0, 0.0)]
    labels = ["a", "b", "c"]
    levels = _risk_axis_levels(pd.Series([0.0, 0.5, 1.0]), labels, None, "prob")
    assert levels.tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="low < high"):
        _risk_axis_levels(pd.Series([0.5]), labels, (1, 1), "prob")
    with pytest.raises(ValueError, match="finite"):
        _risk_axis_levels(pd.Series([np.inf]), labels, None, "prob")
