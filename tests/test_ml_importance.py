"""Tests for riskplot.ml.importance ranking, input handling and box plots."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot import ml  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _labels(ax):
    """Tick labels top-to-bottom (most important first)."""
    return [t.get_text() for t in ax.get_yticklabels()][::-1]


def _bar_widths(ax):
    return [p.get_width() for p in ax.patches][::-1]


# -- feature_importance -----------------------------------------------------


def test_nan_importance_no_longer_ranked_first():
    # Previously argsort(|x|)[::-1] put NaN at the very top of the chart.
    values = [0.1, np.nan, 0.5, np.inf, 0.3]
    with pytest.warns(RuntimeWarning, match="2 feature"):
        ax = ml.feature_importance(values, list("abcde"))
    assert _labels(ax) == ["c", "e", "a"]
    assert np.all(np.isfinite(_bar_widths(ax)))


def test_ties_keep_input_order():
    ax = ml.feature_importance([0.2, 0.5, 0.2, 0.2], ["w", "x", "y", "z"])
    assert _labels(ax) == ["x", "w", "y", "z"]


def test_sort_by_abs_vs_value_and_negative_colour():
    values = [0.3, -0.9, 0.5]
    ax = ml.feature_importance(values, ["a", "b", "c"])
    assert _labels(ax) == ["b", "c", "a"]
    colours = {lab: p.get_facecolor() for lab, p in zip(_labels(ax), ax.patches[::-1])}
    assert colours["b"] != colours["c"]
    # zero reference line drawn when a negative bar is shown
    assert any(np.allclose(line.get_xdata(), 0) for line in ax.get_lines())

    ax2 = ml.feature_importance(values, ["a", "b", "c"], sort_by="value", top_n=2)
    assert _labels(ax2) == ["c", "a"]
    assert not ax2.get_lines()


def test_series_and_mapping_supply_names():
    s = pd.Series([0.1, 0.4, 0.2], index=["lat", "lon", "gdp"])
    assert _labels(ml.feature_importance(s)) == ["lon", "gdp", "lat"]
    d = {"x": 1.0, "y": 3.0}
    assert _labels(ml.feature_importance(d)) == ["y", "x"]
    # explicit names override the series index
    assert _labels(ml.feature_importance(s, ["A", "B", "C"])) == ["B", "C", "A"]


def test_default_names_for_plain_array():
    ax = ml.feature_importance(np.array([0.1, 0.9]))
    assert _labels(ax) == ["feature 1", "feature 0"]


def test_top_n_none_shows_all():
    ax = ml.feature_importance(np.arange(30.0), top_n=None)
    assert len(ax.get_yticklabels()) == 30
    assert "top 30" in ax.get_title()


@pytest.mark.parametrize("bad", [0, -3])
def test_top_n_must_be_positive(bad):
    # -3 previously sliced off the last three features silently.
    with pytest.raises(ValueError, match="top_n"):
        ml.feature_importance([0.1, 0.2, 0.3, 0.4], list("abcd"), top_n=bad)


@pytest.mark.parametrize("bad", [2.5, "3", True])
def test_top_n_type(bad):
    with pytest.raises(TypeError, match="top_n"):
        ml.feature_importance([0.1, 0.2], ["a", "b"], top_n=bad)


def test_two_dimensional_importances_rejected():
    with pytest.raises(ValueError, match="one-dimensional"):
        ml.feature_importance(np.ones((3, 2)), list("abc"))
    # column / row vectors are fine
    ax = ml.feature_importance(np.array([[0.1], [0.3]]), ["a", "b"])
    assert _labels(ax) == ["b", "a"]


def test_invalid_sort_by():
    with pytest.raises(ValueError, match="sort_by"):
        ml.feature_importance([0.1], ["a"], sort_by="rank")


# -- permutation_importance_plot -------------------------------------------


def _raw_result():
    rng = np.random.default_rng(0)
    raw = np.vstack(
        [
            rng.normal(0.30, 0.02, 10),
            rng.normal(-0.01, 0.01, 10),
            rng.normal(0.10, 0.03, 10),
        ]
    )
    return raw


def test_permutation_nan_mean_dropped_not_top():
    result = {
        "importances_mean": np.array([0.2, np.nan, 0.4]),
        "importances_std": np.array([0.01, 0.01, 0.02]),
    }
    with pytest.warns(RuntimeWarning, match="non-finite"):
        ax = ml.permutation_importance_plot(result, ["a", "b", "c"])
    assert _labels(ax) == ["c", "a"]


def test_permutation_derives_mean_std_from_raw():
    raw = _raw_result()
    ax = ml.permutation_importance_plot({"importances": raw}, ["a", "b", "c"])
    assert _labels(ax) == ["a", "c", "b"]
    np.testing.assert_allclose(_bar_widths(ax), raw.mean(axis=1)[[0, 2, 1]], rtol=1e-12)
    # negative mean importance -> zero reference line
    assert ax.get_lines()


def test_permutation_without_std_has_no_error_bars():
    ax = ml.permutation_importance_plot({"importances_mean": [0.3, 0.1]}, ["a", "b"])
    assert _labels(ax) == ["a", "b"]
    assert not ax.containers[0].errorbar


def test_permutation_default_names():
    ax = ml.permutation_importance_plot({"importances_mean": [0.1, 0.3]})
    assert _labels(ax) == ["feature 1", "feature 0"]


def test_permutation_box_kind():
    raw = _raw_result()
    raw[2, 0] = np.nan  # a NaN repeat is ignored, not propagated
    ax = ml.permutation_importance_plot(
        {"importances": raw}, ["a", "b", "c"], kind="box", top_n=2
    )
    assert _labels(ax) == ["a", "c"]
    # one median line per displayed feature, horizontal boxes
    medians = [ln for ln in ax.get_lines() if ln.get_color() == "0.2"]
    assert len(medians) == 2
    for ln, row in zip(medians, raw[[2, 0]]):
        assert np.allclose(ln.get_xdata(), np.nanmedian(row))


def test_permutation_box_needs_raw():
    with pytest.raises(ValueError, match="kind='box'"):
        ml.permutation_importance_plot(
            {"importances_mean": [0.1], "importances_std": [0.0]},
            ["a"],
            kind="box",
        )


def test_permutation_shape_checks():
    with pytest.raises(ValueError, match="rows"):
        ml.permutation_importance_plot(
            {"importances_mean": [0.1, 0.2], "importances": np.ones((3, 4))},
            ["a", "b"],
        )
    with pytest.raises(ValueError, match="equal length"):
        ml.permutation_importance_plot({"importances_mean": [0.1, 0.2]}, ["a"])
    with pytest.raises(AttributeError, match="importances_mean"):
        ml.permutation_importance_plot({"something": 1}, ["a"])
    with pytest.raises(ValueError, match="kind"):
        ml.permutation_importance_plot({"importances_mean": [0.1]}, kind="violin")


def test_permutation_attribute_object_with_raw_only():
    class Result:
        importances = np.array([[0.2, 0.4], [0.1, 0.1]])

    ax = ml.permutation_importance_plot(Result(), ["p", "q"])
    assert _labels(ax) == ["p", "q"]
    np.testing.assert_allclose(_bar_widths(ax), [0.3, 0.1])


def test_sklearn_bunch_roundtrip():
    inspection = pytest.importorskip("sklearn.inspection")
    linear = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = 3 * X[:, 0] + 0.5 * X[:, 2] + rng.normal(scale=0.1, size=200)
    model = linear.LinearRegression().fit(X, y)
    res = inspection.permutation_importance(model, X, y, n_repeats=5, random_state=0)
    for kind in ("bar", "box"):
        ax = ml.permutation_importance_plot(res, ["x0", "x1", "x2"], kind=kind)
        assert _labels(ax) == ["x0", "x2", "x1"]
