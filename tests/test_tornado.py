"""Tests for riskplot.charts.tornado (one-way sensitivity, tornado, spider)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import riskplot as rp  # noqa: E402
from riskplot.charts.tornado import (  # noqa: E402
    one_way_sensitivity,
    spider_plot,
    tornado_chart,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def linear(a, b, c, label="unused"):
    return 2.0 * a - 3.0 * b + 0.5 * c


BASE = {"a": 1.0, "b": 2.0, "c": 4.0, "label": "x"}
RANGES = {"a": (0.0, 2.0), "b": (1.0, 4.0), "c": (0.0, 10.0)}


def _bar_extents(ax):
    """Return {(y, colour): (left, right)} for every drawn bar."""
    out = {}
    for patch in ax.patches:
        x0, x1 = sorted((patch.get_x(), patch.get_x() + patch.get_width()))
        y = round(patch.get_y() + patch.get_height() / 2, 6)
        out[(y, matplotlib.colors.to_hex(patch.get_facecolor()))] = (x0, x1)
    return out


# ---------------------------------------------------------------------------
# one_way_sensitivity
# ---------------------------------------------------------------------------


def test_linear_model_values_and_order():
    table = one_way_sensitivity(linear, BASE, RANGES)
    base = linear(1.0, 2.0, 4.0)
    assert table.attrs["base_output"] == pytest.approx(base)
    # swings: a -> 4, b -> 9, c -> 5
    assert list(table.index) == ["b", "c", "a"]
    assert table.loc["b", "output_low"] == pytest.approx(linear(1.0, 1.0, 4.0))
    assert table.loc["b", "output_high"] == pytest.approx(linear(1.0, 4.0, 4.0))
    assert table.loc["b", "swing"] == pytest.approx(9.0)
    assert table.loc["c", "swing"] == pytest.approx(5.0)
    assert table.loc["a", "swing"] == pytest.approx(4.0)
    assert table["monotonic"].isna().all()
    assert table.loc["a", "input_base"] == 1.0


def test_other_inputs_held_at_base():
    calls = []

    def model(a, b, c, label):
        calls.append((a, b, c, label))
        return a + b + c

    one_way_sensitivity(model, BASE, {"a": (0.0, 2.0)})
    assert calls == [(1.0, 2.0, 4.0, "x"), (0.0, 2.0, 4.0, "x"), (2.0, 2.0, 4.0, "x")]


def test_unpack_false_passes_dict():
    table = one_way_sensitivity(
        lambda d: d["a"] * 10, {"a": 1.0}, {"a": (0.0, 3.0)}, unpack=False
    )
    assert table.loc["a", "output_high"] == 30.0


def test_ties_keep_range_order():
    table = one_way_sensitivity(
        lambda x, y, z: x + y + z,
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {"z": (-1, 1), "x": (-1, 1), "y": (-2, 2)},
    )
    assert list(table.index) == ["y", "z", "x"]


def test_grid_catches_interior_peak():
    # peak at x = 0.5 inside [-1, 2]; both end points give the same output
    model = lambda x: -((x - 0.5) ** 2)  # noqa: E731
    ends = one_way_sensitivity(model, {"x": 0.0}, {"x": (-1.0, 2.0)})
    grid = one_way_sensitivity(model, {"x": 0.0}, {"x": (-1.0, 2.0)}, n_points=7)
    assert ends.loc["x", "swing"] == pytest.approx(2.0)  # base -0.25 .. -2.25
    assert grid.loc["x", "output_max"] == pytest.approx(0.0)
    assert grid.loc["x", "swing"] == pytest.approx(2.25)
    assert not grid.loc["x", "monotonic"]


def test_grid_monotonic_flag_and_evaluation_count():
    calls = []

    def model(x):
        calls.append(x)
        return x**3

    table = one_way_sensitivity(model, {"x": 0.0}, {"x": (-1.0, 1.0)}, n_points=5)
    assert bool(table.loc["x", "monotonic"]) is True
    # base + low + high + 2 interior grid points (base/low/high reused)
    assert len(calls) == 5


@pytest.mark.parametrize("n_points", [0, 2, 2.5, True])
def test_bad_n_points(n_points):
    with pytest.raises((ValueError, TypeError)):
        one_way_sensitivity(linear, BASE, RANGES, n_points=n_points)


def test_validation_errors():
    with pytest.raises(KeyError, match="zz"):
        one_way_sensitivity(linear, BASE, {"zz": (0, 1)})
    with pytest.raises(ValueError, match="low > high"):
        one_way_sensitivity(linear, BASE, {"a": (2, 0)})
    with pytest.raises(ValueError, match="pair"):
        one_way_sensitivity(linear, BASE, {"a": 1.0})
    with pytest.raises(ValueError, match="finite"):
        one_way_sensitivity(linear, BASE, {"a": (0, np.inf)})
    with pytest.raises(TypeError, match="numeric"):
        one_way_sensitivity(linear, BASE, {"label": (0, 1)})
    with pytest.raises(ValueError, match="empty"):
        one_way_sensitivity(linear, BASE, {})
    with pytest.raises(TypeError, match="callable"):
        one_way_sensitivity(42, BASE, RANGES)


def test_base_outside_range_warns():
    with pytest.warns(UserWarning, match="outside its range"):
        one_way_sensitivity(linear, BASE, {"a": (2.0, 3.0)})


def test_non_scalar_or_nan_model_output_raises():
    with pytest.raises(TypeError, match="single number"):
        one_way_sensitivity(lambda x: [x, x], {"x": 1.0}, {"x": (0, 2)})
    with pytest.raises(ValueError, match="x=0.0"):
        one_way_sensitivity(
            lambda x: np.nan if x == 0 else x, {"x": 1.0}, {"x": (0, 2)}
        )


def test_numpy_scalar_output_accepted():
    table = one_way_sensitivity(
        lambda x: np.array([x * 2.0]), {"x": 1.0}, {"x": (0, 2)}
    )
    assert table.loc["x", "output_high"] == 4.0


# ---------------------------------------------------------------------------
# tornado_chart
# ---------------------------------------------------------------------------


def test_tornado_bars_match_table():
    table = one_way_sensitivity(linear, BASE, RANGES)
    base = table.attrs["base_output"]
    ax = tornado_chart(table)
    assert [t.get_text().split()[0] for t in ax.get_yticklabels()] == ["b", "c", "a"]
    ticks = list(ax.get_yticks())
    assert ticks == [2, 1, 0]  # largest swing on top
    bars = _bar_extents(ax)
    low_c, high_c = "#4c72b0", "#dd8452"
    # row "b" (y=2): low input raises output, high input lowers it
    assert bars[(2.0, low_c)] == pytest.approx((base, table.loc["b", "output_low"]))
    assert bars[(2.0, high_c)] == pytest.approx((table.loc["b", "output_high"], base))
    assert len(ax.patches) == 6
    assert ax.lines[0].get_xdata()[0] == pytest.approx(base)  # base line
    pd.testing.assert_index_equal(ax.sensitivity.index, table.index)


def test_tornado_from_mapping_requires_base():
    data = {"x": (90.0, 120.0), "y": (99.0, 101.0)}
    with pytest.raises(ValueError, match="base output is required"):
        tornado_chart(data)
    ax = tornado_chart(data, base=100.0)
    assert list(ax.sensitivity.index) == ["x", "y"]
    assert ax.sensitivity.loc["x", "swing"] == pytest.approx(30.0)
    # mapping input has no input ranges, so labels are just the names
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y"]


def test_tornado_range_labels():
    table = one_way_sensitivity(linear, BASE, RANGES)
    ax = tornado_chart(table)
    assert ax.get_yticklabels()[0].get_text() == "b  [1, 4]"
    ax = tornado_chart(table, show_ranges=False)
    assert ax.get_yticklabels()[0].get_text() == "b"


def test_tornado_custom_columns_and_detection():
    df = pd.DataFrame({"down": [1.0, 4.0], "up": [3.0, 9.0]}, index=["small", "large"])
    with pytest.raises(KeyError, match="could not find"):
        tornado_chart(df, base=2.0)
    with pytest.raises(ValueError, match="both"):
        tornado_chart(df, base=2.0, low="down")
    with pytest.raises(KeyError, match="nope"):
        tornado_chart(df, base=2.0, low="down", high="nope")
    ax = tornado_chart(df, base=2.0, low="down", high="up")
    assert list(ax.sensitivity.index) == ["large", "small"]
    df2 = df.rename(columns={"down": "low", "up": "high"})
    ax = tornado_chart(df2, base=2.0)
    assert list(ax.sensitivity.index) == ["large", "small"]


def test_tornado_top_n_and_unsorted():
    data = {"a": (0, 1), "b": (0, 5), "c": (0, 3)}
    ax = tornado_chart(data, base=0.0, top_n=2)
    assert list(ax.sensitivity.index) == ["b", "c"]
    ax = tornado_chart(data, base=0.0, sort=False)
    assert list(ax.sensitivity.index) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        tornado_chart(data, base=0.0, top_n=0)
    with pytest.raises(TypeError):
        tornado_chart(data, base=0.0, top_n=1.5)


def test_tornado_nan_rows_dropped_with_warning_and_inf_raises():
    data = {"a": (0.0, 1.0), "b": (np.nan, 2.0)}
    with pytest.warns(UserWarning, match=r"dropping 1 input.*'b'"):
        ax = tornado_chart(data, base=0.5)
    assert list(ax.sensitivity.index) == ["a"]
    with pytest.raises(ValueError, match="inf"):
        tornado_chart({"a": (0.0, np.inf)}, base=0.0)
    with pytest.raises(ValueError, match="no inputs"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tornado_chart({"a": (np.nan, np.nan)}, base=0.0)
    with pytest.raises(TypeError, match="numeric"):
        tornado_chart(pd.DataFrame({"low": ["x"], "high": [1.0]}), base=0.0)
    with pytest.raises(ValueError, match="finite"):
        tornado_chart(data, base=np.nan)


def test_tornado_same_side_bars_both_visible():
    # both ends push the output up; the shorter bar must be drawn last
    ax = tornado_chart({"x": (5.0, 2.0)}, base=0.0)
    widths = [p.get_width() for p in ax.patches]
    assert widths == [5.0, 2.0]


def test_tornado_whisker_for_interior_extreme():
    model = lambda x: -((x - 0.5) ** 2)  # noqa: E731
    table = one_way_sensitivity(model, {"x": 0.0}, {"x": (-1.0, 2.0)}, n_points=7)
    ax = tornado_chart(table)
    assert ax.sensitivity.loc["x", "swing"] == pytest.approx(2.25)
    assert len(ax.containers) >= 1
    errorbars = [c for c in ax.containers if type(c).__name__ == "ErrorbarContainer"]
    assert len(errorbars) == 1
    # no whisker when the range is fully covered by the bars
    ax2 = tornado_chart(one_way_sensitivity(linear, BASE, RANGES, n_points=5))
    assert not [c for c in ax2.containers if type(c).__name__ == "ErrorbarContainer"]


def test_tornado_duplicate_index_and_existing_ax():
    df = pd.DataFrame({"low": [1.0, 0.0], "high": [2.0, 5.0]}, index=["a", "a"])
    fig, ax = plt.subplots()
    out = tornado_chart(df, base=1.5, ax=ax, title=None, annotate=False)
    assert out is ax
    assert len(out.sensitivity) == 2
    assert ax.get_title() == ""
    assert len(ax.texts) == 0


def test_tornado_rejects_bad_data():
    with pytest.raises(TypeError):
        tornado_chart([1, 2, 3], base=0.0)
    with pytest.raises(ValueError, match="pair"):
        tornado_chart({"a": 1.0}, base=0.0)


# ---------------------------------------------------------------------------
# spider_plot
# ---------------------------------------------------------------------------


def test_spider_percent_axis_and_curves():
    ax = spider_plot(linear, BASE, RANGES, n_points=5)
    curves = ax.spider
    base = linear(1.0, 2.0, 4.0)
    assert curves.attrs["base_output"] == pytest.approx(base)
    a = curves[curves["variable"] == "a"]
    assert a["x"].min() == pytest.approx(-100.0)
    assert a["x"].max() == pytest.approx(100.0)
    expected = [linear(v, 2.0, 4.0) for v in a["input"]]
    np.testing.assert_allclose(a["output"], expected)
    assert len(ax.get_lines()) == 3 + 2  # one per input + base cross-hairs
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b", "c"]
    # every curve passes through (0, base)
    for _, g in curves.groupby("variable"):
        assert g.loc[g["x"] == 0, "output"].iloc[0] == pytest.approx(base)


def test_spider_position_axis_handles_zero_base_and_asymmetry():
    base = {"x": 0.0}
    with pytest.raises(ValueError, match="position"):
        spider_plot(lambda x: x, base, {"x": (-1.0, 3.0)})
    ax = spider_plot(lambda x: x, base, {"x": (-1.0, 3.0)}, x="position", n_points=5)
    curves = ax.spider
    assert curves["x"].min() == pytest.approx(-1.0)
    assert curves["x"].max() == pytest.approx(1.0)
    row = curves[curves["input"] == 1.0]
    assert row["x"].iloc[0] == pytest.approx(1.0 / 3.0)
    assert "position" in ax.get_xlabel()


def test_spider_validation():
    with pytest.raises(ValueError):
        spider_plot(linear, BASE, RANGES, x="log")
    with pytest.raises(ValueError):
        spider_plot(linear, BASE, RANGES, n_points=2)
    with pytest.raises(TypeError):
        spider_plot(linear, BASE, RANGES, n_points=4.0)


def test_exports():
    assert rp.tornado_chart is tornado_chart
    assert rp.charts.one_way_sensitivity is one_way_sensitivity
    assert rp.spider_plot is spider_plot
    for name in ("tornado_chart", "one_way_sensitivity", "spider_plot"):
        assert name in rp.__all__
