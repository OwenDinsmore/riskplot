"""Tests for the time-series risk plots: drawdown maths, max-drawdown period,
out-of-sample rolling VaR, and the plot return contracts."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import riskplot
from riskplot.charts.timeseries import (
    DrawdownChart,
    VaRTimeSeries,
    compute_drawdown,
    max_drawdown_period,
    rolling_var,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --- compute_drawdown -------------------------------------------------------


def test_drawdown_of_level_series():
    dd = compute_drawdown([100, 120, 90, 60, 130, 117])
    np.testing.assert_allclose(dd["running_max"], [100, 120, 120, 120, 130, 130])
    np.testing.assert_allclose(dd["drawdown"], [0, 0, -0.25, -0.5, 0, -0.1])
    np.testing.assert_allclose(dd["cumulative"], [100, 120, 90, 60, 130, 117])


def test_level_series_of_prices_is_not_compounded():
    # Regression: positive inputs used to be cumprod()'d, so a $1M portfolio
    # value overflowed to inf within a few hundred rows.
    values = np.full(500, 1_000_000.0)
    dd = compute_drawdown(values)
    assert np.isfinite(dd["cumulative"]).all()
    np.testing.assert_allclose(dd["drawdown"], 0.0)


def test_drawdown_of_returns_compounds_from_one():
    dd = compute_drawdown([0.10, -0.50, 0.20], value_type="returns")
    np.testing.assert_allclose(dd["cumulative"], [1.1, 0.55, 0.66])
    np.testing.assert_allclose(dd["drawdown"], [0.0, -0.5, 0.66 / 1.1 - 1])


def test_drawdown_keeps_input_index():
    s = pd.Series([1.0, 0.5, 1.0], index=["a", "b", "c"])
    assert list(compute_drawdown(s).index) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "values, kwargs, match",
    [
        ([1.0, -2.0, 3.0], {}, "strictly positive"),
        ([1.0, 0.0], {}, "strictly positive"),
        ([0.1, -1.0], {"value_type": "returns"}, "> -1"),
        ([1.0, np.nan], {}, "finite"),
        ([1.0, np.inf], {}, "finite"),
        ([1.0, 2.0], {"value_type": "prices"}, "value_type"),
    ],
)
def test_drawdown_rejects_bad_input(values, kwargs, match):
    with pytest.raises(ValueError, match=match):
        compute_drawdown(values, **kwargs)


# --- max_drawdown_period ----------------------------------------------------


def test_max_drawdown_period_with_recovery():
    #                     0    1    2   3   4    5    6
    peak, trough, rec = max_drawdown_period([100, 120, 90, 60, 100, 125, 110])
    assert (peak, trough, rec) == (1, 3, 5)


def test_max_drawdown_recovery_is_first_return_to_peak_not_later_high():
    # Back to the 120 peak at position 4; the later, higher 150 must not be used.
    assert max_drawdown_period([100, 120, 60, 90, 120, 100, 150]) == (1, 2, 4)


def test_max_drawdown_period_without_recovery():
    assert max_drawdown_period([100, 120, 80, 70, 90]) == (1, 3, None)


def test_max_drawdown_peak_is_last_time_at_peak_value():
    assert max_drawdown_period([100, 120, 110, 120, 60, 130]) == (3, 4, 5)


def test_max_drawdown_period_monotonic_series():
    assert max_drawdown_period([1, 2, 3, 4]) == (0, 0, 0)


def test_max_drawdown_period_empty_raises():
    with pytest.raises(ValueError):
        max_drawdown_period([])


# --- rolling_var ------------------------------------------------------------


def test_rolling_var_uses_only_prior_window():
    r = pd.Series([0.01, -0.02, 0.03, -0.10, 0.00])
    var = rolling_var(r, confidence=0.5, window=2)
    # VaR at t is the median of r[t-2], r[t-1]; the first two are unknown.
    assert var.iloc[:2].isna().all()
    np.testing.assert_allclose(var.iloc[2:], [-0.005, 0.005, -0.035])


def test_rolling_var_breach_is_out_of_sample():
    # A single crash after a calm window must count as a breach. With the old
    # in-sample quantile the crash moved its own threshold toward itself.
    rng = np.random.default_rng(0)
    r = pd.Series(np.r_[rng.normal(0, 0.001, 50), -0.2])
    var = rolling_var(r, confidence=0.99, window=50)
    assert r.iloc[-1] < var.iloc[-1]
    assert var.iloc[-1] > -0.01


@pytest.mark.parametrize(
    "kwargs", [{"confidence": 1.0}, {"confidence": 0}, {"window": 0}]
)
def test_rolling_var_validates(kwargs):
    with pytest.raises(ValueError):
        rolling_var([0.0, 0.1], **kwargs)


# --- plots ------------------------------------------------------------------


def _prices(n=300, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    value = 1_000_000 * np.cumprod(1 + rng.normal(0.0005, 0.02, n))
    return pd.DataFrame(
        {"date": dates, "value": value, "ret": np.r_[0, np.diff(value) / value[:-1]]}
    )


def test_drawdown_chart_returns_two_axes_with_underwater():
    fig, axes = DrawdownChart().plot(_prices(), "date", "value")
    assert isinstance(fig, plt.Figure)
    ax1, ax2 = axes
    assert ax1.get_title() == "Drawdown Analysis"
    # Underwater panel is in percent and never positive.
    ymin, ymax = ax2.get_ylim()
    assert ymin < 0 and ymax <= 1e-9 + abs(ymin) * 0.06


def test_drawdown_chart_without_underwater_returns_fig_and_single_axes():
    # Regression: used to return (fig, (fig, ax)).
    fig, ax = DrawdownChart().plot(_prices(), "date", "value", show_underwater=False)
    assert isinstance(fig, plt.Figure)
    assert isinstance(ax, plt.Axes)


def test_drawdown_chart_highlight_spans_peak_to_recovery_with_shuffled_index():
    df = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=7, freq="D"),
            "value": [100, 120, 90, 60, 100, 125, 110],
        }
    )
    # Shuffle rows and give a non-positional index: labels must not be used as positions.
    shuffled = df.sample(frac=1, random_state=3).set_axis(list("gfedcba"))
    fig, (ax1, _) = DrawdownChart().plot(shuffled, "date", "value", title="T")
    assert ax1.get_title() == "T"
    spans = [p for p in ax1.patches if p.get_label() == "Max Drawdown Period"]
    assert len(spans) == 1
    span = spans[0]
    if hasattr(span, "get_width"):  # Rectangle (matplotlib >= 3.9)
        x0, x1 = span.get_x(), span.get_x() + span.get_width()
    else:  # Polygon (older matplotlib)
        x0, x1 = sorted({float(x) for x, _ in span.get_xy()})
    to_num = matplotlib.dates.date2num
    assert x0 == pytest.approx(to_num(pd.Timestamp("2024-01-02")))
    assert x1 == pytest.approx(to_num(pd.Timestamp("2024-01-06")))


def test_drawdown_chart_accepts_returns_and_drops_missing():
    df = _prices()
    df.loc[5, "ret"] = np.nan
    fig, (ax1, _) = DrawdownChart().plot(df, "date", "ret", value_type="returns")
    y = ax1.lines[0].get_ydata()
    assert len(y) == len(df) - 1
    assert y[0] == pytest.approx(1.0)


def test_drawdown_chart_no_highlight_when_no_drawdown():
    df = pd.DataFrame(
        {"date": pd.date_range("2024-01-01", periods=5), "value": [1, 2, 3, 4, 5]}
    )
    fig, (ax1, _) = DrawdownChart().plot(df, "date", "value")
    assert not [p for p in ax1.patches if p.get_label() == "Max Drawdown Period"]


def test_drawdown_chart_missing_column_raises():
    with pytest.raises((KeyError, ValueError)):
        DrawdownChart().plot(_prices(), "date", "nope")


def test_var_timeseries_breaches_match_rolling_var():
    df = _prices(n=200)
    fig, ax = VaRTimeSeries().plot(
        df, "date", "ret", confidence_levels=[0.95], window=50
    )
    expected = int((df["ret"] < rolling_var(df["ret"], 0.95, 50)).sum())
    breach_sets = [c for c in ax.collections if c.get_label() == "VaR 95% Breaches"]
    n_plotted = len(breach_sets[0].get_offsets()) if breach_sets else 0
    assert n_plotted == expected > 0


def test_var_timeseries_more_than_three_levels():
    # Regression: a 4th confidence level raised IndexError on the colour list.
    fig, ax = VaRTimeSeries().plot(
        _prices(n=120),
        "date",
        "ret",
        confidence_levels=[0.9, 0.95, 0.975, 0.99],
        window=30,
    )
    assert len([ln for ln in ax.lines if ln.get_label().startswith("VaR")]) == 4


def test_helpers_exported_at_top_level():
    assert riskplot.compute_drawdown is compute_drawdown
    assert riskplot.max_drawdown_period is max_drawdown_period
    assert riskplot.rolling_var is rolling_var
