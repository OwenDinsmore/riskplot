"""Tests for riskplot.charts.volatility (realised-vol estimators and cones)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import riskplot as rp
from riskplot.charts.volatility import (
    ESTIMATORS,
    hodges_tompkins_factor,
    realized_volatility,
    volatility_cone,
    volatility_cone_plot,
)

ANN = math.sqrt(252)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _bars(n, a=0.01, open_=100.0):
    """n identical bars: open = close, high/low = open * exp(+-a), no gaps."""
    o = np.full(n, open_)
    return pd.DataFrame(
        {"Open": o, "High": o * math.exp(a), "Low": o * math.exp(-a), "Close": o}
    )


def _simulated_ohlc(n_days=600, sigma=0.01, steps=200, seed=0):
    """Driftless GBM sampled intraday; daily OHLC with no overnight gap."""
    rng = np.random.default_rng(seed)
    incr = rng.normal(0, sigma / math.sqrt(steps), size=(n_days, steps))
    paths = np.cumsum(incr, axis=1)
    start = np.concatenate([[0.0], paths[:-1, -1].cumsum()])
    logp = start[:, None] + np.concatenate([np.zeros((n_days, 1)), paths], axis=1)
    px = 100 * np.exp(logp)
    idx = pd.bdate_range("2020-01-01", periods=n_days)
    return pd.DataFrame(
        {
            "open": px[:, 0],
            "high": px.max(axis=1),
            "low": px.min(axis=1),
            "close": px[:, -1],
        },
        index=idx,
    )


# -- estimators: exact values ----------------------------------------------


def test_close_to_close_alternating_returns():
    r = pd.Series([0.01, -0.01] * 20)
    vol = realized_volatility(r, window=10)
    assert vol.iloc[:9].isna().all()
    assert vol.iloc[9] == pytest.approx(0.01 * math.sqrt(10 / 9) * ANN)
    zero_mean = realized_volatility(r, window=10, demean=False)
    assert zero_mean.iloc[-1] == pytest.approx(0.01 * ANN)
    assert vol.name == "vol_close_10"


def test_close_from_prices_matches_log_returns():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.02, 300)
    prices = pd.Series(50 * np.exp(np.cumsum(np.concatenate([[0.0], r]))))
    from_prices = realized_volatility(prices, window=21, kind="prices")
    from_returns = realized_volatility(pd.Series(r, index=prices.index[1:]), window=21)
    pd.testing.assert_series_equal(from_prices, from_returns)
    assert from_prices.iloc[-1] == pytest.approx(np.std(r[-21:], ddof=1) * ANN)


def test_annualisation_factor():
    r = pd.Series([0.01, -0.01] * 10)
    weekly = realized_volatility(r, window=4, periods_per_year=52, demean=False)
    assert weekly.iloc[-1] == pytest.approx(0.01 * math.sqrt(52))


def test_parkinson_garman_klass_rogers_satchell_yang_zhang_exact():
    a = 0.01
    bars = _bars(30, a)
    park = realized_volatility(bars, window=5, estimator="parkinson")
    assert park.iloc[-1] == pytest.approx(
        math.sqrt((2 * a) ** 2 / (4 * math.log(2))) * ANN
    )
    gk = realized_volatility(bars, window=5, estimator="garman_klass")
    assert gk.iloc[-1] == pytest.approx(math.sqrt(0.5 * (2 * a) ** 2) * ANN)
    rs = realized_volatility(bars, window=5, estimator="rogers_satchell")
    assert rs.iloc[-1] == pytest.approx(math.sqrt(2 * a**2) * ANN)
    yz = realized_volatility(bars, window=5, estimator="yang_zhang")
    k = 0.34 / (1.34 + 6 / 4)
    # no overnight gaps and open == close every day: only the RS term remains
    assert yz.iloc[-1] == pytest.approx(math.sqrt((1 - k) * 2 * a**2) * ANN)


def test_rogers_satchell_zero_for_open_low_close_high_bar():
    bars = pd.DataFrame(
        {
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [100.0] * 5,
            "close": [101.0] * 5,
        }
    )
    rs = realized_volatility(bars, window=3, estimator="rogers_satchell")
    assert rs.iloc[-1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_estimators_recover_simulated_volatility(estimator):
    sigma = 0.01
    ohlc = _simulated_ohlc(sigma=sigma)
    data = ohlc if estimator != "close" else ohlc["close"]
    kind = "prices" if estimator == "close" else "returns"
    vol = realized_volatility(data, window=500, estimator=estimator, kind=kind)
    # discrete sampling biases range estimators slightly low; 12% tolerance
    assert vol.iloc[-1] == pytest.approx(sigma * ANN, rel=0.12)


def test_range_estimators_are_less_noisy_than_close_to_close():
    ohlc = _simulated_ohlc(n_days=800, seed=3)
    close = realized_volatility(ohlc["close"], window=21, kind="prices").dropna()
    park = realized_volatility(ohlc, window=21, estimator="parkinson").dropna()
    assert park.std() < 0.7 * close.std()


def test_missing_values_blank_affected_windows():
    r = pd.Series(np.r_[np.full(10, 0.01), np.nan, np.full(10, -0.01)])
    vol = realized_volatility(r, window=5)
    assert vol.iloc[10:15].isna().all()
    assert vol.iloc[15:].notna().all()
    loose = realized_volatility(r, window=5, min_periods=4)
    assert loose.iloc[11:15].notna().all()


# -- validation --------------------------------------------------------------


def test_validation_errors():
    r = pd.Series(np.zeros(30))
    with pytest.raises(ValueError, match="estimator"):
        realized_volatility(r, estimator="ewma")
    with pytest.raises(ValueError, match="window"):
        realized_volatility(r, window=1)
    with pytest.raises(TypeError, match="integer"):
        realized_volatility(r, window=2.5)
    with pytest.raises(ValueError, match="positive"):
        realized_volatility(pd.Series([1.0, 0.0, 2.0]), window=2, kind="prices")
    with pytest.raises(ValueError, match="kind"):
        realized_volatility(r, kind="levels")
    with pytest.raises(ValueError, match="infinite"):
        realized_volatility(pd.Series([0.1, np.inf, 0.0]), window=2)
    with pytest.raises(TypeError, match="DataFrame"):
        realized_volatility(r, estimator="parkinson")
    with pytest.raises(ValueError, match="missing column"):
        realized_volatility(
            pd.DataFrame({"high": [1.0], "low": [1.0]}), estimator="parkinson"
        )
    bad = _bars(5)
    bad.loc[2, "High"] = 99.0  # below open/close
    with pytest.raises(ValueError, match="inconsistent OHLC"):
        realized_volatility(bad, window=2, estimator="parkinson")
    with pytest.raises(ValueError, match="min_periods"):
        realized_volatility(r, window=5, min_periods=6)


# -- cone --------------------------------------------------------------------


def test_cone_shape_and_ordering():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0, 0.01, 1500))
    cone = volatility_cone(r, windows=(10, 21, 63, 252))
    assert list(cone.index) == [10, 21, 63, 252]
    q = cone[["q0", "q10", "q25", "q50", "q75", "q90", "q100"]]
    assert (q.diff(axis=1).iloc[:, 1:] >= 0).all().all()
    # constant true vol: long-window medians near 0.01 * sqrt(252); short
    # windows sit below it (sample sd is a concave, right-skewed estimate)
    assert cone.loc[[63, 252], "q50"].to_numpy() == pytest.approx(
        np.full(2, 0.01 * ANN), rel=0.06
    )
    assert cone.loc[10, "q50"] < 0.01 * ANN
    assert cone.loc[10, "q50"] == pytest.approx(0.01 * ANN, rel=0.1)
    spread = cone["q90"] - cone["q10"]
    assert spread.is_monotonic_decreasing
    assert list(cone["n_windows"]) == [1491, 1480, 1438, 1249]
    assert list(cone["n_independent"]) == [150, 71, 23, 5]
    assert cone.attrs["estimator"] == "close"


def test_cone_current_percentile_and_z():
    calm = np.tile([0.005, -0.005], 200)
    stressed = np.tile([0.03, -0.03], 10)
    cone = volatility_cone(
        pd.Series(np.r_[calm, stressed]), windows=[20], quantiles=[0.5, 1.0]
    )
    row = cone.loc[20]
    assert row["current"] == pytest.approx(row["q100"])
    assert row["current_percentile"] == pytest.approx(100.0)
    assert row["current_z"] > 3
    assert row["current"] == pytest.approx(0.03 * math.sqrt(20 / 19) * ANN)


def test_cone_implied_percentile():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 800))
    cone = volatility_cone(r, windows=(21, 63), implied={21: 0.5, 63: 0.0})
    assert cone.loc[21, "implied_percentile"] == pytest.approx(100.0)
    assert cone.loc[63, "implied_percentile"] == pytest.approx(0.0)
    assert cone.loc[21, "implied"] == 0.5
    with pytest.raises(ValueError, match="not in the cone"):
        volatility_cone(r, windows=(21,), implied={10: 0.2})


def test_cone_window_longer_than_history():
    r = pd.Series(np.random.default_rng(4).normal(0, 0.01, 50))
    cone = volatility_cone(r, windows=(10, 100))
    assert cone.loc[100, "n_windows"] == 0
    assert np.isnan(cone.loc[100, "q50"])
    assert cone.loc[100, "n_independent"] == 0
    fig, ax = volatility_cone_plot(cone)
    # the empty window is left off the chart
    assert [t.get_text() for t in ax.get_xticklabels()] == ["10"]


def test_hodges_tompkins():
    assert hodges_tompkins_factor(1, 100) == pytest.approx(1 / math.sqrt(1 - 0.01))
    h, n = 21, 230
    expected = 1 / math.sqrt(1 - h / n + (h * h - 1) / (3 * n * n))
    assert hodges_tompkins_factor(h, n) == pytest.approx(expected)
    with pytest.raises(ValueError, match="too long"):
        hodges_tompkins_factor(200, 100)
    r = pd.Series(np.random.default_rng(5).normal(0, 0.01, 250))
    raw = volatility_cone(r, windows=(21,))
    adj = volatility_cone(r, windows=(21,), hodges_tompkins=True)
    factor = hodges_tompkins_factor(21, int(raw.loc[21, "n_windows"]))
    assert adj.loc[21, "q50"] == pytest.approx(raw.loc[21, "q50"] * factor)
    # percentiles are scale-invariant
    assert adj.loc[21, "current_percentile"] == raw.loc[21, "current_percentile"]
    assert adj.attrs["hodges_tompkins"] is True


def test_cone_with_range_estimator():
    ohlc = _simulated_ohlc(n_days=400, seed=9)
    cone = volatility_cone(ohlc, windows=(10, 63), estimator="yang_zhang")
    assert cone.attrs["estimator"] == "yang_zhang"
    assert cone.loc[63, "n_independent"] == 400 // 63
    assert cone["q50"].to_numpy() == pytest.approx(np.full(2, 0.01 * ANN), rel=0.15)


def test_cone_validation():
    r = pd.Series(np.zeros(40))
    with pytest.raises(ValueError, match="quantiles"):
        volatility_cone(r, quantiles=[1.5])
    with pytest.raises(ValueError, match="empty"):
        volatility_cone(r, windows=[])


# -- plot --------------------------------------------------------------------


def test_cone_plot_elements():
    r = pd.Series(np.random.default_rng(8).normal(0, 0.01, 700))
    cone = volatility_cone(r, windows=(10, 21, 63), implied={21: 0.18})
    fig, ax = volatility_cone_plot(cone)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == [
        "min-max",
        "10-90th pct",
        "25-75th pct",
        "median",
        "current",
        "implied",
    ]
    assert len(ax.collections) == 3
    median = next(line for line in ax.lines if line.get_label() == "median")
    assert median.get_ydata() == pytest.approx(cone["q50"].to_numpy() * 100)
    assert ax.get_xscale() == "log"
    assert "close" in ax.get_title()


def test_cone_plot_on_given_axes_in_fractions():
    r = pd.Series(np.random.default_rng(8).normal(0, 0.01, 300))
    cone = volatility_cone(r, windows=(10, 21), quantiles=(0.25, 0.5, 0.75))
    fig, axes = plt.subplots(1, 2)
    out_fig, out_ax = volatility_cone_plot(cone, ax=axes[1], percent=False, title=None)
    assert out_fig is fig and out_ax is axes[1]
    current = next(line for line in out_ax.lines if line.get_label() == "current")
    assert current.get_ydata() == pytest.approx(cone["current"].to_numpy())
    assert out_ax.get_title() == ""
    with pytest.raises(ValueError):
        volatility_cone_plot(pd.DataFrame())


def test_top_level_exports():
    assert rp.volatility_cone is volatility_cone
    assert rp.realized_volatility is realized_volatility
    assert "volatility_cone_plot" in rp.__all__
