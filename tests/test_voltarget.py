"""Tests for riskplot.charts.voltarget (volatility targeting)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import voltarget as vt


def _regime_returns(t=3000, seed=3, mean=0.0004):
    """Persistent calm/turbulent regimes with the same mean return."""
    rng = np.random.default_rng(seed)
    state = np.zeros(t, dtype=int)
    for i in range(1, t):
        stay = 0.99 if state[i - 1] == 0 else 0.97
        state[i] = state[i - 1] if rng.random() < stay else 1 - state[i - 1]
    vol = np.where(state == 0, 0.006, 0.025)
    idx = pd.bdate_range("2010-01-01", periods=t)
    return pd.Series(mean + vol * rng.standard_normal(t), index=idx, name="strat")


def _iid(t=2500, sd=0.01, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=t)
    return pd.Series(rng.normal(0.0003, sd, t), index=idx)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


# ---------------------------------------------------------------- forecast
def test_forecast_has_no_lookahead():
    r = _iid(300)
    base = vt.vol_forecast(r, halflife=10, min_periods=10)
    shocked = r.copy()
    shocked.iloc[150] = 0.5
    after = vt.vol_forecast(shocked, halflife=10, min_periods=10)
    # forecasts up to and including row 150 are unchanged
    pd.testing.assert_series_equal(base.iloc[:151], after.iloc[:151])
    assert after.iloc[151] > base.iloc[151] * 3


def test_rolling_forecast_matches_manual():
    r = _iid(200)
    fc = vt.vol_forecast(r, method="rolling", window=30, min_periods=30)
    t = 120
    manual = math.sqrt(np.mean(r.iloc[t - 30 : t].to_numpy() ** 2) * 252)
    assert fc.iloc[t] == pytest.approx(manual)
    assert fc.iloc[:30].isna().all()
    assert np.isfinite(fc.iloc[30])


def test_extra_lag_shifts_forecast():
    r = _iid(200)
    f1 = vt.vol_forecast(r, lag=1)
    f2 = vt.vol_forecast(r, lag=2)
    pd.testing.assert_series_equal(f1.shift(1), f2)


# ---------------------------------------------------------------- strategy
def test_targeting_stabilises_vol_in_regimes():
    r = _regime_returns()
    res = vt.vol_target(r, target_vol=0.10, halflife=10, max_leverage=5)
    assert res.realised_vol == pytest.approx(0.10, rel=0.15)
    _, tr = vt.tracking_table(res)
    assert tr["vol_stabilised"]
    assert tr["vol_of_vol_scaled"] < 0.6 * tr["vol_of_vol_unscaled"]
    assert tr["share_in_band"] > tr["unscaled_share_in_band"]
    b = vt.bias_statistic(res)
    assert 0.9 < b["bias"] < 1.2


def test_leverage_bounds_and_cap_share():
    r = _iid(1000, sd=0.002)  # ~3% vol: a 10% target wants ~3x leverage
    res = vt.vol_target(r, target_vol=0.10, max_leverage=1.5, min_leverage=0.2)
    lev = res.leverage.to_numpy()
    assert lev.max() <= 1.5 + 1e-12 and lev.min() >= 0.2 - 1e-12
    assert res.cap_share > 0.9
    assert res.summary()["cap_share"] == res.cap_share


def test_costs_and_turnover_accounting():
    r = _regime_returns(800)
    res = vt.vol_target(r, cost_bps=10, max_leverage=3)
    f = res.frame
    assert f["turnover"].iloc[0] == pytest.approx(f["leverage"].iloc[0])
    np.testing.assert_allclose(
        f["turnover"].iloc[1:], np.abs(np.diff(f["leverage"].to_numpy()))
    )
    np.testing.assert_allclose(f["cost"], f["turnover"] * 10 / 1e4)
    np.testing.assert_allclose(f["net"], f["leverage"] * f["returns"] - f["cost"])
    assert res.cost_drag == pytest.approx(f["cost"].mean() * 252)


def test_band_reduces_turnover():
    r = _regime_returns(1500)
    a = vt.vol_target(r, band=0.0, max_leverage=5)
    b = vt.vol_target(r, band=0.2, max_leverage=5)
    assert b.annual_turnover < 0.5 * a.annual_turnover
    # inside the band the position is held unchanged
    lev = b.leverage.to_numpy()
    assert np.mean(np.diff(lev) == 0) > 0.5


def test_invalid_inputs():
    r = _iid(100)
    with pytest.raises(ValueError):
        vt.vol_target(r, target_vol=0)
    with pytest.raises(ValueError):
        vt.vol_target(r, min_leverage=3, max_leverage=2)
    with pytest.raises(ValueError):
        vt.vol_forecast(r, lag=0)
    with pytest.raises(ValueError):
        vt.vol_forecast(r, method="garch")
    with pytest.raises(ValueError):
        vt.vol_target(pd.DataFrame({"a": r, "b": r}))
    with pytest.raises(ValueError):
        vt.vol_target(r.iloc[:5])
    with pytest.raises(ValueError):
        vt.vol_target(r.replace(r.iloc[3], np.inf))


# -------------------------------------------------------------- evaluation
def test_bias_flags_underforecast():
    r = _iid(3000, sd=0.01)
    # risk jumps permanently; a slow rolling forecast lags behind
    r.iloc[1500:] *= 2.0
    res = vt.vol_target(r, method="rolling", window=1000, min_periods=1000)
    b = vt.bias_statistic(res)
    assert b["bias"] > 1.1
    assert b["verdict"] == "under-forecast"
    assert b["ci_low"] < b["bias"] < b["ci_high"]


def test_bias_unbiased_for_constant_vol():
    r = _iid(3000, sd=0.01)
    res = vt.vol_target(r, method="rolling", window=250, min_periods=250)
    b = vt.bias_statistic(res)
    assert abs(b["bias"] - 1) < 0.05
    assert b["verdict"] == "unbiased"


def test_compare_scaling_regimes_positive_alpha():
    r = _regime_returns(4000, seed=11)
    res = vt.vol_target(r, halflife=10, max_leverage=5)
    comp = vt.compare_scaling(res, n_boot=300, seed=1)
    tab = comp["table"]
    assert tab.loc["scaled", "sharpe"] > tab.loc["unscaled", "sharpe"]
    assert comp["spanning"]["alpha"] > 0 and comp["spanning"]["alpha_t"] > 2
    assert comp["sharpe_diff"]["ci_low"] < comp["sharpe_diff"]["diff"]
    assert comp["sharpe_diff"]["diff"] < comp["sharpe_diff"]["ci_high"]
    # matched row has the unscaled volatility and the scaled Sharpe
    assert tab.loc["scaled_matched", "ann_vol"] == pytest.approx(
        tab.loc["unscaled", "ann_vol"]
    )
    assert tab.loc["scaled_matched", "sharpe"] == pytest.approx(
        tab.loc["scaled", "sharpe"]
    )
    # fat tails of the regime mix are removed by scaling
    assert tab.loc["scaled", "excess_kurtosis"] < tab.loc["unscaled", "excess_kurtosis"]


def test_compare_scaling_null_constant_vol():
    r = _iid(2500, seed=21)
    res = vt.vol_target(r, method="rolling", window=250, min_periods=250)
    comp = vt.compare_scaling(res, n_boot=400, seed=2)
    sd = comp["sharpe_diff"]
    assert sd["ci_low"] < 0 < sd["ci_high"]
    assert sd["p_value"] > 0.05
    assert comp["spanning"]["beta"] > 0


def test_cvar_fractional_tail():
    r = -np.arange(1, 101, dtype=float)  # losses 1..100
    assert vt._cvar(r, 0.95) == pytest.approx(98.0)
    # 2.5 worst: (100 + 99 + 0.5*98) / 2.5
    assert vt._cvar(r, 0.975) == pytest.approx((100 + 99 + 49) / 2.5)


def test_newey_west_matches_ols_point():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 0.5 + 2 * x + rng.normal(size=500)
    beta, se, _, _ = vt._newey_west_ols(y, x, lags=0)
    np.testing.assert_allclose(beta, np.polyfit(x, y, 1)[::-1], rtol=1e-10)
    assert np.all(se > 0)


def test_tracking_table_by_year_and_block():
    r = _regime_returns(1300)
    res = vt.vol_target(r)
    table, _ = vt.tracking_table(res)
    assert list(table.index) == sorted(set(res.frame.index.year))
    res2 = vt.vol_target(r.reset_index(drop=True))
    table2, _ = vt.tracking_table(res2, block=250)
    assert table2["n"].iloc[0] == 250


def test_target_sweep_turnover_falls_with_halflife():
    r = _regime_returns(1500)
    sw = vt.target_sweep(r, halflives=(5, 20, 80), max_leverage=5)
    assert list(sw.index) == [5, 20, 80]
    assert sw["annual_turnover"].is_monotonic_decreasing
    sw2 = vt.target_sweep(r, halflives=(20, 60), method="rolling")
    assert len(sw2) == 2


# ------------------------------------------------------------------- plots
def test_plots_and_dashboard():
    r = _regime_returns(900)
    res = vt.vol_target(r, cost_bps=5, max_leverage=1.2)
    for fn in (vt.vol_tracking_plot, vt.leverage_plot, vt.wealth_plot, vt.bias_plot):
        assert fn(res) is not None
    sw = vt.target_sweep(r, halflives=(5, 20))
    assert vt.sweep_plot(sw) is not None
    fig = vt.voltarget_dashboard(res, sweep=sw)
    assert len(fig.axes) == 6
    fig2 = vt.voltarget_dashboard(res)
    assert len(fig2.axes) == 4
