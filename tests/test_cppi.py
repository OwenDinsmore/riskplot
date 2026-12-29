"""Tests for riskplot.charts.cppi (portfolio insurance and gap risk)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import cppi as cp


def _t_returns(n=1500, mu=0.0004, sigma=0.012, df=4, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-01", periods=n)
    z = rng.standard_t(df, n) / math.sqrt(df / (df - 2))
    return pd.Series(mu + sigma * z, index=idx, name="equity")


# ---------------------------------------------------------------- backtest
def test_hand_computed_two_periods():
    bt = cp.cppi_backtest([0.10, -0.05], multiplier=3, floor=0.8, rf=0.01)
    # t0: V=1, F=0.8, C=0.2, E=0.6, B=0.4 -> V=0.66+0.404=1.064, F=0.808
    assert bt["exposure"].iloc[0] == pytest.approx(0.6)
    assert bt["wealth"].iloc[0] == pytest.approx(1.064)
    assert bt["floor"].iloc[0] == pytest.approx(0.808)
    # t1: C=0.256, E=0.768, B=0.296 -> V=0.7296+0.29896
    assert bt["exposure"].iloc[1] == pytest.approx(0.768 / 1.064)
    assert bt["wealth"].iloc[1] == pytest.approx(0.7296 + 0.296 * 1.01)
    assert bt["cppi_return"].iloc[0] == pytest.approx(0.064)
    assert not bt["breach"].any()


def test_zero_multiplier_is_cash():
    bt = cp.cppi_backtest(_t_returns(50), multiplier=0, rf=0.0001)
    assert (bt["exposure"] == 0).all()
    assert bt["wealth"].iloc[-1] == pytest.approx(1.0001**50)


def test_no_breach_when_no_return_below_minus_one_over_m():
    r = _t_returns().clip(lower=-0.2 + 1e-6)
    bt = cp.cppi_backtest(r, multiplier=5, floor=0.9, max_leverage=None)
    assert bt["breach"].sum() == 0
    assert (bt["wealth"] >= bt["floor"] - 1e-12).all()
    assert bt.attrs["summary"].loc["cppi", "min_wealth_over_floor"] >= 1 - 1e-12


def test_crash_breaches_with_exact_gap_and_locks_in_cash():
    r = pd.Series([0.0, -0.5, 0.3, 0.3])
    bt = cp.cppi_backtest(r, multiplier=4, floor=0.8)
    # t1: C=0.2, E=0.8 -> V = 0.4 + 0.2 = 0.6, gap = 0.2
    assert bt["breach"].tolist() == [False, True, False, False]
    assert bt["gap_loss"].iloc[1] == pytest.approx(0.2)
    assert (bt["exposure"].iloc[2:] == 0).all()
    assert bt["wealth"].iloc[-1] == pytest.approx(0.6)
    s = bt.attrs["summary"]
    assert s.loc["cppi", "n_breaches"] == 1
    assert not s.loc["cppi", "ends_above_floor"]


def test_leverage_cap_binds():
    bt = cp.cppi_backtest(_t_returns(300), multiplier=10, floor=0.5, max_leverage=1.0)
    assert bt["exposure"].max() <= 1 + 1e-12
    unc = cp.cppi_backtest(_t_returns(300), multiplier=10, floor=0.5, max_leverage=None)
    assert unc["exposure"].max() > 1.5


def test_tipp_floor_ratchets():
    r = _t_returns(800, mu=0.001)
    bt = cp.cppi_backtest(r, multiplier=3, floor=0.8, tipp=0.85)
    f = bt["floor"].to_numpy()
    assert np.all(np.diff(f) >= -1e-12)
    peak = np.maximum.accumulate(np.concatenate([[1.0], bt["wealth"].to_numpy()]))[1:]
    assert np.all(f >= 0.85 * peak - 1e-12)
    plain = cp.cppi_backtest(r, multiplier=3, floor=0.8)
    assert bt["floor"].iloc[-1] > plain["floor"].iloc[-1]


def test_band_cuts_turnover_and_costs_are_charged():
    r = _t_returns(600)
    full = cp.cppi_backtest(r, multiplier=4, cost_bps=10)
    banded = cp.cppi_backtest(r, multiplier=4, cost_bps=10, band=0.05)
    # the initial cash -> target trade is the same in both
    assert banded["turnover"].iloc[1:].sum() < 0.7 * full["turnover"].iloc[1:].sum()
    free = cp.cppi_backtest(r, multiplier=4)
    assert full["wealth"].iloc[-1] < free["wealth"].iloc[-1]
    assert full["cost"].sum() == pytest.approx(full["turnover"].sum() * 10 / 1e4)


def test_index_and_rf_series():
    r = _t_returns(100)
    rf = pd.Series(0.0001, index=r.index)
    bt = cp.cppi_backtest(r, rf=rf)
    assert bt.index.equals(r.index)
    with pytest.raises(ValueError):
        cp.cppi_backtest(r, rf=rf.iloc[:50])


@pytest.mark.parametrize(
    "kw",
    [
        dict(multiplier=-1),
        dict(floor=1.2),
        dict(tipp=1.5),
        dict(band=-0.1),
        dict(cost_bps=-1),
        dict(max_leverage=0),
    ],
)
def test_validation(kw):
    with pytest.raises(ValueError):
        cp.cppi_backtest(_t_returns(20), **kw)


def test_rejects_bad_returns():
    with pytest.raises(ValueError):
        cp.cppi_backtest([0.1, -1.5])
    with pytest.raises(ValueError):
        cp.cppi_backtest([0.1])


# ---------------------------------------------------------------- gap risk
def test_gap_risk_matches_lognormal_monte_carlo():
    sigma, mu = 0.6, 0.05
    g = cp.gap_risk([2, 4, 8], sigma, mu, periods_per_year=252)
    rng = np.random.default_rng(0)
    dt = 1 / 252
    x = np.expm1(
        (mu - sigma**2 / 2) * dt
        + sigma * math.sqrt(dt) * rng.standard_normal(4_000_000)
    )
    for m in (4, 8):
        mc = np.mean(x < -1 / m)
        assert g.loc[m, "p_per_rebalance"] == pytest.approx(mc, rel=0.15, abs=2e-6)
    p = g.loc[8, "p_per_rebalance"]
    assert g.loc[8, "p_horizon"] == pytest.approx(1 - (1 - p) ** 252)


def test_gap_risk_monotone_and_zero_below_one():
    g = cp.gap_risk(np.arange(0, 21), 0.25, rebalance_every=5)
    assert (g.loc[[0.0, 1.0], "p_per_rebalance"] == 0).all()
    assert np.all(np.diff(g["p_per_rebalance"].to_numpy()) >= 0)
    weekly = cp.gap_risk([10], 0.25, rebalance_every=5).iloc[0]
    daily = cp.gap_risk([10], 0.25).iloc[0]
    assert weekly["p_per_rebalance"] > daily["p_per_rebalance"]
    with pytest.raises(ValueError):
        cp.gap_risk([2], 0.0)


def test_empirical_gap_frequency():
    r = pd.Series([0.01] * 95 + [-0.3, -0.12, -0.11, -0.06, 0.0])
    e = cp.empirical_gap_frequency(r, [2, 5, 10, 20])
    assert e["n_gaps"].tolist() == [0, 1, 3, 4]
    assert e.attrs["max_safe_multiplier"] == pytest.approx(1 / 0.3)
    assert (e["ci_low"] <= e["frequency"]).all() and (
        e["frequency"] <= e["ci_high"]
    ).all()
    assert e.loc[2.0, "ci_low"] == 0


# ---------------------------------------------------------------- sweep
def test_multiplier_sweep_shape_and_monotone_breach():
    r = _t_returns(1500, sigma=0.02, df=3)
    sw = cp.multiplier_sweep(r, [1, 4, 12, 30], floor=0.85, n_paths=600, seed=1)
    assert list(sw.index) == [
        "m=1",
        "m=4",
        "m=12",
        "m=30",
        "buy_and_hold",
        "constant_mix",
    ]
    assert sw.loc["m=1", "p_any_breach"] == 0
    assert sw.loc["m=30", "p_any_breach"] >= sw.loc["m=4", "p_any_breach"]
    assert sw.loc["m=30", "p_any_breach"] > 0
    assert (
        sw.loc["m=4", "p_end_below_floor"]
        <= sw.loc["buy_and_hold", "p_end_below_floor"]
    )
    assert sw.loc["constant_mix", "mean_exposure"] == pytest.approx(
        sw.loc["m=12", "mean_exposure"]
    )
    again = cp.multiplier_sweep(r, [1, 4, 12, 30], floor=0.85, n_paths=600, seed=1)
    pd.testing.assert_frame_equal(sw, again)
    with pytest.raises(ValueError):
        cp.multiplier_sweep(r, rf=np.zeros(3))


# ---------------------------------------------------------------- payoff
def test_continuous_payoff_matches_fine_simulation():
    rng = np.random.default_rng(7)
    m, floor, sigma, r, T, steps = 3.0, 0.7, 0.2, 0.03, 1.0, 5000
    dt = T / steps
    logret = (0.06 - sigma**2 / 2) * dt + sigma * math.sqrt(dt) * rng.standard_normal(
        (200, steps)
    )
    R = np.expm1(logret)
    rf = np.full(steps, math.expm1(r * dt))
    sim = cp._simulate(R, rf, m, floor, None, None, None, 0.0, True)
    s_ratio = np.exp(logret.sum(axis=1))
    expected = cp.cppi_payoff(s_ratio, m, floor, sigma, r, T)
    np.testing.assert_allclose(sim["wealth"][:, -1], expected, rtol=0.02)
    assert cp.cppi_payoff(1e-6, m, floor, sigma, r, T) == pytest.approx(
        floor * math.exp(r * T)
    )


def test_payoff_is_convex_and_at_least_floor():
    x = np.linspace(0.3, 2.0, 50)
    v = cp.cppi_payoff(x, 4, 0.8, 0.2)
    assert np.all(v >= 0.8)
    assert np.all(np.diff(v, 2) > 0)


# ---------------------------------------------------------------- plots
def test_plots_return_figures():
    r = _t_returns(600)
    bt = cp.cppi_backtest(r, multiplier=6, floor=0.9)
    for fig in (
        cp.cppi_path_plot(bt),
        cp.gap_risk_plot(r),
        cp.gap_risk_plot(sigma=0.2),
        cp.multiplier_sweep_plot(cp.multiplier_sweep(r, n_paths=50)),
        cp.payoff_plot(r, n_paths=50),
        cp.payoff_plot(),
        cp.cppi_dashboard(r),
    ):
        assert isinstance(fig, plt.Figure)
    plt.close("all")
    with pytest.raises(ValueError):
        cp.gap_risk_plot()
