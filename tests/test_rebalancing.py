"""Tests for riskplot.charts.rebalancing (rebalancing policy risk)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import rebalancing as rb
from riskplot.charts.rebalancing import Policy

TARGET = np.array([0.6, 0.4])


def _returns(n=1500, seed=3, dates=True, vol=(0.012, 0.004), mu=(0.0004, 0.0001)):
    rng = np.random.default_rng(seed)
    x = np.column_stack([m + s * rng.standard_normal(n) for m, s in zip(mu, vol)])
    idx = pd.bdate_range("2018-01-01", periods=n) if dates else pd.RangeIndex(n)
    return pd.DataFrame(x, index=idx, columns=["equity", "bonds"])


# ------------------------------------------------------------ mechanics
def test_buy_and_hold_matches_closed_form():
    r = _returns(300)
    res = rb.backtest_rebalancing(r, TARGET, Policy("none"))
    expect = (TARGET * np.cumprod(1 + r.to_numpy(), axis=0)).sum(axis=1)
    np.testing.assert_allclose(res.wealth.to_numpy(), expect, rtol=1e-12)
    assert res.turnover.sum() == 0 and res.summary["rebalances"] == 0
    # drifted weights are value shares of each holding
    hold = TARGET * np.cumprod(1 + r.to_numpy(), axis=0)
    np.testing.assert_allclose(
        res.drifted.to_numpy(), hold / hold.sum(axis=1, keepdims=True), rtol=1e-12
    )


def test_every_period_is_constant_mix_with_zero_tracking_error():
    r = _returns(300)
    res = rb.backtest_rebalancing(r, TARGET, Policy("periodic", every=1))
    np.testing.assert_allclose(
        res.wealth.to_numpy(), np.cumprod(1 + r.to_numpy() @ TARGET), rtol=1e-12
    )
    np.testing.assert_allclose(res.weights.to_numpy(), np.tile(TARGET, (300, 1)))
    assert res.summary["tracking_error"] == pytest.approx(0, abs=1e-14)


def test_band_limits_equal_none_and_constant_mix():
    r = _returns(400)
    huge = rb.backtest_rebalancing(r, TARGET, Policy("band", band=1.0))
    none = rb.backtest_rebalancing(r, TARGET, Policy("none"))
    np.testing.assert_allclose(huge.wealth, none.wealth)
    zero = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.0))
    cm = rb.backtest_rebalancing(r, TARGET, Policy("periodic", every=1))
    np.testing.assert_allclose(zero.wealth, cm.wealth)


def test_hand_computed_turnover_and_cost():
    r = pd.DataFrame({"a": [0.10, 0.0], "b": [-0.10, 0.0]})
    res = rb.backtest_rebalancing(
        r, [0.5, 0.5], Policy("periodic", every=1), cost_bps=100
    )
    # after period 1: a = 0.55/1.0, b = 0.45 -> trade 0.05 each way = 0.10
    assert res.drifted.iloc[0].tolist() == pytest.approx([0.55, 0.45])
    assert res.turnover.iloc[0] == pytest.approx(0.10)
    assert res.costs.iloc[0] == pytest.approx(0.001)
    assert res.wealth.iloc[0] == pytest.approx(1.0 * (1 - 0.001))
    assert res.turnover.iloc[1] == pytest.approx(0)


def test_costs_reduce_wealth_by_product_of_cost_factors():
    r = _returns(500)
    free = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.02))
    paid = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.02), cost_bps=25)
    # same trade dates and turnover (weights do not depend on costs)
    np.testing.assert_allclose(free.turnover, paid.turnover)
    factor = np.prod(1 - 25e-4 * free.turnover.to_numpy())
    assert paid.wealth.iloc[-1] == pytest.approx(free.wealth.iloc[-1] * factor)
    assert paid.summary["cost_per_year"] > 0


def test_band_rule_trades_only_when_breached_and_resets():
    r = _returns(1500)
    band = 0.03
    res = rb.backtest_rebalancing(r, TARGET, Policy("band", band=band))
    dev = np.abs(res.drifted.to_numpy() - TARGET).max(axis=1)
    traded = res.turnover.to_numpy() > 0
    assert traded.any()
    assert (dev[traded] > band).all() and (dev[~traded] <= band + 1e-12).all()
    np.testing.assert_allclose(
        res.weights.to_numpy()[traded], np.tile(TARGET, (traded.sum(), 1))
    )
    np.testing.assert_allclose(res.weights.sum(axis=1), 1.0)


def test_relative_band():
    r = _returns(1500)
    res = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.1, relative=True))
    rel = np.abs(res.drifted.to_numpy() / TARGET - 1).max(axis=1)
    traded = res.turnover.to_numpy() > 0
    assert (rel[traded] > 0.1).all() and (rel[~traded] <= 0.1 + 1e-12).all()


def test_partial_rebalance_closes_fraction_of_gap():
    r = _returns(200)
    res = rb.backtest_rebalancing(r, TARGET, Policy("periodic", every=10, fraction=0.5))
    i = 9
    gap_before = res.drifted.iloc[i].to_numpy() - TARGET
    gap_after = res.weights.iloc[i].to_numpy() - TARGET
    np.testing.assert_allclose(gap_after, 0.5 * gap_before)
    assert res.turnover.iloc[i] == pytest.approx(0.5 * np.abs(gap_before).sum())


def test_calendar_month_end_trades_on_last_day_of_each_month():
    r = _returns(260)
    res = rb.backtest_rebalancing(r, TARGET, Policy("calendar", freq="ME"))
    trade_days = res.turnover[res.turnover > 0].index
    months = r.index.to_period("M")
    expected = r.index[np.r_[months[1:] != months[:-1], False]]
    assert list(trade_days) == list(expected)
    with pytest.raises(TypeError):
        rb.backtest_rebalancing(
            r.reset_index(drop=True), TARGET, Policy("calendar", freq="ME")
        )


def test_calendar_plus_band_is_subset_of_calendar():
    r = _returns(1000)
    cal = rb.backtest_rebalancing(r, TARGET, Policy("calendar", freq="ME"))
    both = rb.backtest_rebalancing(r, TARGET, Policy("calendar", freq="ME", band=0.02))
    a = set(cal.turnover[cal.turnover > 0].index)
    b = set(both.turnover[both.turnover > 0].index)
    assert b and b < a


def test_no_look_ahead():
    r = _returns(600)
    r2 = r.copy()
    r2.iloc[400:] = r2.iloc[400:] * -3
    for p in [Policy("band", band=0.02), Policy("calendar", freq="QE")]:
        a = rb.backtest_rebalancing(r, TARGET, p)
        b = rb.backtest_rebalancing(r2, TARGET, p)
        np.testing.assert_allclose(a.wealth.iloc[:400], b.wealth.iloc[:400])
        np.testing.assert_allclose(a.turnover.iloc[:400], b.turnover.iloc[:400])


def test_target_as_series_and_validation():
    r = _returns(100)
    s = pd.Series({"bonds": 0.4, "equity": 0.6})
    a = rb.backtest_rebalancing(r, s, Policy("band", band=0.01))
    b = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.01))
    np.testing.assert_allclose(a.wealth, b.wealth)
    with pytest.raises(ValueError):
        rb.backtest_rebalancing(r, [0.5, 0.6])
    with pytest.raises(ValueError):
        rb.backtest_rebalancing(r, [1.2, -0.2])
    bad = r.copy()
    bad.iloc[3, 0] = np.nan
    with pytest.raises(ValueError):
        rb.backtest_rebalancing(bad, TARGET)
    with pytest.raises(ValueError):
        Policy("band")
    with pytest.raises(ValueError):
        Policy("periodic", every=0)
    with pytest.raises(ValueError):
        Policy("band", band=0.1, fraction=0)
    with pytest.raises(ValueError):
        Policy("weekly")


def test_policy_labels():
    assert Policy("none").label == "buy-and-hold"
    assert Policy("periodic", every=1).label == "constant mix"
    assert Policy("calendar", freq="QE", band=0.02).label == "calendar QE + band 0.02"
    assert Policy("band", band=0.2, relative=True).label == "rel band 0.2"
    assert Policy("band", band=0.05, name="mine").label == "mine"


# ------------------------------------------------------------ comparison
def test_compare_policies_table():
    r = _returns(1000)
    t = rb.compare_policies(r, TARGET, cost_bps=10)
    assert {"buy-and-hold", "constant mix", "calendar ME", "band 0.05"} <= set(t.index)
    # costs are the only source of tracking error for the constant mix
    assert 0 < t.loc["constant mix", "tracking_error"] < 1e-3
    assert t.loc["buy-and-hold", "turnover_per_year"] == 0
    assert (
        t.loc["constant mix", "turnover_per_year"]
        > t.loc["calendar QE", "turnover_per_year"]
    )
    assert t.loc["buy-and-hold", "max_drift"] >= t.loc["band 0.05", "max_drift"]
    with pytest.raises(ValueError):
        rb.compare_policies(
            r, TARGET, [Policy("none"), Policy("band", band=1.0, name="buy-and-hold")]
        )


def test_band_frontier_trade_off():
    r = _returns(2500, seed=7)
    f = rb.band_frontier(r, TARGET, bands=[0.0, 0.01, 0.03, 0.1, 0.5])
    assert list(f.index) == [0.0, 0.01, 0.03, 0.1, 0.5]
    assert f["turnover_per_year"].iloc[0] > f["turnover_per_year"].iloc[2]
    assert f["turnover_per_year"].iloc[-1] == 0
    assert f["tracking_error"].iloc[0] == pytest.approx(0, abs=1e-12)
    assert f["tracking_error"].iloc[-1] > f["tracking_error"].iloc[1]
    assert f["max_drift"].is_monotonic_increasing


# ------------------------------------------------------------ diversification
def test_diversification_return_matches_variance_approximation():
    # two uncorrelated volatile assets, equal drift: rebalancing adds growth
    r = _returns(20000, seed=11, vol=(0.02, 0.02), mu=(0.0003, 0.0003))
    d = rb.diversification_return(r, [0.5, 0.5])
    # theory: 0.5 * (0.5*s^2 + 0.5*s^2 - 0.5*s^2) = 0.25 s^2 per period
    theory = 0.25 * 0.02**2 * 252
    assert d["diversification_return"] == pytest.approx(theory, rel=0.1)
    assert d["approximation"] == pytest.approx(d["diversification_return"], rel=0.05)
    assert d["constant_mix"] - d["weighted_assets"] == pytest.approx(
        d["diversification_return"]
    )
    # holding path log growth equals the buy-and-hold backtest
    bh = rb.backtest_rebalancing(r, [0.5, 0.5], Policy("none"))
    assert d["buy_and_hold"] == pytest.approx(
        math.log(bh.wealth.iloc[-1]) / len(r) * 252
    )


def test_diversification_return_zero_for_identical_assets():
    r = _returns(500)
    r["bonds"] = r["equity"]
    d = rb.diversification_return(r, TARGET)
    assert d["diversification_return"] == pytest.approx(0, abs=1e-12)
    assert d["approximation"] == pytest.approx(0, abs=1e-12)


# ------------------------------------------------------------ bootstrap
def test_policy_bootstrap_shapes_and_reference():
    r = _returns(400)
    ps = [Policy("none"), Policy("periodic", every=1), Policy("band", band=0.03)]
    b = rb.policy_bootstrap(r, TARGET, ps, n_boot=40, block=20, seed=1)
    assert list(b.index) == ["buy-and-hold", "constant mix", "band 0.03"]
    assert b.loc["buy-and-hold"].drop("p_positive").abs().max() == pytest.approx(0)
    assert (b["ci_low"] <= b["ci_high"]).all()
    full = {p.label: rb.backtest_rebalancing(r, TARGET, p).returns for p in ps}
    gap = (
        np.log1p(full["constant mix"]).mean() - np.log1p(full["buy-and-hold"]).mean()
    ) * 252
    assert b.loc["constant mix", "gap"] == pytest.approx(gap)
    b2 = rb.policy_bootstrap(r, TARGET, ps, n_boot=40, block=20, seed=1)
    pd.testing.assert_frame_equal(b, b2)
    with pytest.raises(ValueError):
        rb.policy_bootstrap(r, TARGET, ps, block=0)


def test_bootstrap_detects_rebalancing_premium():
    # equal drift, uncorrelated, high vol: constant mix should beat holding
    r = _returns(3000, seed=5, vol=(0.025, 0.025), mu=(0.0002, 0.0002))
    ps = [Policy("none"), Policy("periodic", every=1)]
    b = rb.policy_bootstrap(r, [0.5, 0.5], ps, n_boot=60, block=50, seed=2)
    assert b.loc["constant mix", "boot_mean"] > 0


# ------------------------------------------------------------ plots
def test_plots_render():
    r = _returns(500)
    res = rb.backtest_rebalancing(r, TARGET, Policy("band", band=0.02))
    ax = rb.weight_drift_plot(res, TARGET)
    assert "rebalances" in ax.get_title()
    t = rb.compare_policies(r, TARGET)
    axes = rb.policy_comparison_plot(t)
    assert len(axes) == 3
    ax = rb.band_frontier_plot(rb.band_frontier(r, TARGET))
    assert ax.get_lines()
    fig = rb.rebalancing_dashboard(r, pd.Series(TARGET, index=r.columns), cost_bps=5)
    assert len(fig.axes) == 4
    plt.close("all")
