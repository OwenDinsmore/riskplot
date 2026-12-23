"""Tests for riskplot.charts.liquidity (spread estimators, liquidation, LVaR)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot import charts  # noqa: E402
from riskplot.charts.liquidity import (  # noqa: E402
    LiquidationSchedule,
    amihud_illiquidity,
    corwin_schultz_spread,
    linear_liquidation_factor,
    liquidation_profile_plot,
    liquidation_schedule,
    liquidity_adjusted_var,
    liquidity_dashboard,
    lvar_plot,
    roll_spread,
    spread_estimates_plot,
    spread_statistics,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# Amihud
# ---------------------------------------------------------------------------


def test_amihud_hand_computed():
    r = pd.Series([0.01, -0.02, 0.03, 0.0])
    dv = pd.Series([1e6, 2e6, 0.0, 4e6])  # zero-volume day excluded
    expected = np.mean([0.01 / 1e6, 0.02 / 2e6, 0.0]) * 1e6
    assert amihud_illiquidity(r, dv) == pytest.approx(expected)


def test_amihud_frame_and_rolling():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.01, (50, 2)), columns=["a", "b"])
    dv = pd.DataFrame({"a": np.full(50, 1e6), "b": np.full(50, 1e8)})
    full = amihud_illiquidity(r, dv)
    assert isinstance(full, pd.Series)
    assert full["a"] > 50 * full["b"]  # 100x less volume, similar returns
    rolled = amihud_illiquidity(r, dv, window=10)
    assert rolled.shape == r.shape
    assert rolled["a"].iloc[-1] == pytest.approx(r["a"].abs().iloc[-10:].mean())


def test_amihud_validation():
    with pytest.raises(ValueError):
        amihud_illiquidity([0.1, 0.2], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        amihud_illiquidity([0.1, 0.2, 0.3], [1, 2, 3], window=1)


# ---------------------------------------------------------------------------
# Roll
# ---------------------------------------------------------------------------


def _roll_prices(n, spread, seed=1, sigma=0.05):
    rng = np.random.default_rng(seed)
    mid = 100 + np.cumsum(rng.normal(0, sigma, n))
    side = rng.choice([-1.0, 1.0], n)
    return pd.Series(mid + side * spread / 2)


def test_roll_recovers_spread_in_price_units():
    p = _roll_prices(200_000, spread=0.2)
    assert roll_spread(p, log=False) == pytest.approx(0.2, rel=0.03)


def test_roll_relative_spread_log():
    p = _roll_prices(200_000, spread=0.2)
    # relative spread ~ 0.2 / ~100
    est = roll_spread(p)
    assert est == pytest.approx(0.2 / p.mean(), rel=0.08)


def test_roll_positive_autocovariance_is_nan():
    # trending changes: positive serial covariance -> spread not identified
    dp = np.repeat([1.0, -1.0], 50)
    p = pd.Series(100 + np.cumsum(dp))
    assert math.isnan(roll_spread(p, log=False))


def test_roll_rolling_shape_and_frame():
    df = pd.DataFrame(
        {"x": _roll_prices(500, 0.2, seed=2), "y": _roll_prices(500, 0.4, seed=3)}
    )
    full = roll_spread(df, log=False)
    assert full["y"] > full["x"]
    rolled = roll_spread(df, window=100, log=False)
    assert rolled.shape == df.shape
    assert rolled.iloc[:2].isna().all().all()


def test_roll_rejects_nonpositive_log_prices():
    with pytest.raises(ValueError):
        roll_spread([1.0, 0.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# Corwin-Schultz
# ---------------------------------------------------------------------------


def test_corwin_schultz_hand_computed():
    h = pd.Series([101.0, 102.0])
    lo = pd.Series([99.0, 100.0])
    beta = math.log(101 / 99) ** 2 + math.log(102 / 100) ** 2
    gamma = math.log(102 / 99) ** 2
    k = 3 - 2 * math.sqrt(2)
    a = (math.sqrt(2 * beta) - math.sqrt(beta)) / k - math.sqrt(gamma / k)
    expected = max(2 * (math.exp(a) - 1) / (1 + math.exp(a)), 0.0)
    assert corwin_schultz_spread(h, lo) == pytest.approx(expected)


def test_corwin_schultz_recovers_simulated_spread():
    rng = np.random.default_rng(5)
    days, steps, s = 3000, 390, 0.01
    sig = 0.02 / math.sqrt(steps)
    logp = np.cumsum(rng.normal(0, sig, days * steps)).reshape(days, steps)
    # continuous trading, close-to-open continuity (no overnight gap)
    mid = 100 * np.exp(logp)
    high = pd.Series(mid.max(axis=1) * (1 + s / 2))
    low = pd.Series(mid.min(axis=1) * (1 - s / 2))
    est = corwin_schultz_spread(high, low, clip_negative=False)
    assert est == pytest.approx(s, abs=0.003)


def test_corwin_schultz_clip_and_rolling():
    rng = np.random.default_rng(7)
    mid = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    high = pd.Series(mid * (1 + np.abs(rng.normal(0, 0.005, 300))))
    low = pd.Series(mid * (1 - np.abs(rng.normal(0, 0.005, 300))))
    clipped = corwin_schultz_spread(high, low)
    raw = corwin_schultz_spread(high, low, clip_negative=False)
    assert clipped >= raw
    assert clipped >= 0
    rolled = corwin_schultz_spread(high, low, window=20)
    assert len(rolled) == 300 and (rolled.dropna() >= 0).all()


def test_corwin_schultz_validation():
    with pytest.raises(ValueError):
        corwin_schultz_spread([1.0, 2.0], [1.5, 1.0])  # low > high
    with pytest.raises(ValueError):
        corwin_schultz_spread([1.0, 2.0], [1.0])


def test_spread_statistics():
    s = pd.DataFrame({"a": [0.001, 0.003], "b": [0.01, 0.01]})
    st = spread_statistics(s)
    assert st.loc["a", "spread_mean"] == pytest.approx(0.002)
    assert st.loc["a", "spread_std"] == pytest.approx(np.std([0.001, 0.003], ddof=1))
    assert st.loc["b", "spread_std"] == 0
    with pytest.raises(ValueError):
        spread_statistics([-0.1, 0.1])


# ---------------------------------------------------------------------------
# liquidation schedule
# ---------------------------------------------------------------------------


def test_schedule_hand_example():
    sched = liquidation_schedule(
        {"A": 100.0, "B": -30.0},
        {"A": 200.0, "B": 1000.0},
        participation=0.1,
        spread=0.002,
        volatility=0.02,
    )
    assert isinstance(sched, LiquidationSchedule)
    t = sched.positions
    assert t.loc["A", "days_to_liquidate"] == pytest.approx(5.0)
    assert (
        t.loc["A", "days"] == 5 and t.loc["B", "days"] == 1
    )  # short: gross 30 < 100 capacity
    assert sched.horizon == 5
    np.testing.assert_allclose(
        sched.remaining["A"].to_numpy(), [100, 80, 60, 40, 20, 0]
    )
    np.testing.assert_allclose(sched.remaining["B"].to_numpy(), [30, 0, 0, 0, 0, 0])
    assert t.loc["A", "spread_cost"] == pytest.approx(0.5 * 0.002 * 100)
    assert t.loc["A", "impact_cost"] == pytest.approx(
        5 * 0.02 * math.sqrt(20 / 200) * 20
    )
    assert t.loc["B", "impact_cost"] == pytest.approx(0.02 * math.sqrt(30 / 1000) * 30)
    assert t.loc["A", "cost_bp"] == pytest.approx(t.loc["A", "total_cost"] / 100 * 1e4)
    frac = sched.liquidated_fraction
    assert frac.iloc[0] == 0 and frac.iloc[-1] == pytest.approx(1.0)
    assert frac.iloc[1] == pytest.approx((20 + 30) / 130)
    assert frac.is_monotonic_increasing
    assert sched.days_to_fraction(0.5) == 2  # 50/130 after day 1, 70/130 after day 2
    assert sched.days_to_fraction(1.0) == 5


def test_schedule_fractional_last_day():
    sched = liquidation_schedule(pd.Series({"X": 25.0}), 100.0, participation=0.1)
    assert sched.positions.loc["X", "days_to_liquidate"] == pytest.approx(2.5)
    assert sched.horizon == 3
    np.testing.assert_allclose(sched.remaining["X"].to_numpy(), [25, 15, 5, 0])
    assert sched.positions.loc["X", "total_cost"] == 0  # no spread/vol given


def test_schedule_impact_falls_with_lower_participation():
    kw = dict(spread=0.0, volatility=0.02)
    fast = liquidation_schedule({"A": 1e6}, {"A": 1e6}, participation=0.5, **kw)
    slow = liquidation_schedule({"A": 1e6}, {"A": 1e6}, participation=0.05, **kw)
    assert (
        slow.positions.loc["A", "impact_cost"] < fast.positions.loc["A", "impact_cost"]
    )
    assert slow.horizon > fast.horizon


def test_schedule_validation():
    with pytest.raises(ValueError):
        liquidation_schedule({"A": 1.0}, {"B": 1.0})
    with pytest.raises(ValueError):
        liquidation_schedule({"A": 1.0}, {"A": 0.0})
    with pytest.raises(ValueError):
        liquidation_schedule({"A": 1.0}, {"A": 1.0}, participation=0.0)
    with pytest.raises(ValueError):
        liquidation_schedule({"A": 1.0}, {"A": 1.0}, spread=-0.1)
    with pytest.raises(ValueError):
        liquidation_schedule({}, {})


# ---------------------------------------------------------------------------
# LVaR
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 7, 20])
def test_linear_liquidation_factor_matches_sum(n):
    brute = math.sqrt(sum(((n - t + 1) / n) ** 2 for t in range(1, n + 1)))
    assert linear_liquidation_factor(n) == pytest.approx(brute)


def test_linear_liquidation_factor_monte_carlo():
    rng = np.random.default_rng(11)
    n, sims = 5, 200_000
    r = rng.normal(0, 1, (sims, n))
    exposure = (n - np.arange(n)) / n
    pnl = r @ exposure
    assert pnl.std() == pytest.approx(linear_liquidation_factor(n), rel=0.01)
    np.testing.assert_allclose(
        linear_liquidation_factor([0.2, 1.0, 2.5]),
        [1.0, 1.0, linear_liquidation_factor(3)],
    )


def test_lvar_hand_computed():
    out = liquidity_adjusted_var(
        {"A": 1000.0, "B": -500.0},
        0.02,
        {"A": 0.001, "B": 0.01},
        0.0005,
        alpha=0.99,
        k=3.0,
    )
    z = stats.norm.ppf(0.99)
    assert out.loc["A", "var"] == pytest.approx(z * 0.02 * 1000)
    assert out.loc["A", "col"] == pytest.approx(0.5 * 1000 * (0.001 + 3 * 0.0005))
    assert out.loc["B", "col"] == pytest.approx(0.5 * 500 * (0.01 + 3 * 0.0005))
    assert out.loc["portfolio", "var"] == pytest.approx(
        out.loc[["A", "B"], "var"].sum()
    )
    assert out.loc["portfolio", "col"] == pytest.approx(
        out.loc[["A", "B"], "col"].sum()
    )
    assert out.loc["A", "lvar"] == pytest.approx(
        out.loc["A", "var"] + out.loc["A", "col"]
    )
    assert out.loc["B", "liquidity_share"] == pytest.approx(
        out.loc["B", "col"] / out.loc["B", "lvar"]
    )
    assert out.loc["portfolio", "value"] == 500


def test_lvar_default_k_is_z():
    out = liquidity_adjusted_var({"A": 1.0}, 0.0, 0.0, 0.01, alpha=0.95)
    assert out.loc["A", "col"] == pytest.approx(0.5 * stats.norm.ppf(0.95) * 0.01)


def test_lvar_correlation_diversifies():
    pos = {"A": 1000.0, "B": 1000.0}
    corr = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=["A", "B"], columns=["A", "B"])
    indep = liquidity_adjusted_var(pos, 0.02, 0.0, correlation=corr)
    z = stats.norm.ppf(0.99)
    assert indep.loc["portfolio", "var"] == pytest.approx(
        z * 0.02 * 1000 * math.sqrt(2)
    )
    # long/short with correlation 1 hedges out
    hedged = liquidity_adjusted_var(
        {"A": 1000.0, "B": -1000.0}, 0.02, 0.001, correlation=corr.replace(0.0, 1.0)
    )
    assert hedged.loc["portfolio", "var"] == pytest.approx(0.0, abs=1e-9)
    assert hedged.loc["portfolio", "col"] > 0


def test_lvar_liquidation_horizon_scaling():
    sched = liquidation_schedule(
        {"A": 100.0, "B": 10.0}, {"A": 100.0, "B": 100.0}, participation=0.1
    )
    out = liquidity_adjusted_var(
        {"A": 100.0, "B": 10.0}, 0.01, 0.0, liquidation_days=sched.positions["days"]
    )
    assert out.loc["A", "horizon_factor"] == pytest.approx(
        linear_liquidation_factor(10)
    )
    assert out.loc["B", "horizon_factor"] == pytest.approx(1.0)


def test_lvar_validation():
    with pytest.raises(ValueError):
        liquidity_adjusted_var({"A": 1.0}, 0.01, 0.0, alpha=0.3)
    with pytest.raises(ValueError):
        liquidity_adjusted_var({"A": 1.0}, {"B": 0.01}, 0.0)
    bad = pd.DataFrame([[1.0, 0.5], [0.4, 1.0]], index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError):
        liquidity_adjusted_var({"A": 1.0, "B": 1.0}, 0.01, 0.0, correlation=bad)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _demo():
    pos = {"Large": 5e6, "Mid": 2e6, "Small": 1e6}
    adv = {"Large": 5e8, "Mid": 2e7, "Small": 1e6}
    sched = liquidation_schedule(
        pos, adv, participation=0.2, spread=0.002, volatility=0.02
    )
    lvar = liquidity_adjusted_var(
        pos, 0.02, 0.002, 0.001, liquidation_days=sched.positions["days"]
    )
    return sched, lvar


def test_plots_return_figures():
    sched, lvar = _demo()
    fig, ax = liquidation_profile_plot(sched)
    assert fig is ax.figure
    fig, ax = lvar_plot(lvar)
    assert len(ax.get_yticklabels()) == 3
    idx = pd.date_range("2024-01-01", periods=30)
    fig, ax = spread_estimates_plot({"roll": pd.Series(np.full(30, 0.001), idx)})
    assert ax.get_ylabel() == "spread (bp)"
    fig, axes = liquidity_dashboard(sched, lvar)
    assert axes.shape == (2, 2)
    fig, axes = liquidity_dashboard(
        sched, lvar, {"cs": pd.Series(np.full(30, 0.002), idx)}
    )
    with pytest.raises(TypeError):
        liquidation_profile_plot("nope")
    with pytest.raises(ValueError):
        lvar_plot(pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError):
        spread_estimates_plot({})


def test_exported_from_charts():
    assert charts.liquidation_schedule is liquidation_schedule
    assert "liquidity_adjusted_var" in charts.__all__
