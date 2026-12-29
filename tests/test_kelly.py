"""Tests for riskplot.charts.kelly (growth-optimal sizing)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import kelly as kl


def _gauss(n=2000, mu=0.0005, sigma=0.01, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.Series(mu + sigma * rng.standard_normal(n), index=idx, name="strat")


def _two_point(p=0.6, b=1.0, a=1.0, n=1000):
    wins = int(round(p * n))
    return pd.Series([b] * wins + [-a] * (n - wins), dtype=float)


# ------------------------------------------------------------------ bets
def test_kelly_bet_closed_form():
    r = kl.kelly_bet(0.6, 1.0)
    assert r["f"] == pytest.approx(0.2)
    g = 0.6 * math.log(1.2) + 0.4 * math.log(0.8)
    assert r["growth"] == pytest.approx(g)
    assert r["edge"] == pytest.approx(0.2)
    # no edge -> no bet
    r = kl.kelly_bet(0.4, 1.0)
    assert r["f"] == 0 and r["f_unconstrained"] < 0 and r["growth"] == 0


def test_kelly_bet_partial_loss():
    # win 2 w.p. 0.5, lose half the stake otherwise: f* = 0.5/0.5 - 0.5/2 = 0.75
    assert kl.kelly_bet(0.5, 2.0, 0.5)["f"] == pytest.approx(0.75)
    with pytest.raises(ValueError):
        kl.kelly_bet(1.2, 1.0)


def test_empirical_matches_discrete_bet():
    for p, b, a in [(0.6, 1.0, 1.0), (0.5, 2.0, 0.5), (0.55, 1.5, 0.8)]:
        res = kl.kelly_fraction(_two_point(p, b, a), n_boot=0)
        assert res.f_star == pytest.approx(kl.kelly_bet(p, b, a)["f"], abs=1e-6)


def test_empirical_is_maximum_and_respects_ruin_bound():
    r = _gauss()
    res = kl.kelly_fraction(r, n_boot=0)
    x = r.to_numpy()
    for f in (res.f_star * 0.9, res.f_star * 1.1):
        assert np.mean(np.log1p(f * x)) < res.growth
    assert res.bounds[1] == pytest.approx(-1 / x.min())
    assert res.f_star < res.bounds[1]


def test_gaussian_close_for_small_returns():
    res = kl.kelly_fraction(_gauss(n=5000, sigma=0.005), n_boot=0)
    assert res.f_gaussian == pytest.approx(res.f_star, rel=0.05)
    assert res.growth_gaussian == pytest.approx(res.growth, rel=0.05)


def test_risk_free_rate_shifts_fraction():
    r = _gauss(mu=0.0006)
    base = kl.kelly_fraction(r, n_boot=0)
    with_rf = kl.kelly_fraction(r, rf=0.0002, n_boot=0)
    assert with_rf.f_star < base.f_star
    assert with_rf.f_gaussian == pytest.approx(
        (r.mean() - 0.0002) / r.var(ddof=1), rel=1e-9
    )


def test_unbounded_needs_cap():
    r = pd.Series([0.01, 0.02, 0.03, 0.015])
    with pytest.raises(ValueError, match="unbounded"):
        kl.kelly_fraction(r, n_boot=0)
    res = kl.kelly_fraction(r, n_boot=0, max_leverage=5)
    assert res.f_star == pytest.approx(5, rel=1e-5)


def test_bootstrap_ci_covers_and_summary():
    r = _gauss(n=3000)
    res = kl.kelly_fraction(r, n_boot=200, block=10, seed=4)
    lo, hi = res.ci
    assert lo < res.f_star < hi
    s = res.summary()
    assert 0 <= s["p_f_negative"] <= 1
    # half Kelly gives ~75% of full growth under (near) Gaussian returns
    assert s["growth_half_kelly"] / s["growth_at_f_star"] == pytest.approx(
        0.75, abs=0.03
    )


def test_input_validation():
    with pytest.raises(ValueError):
        kl.kelly_fraction([0.1, -1.5, 0.2, 0.1])
    with pytest.raises(ValueError):
        kl.kelly_fraction([0.1, 0.2])


# ---------------------------------------------------------------- curves
def test_growth_curve_peaks_at_f_star():
    r = _gauss()
    res = kl.kelly_fraction(r, n_boot=0)
    curve = kl.growth_curve(r)
    f_best = curve["empirical"].idxmax()
    step = np.diff(curve.index)[0]
    assert abs(f_best - res.f_star) <= step
    # growth at twice Kelly is about zero
    two = kl.growth_curve(r, fractions=[2 * res.f_star])
    assert abs(two["gaussian"].iloc[0]) < 0.1 * res.growth


def test_growth_curve_ruin_is_minus_inf():
    r = pd.Series([0.5, -0.5, 0.2, -0.1])
    curve = kl.growth_curve(r, fractions=[0.5, 2.5])
    assert np.isfinite(curve["empirical"].iloc[0])
    assert curve["empirical"].iloc[1] == -np.inf


# ---------------------------------------------------------------- multi
def test_multi_kelly_matches_gaussian_and_constraints():
    rng = np.random.default_rng(7)
    n = 4000
    z = rng.standard_normal((n, 3))
    chol = np.linalg.cholesky([[1, 0.3, 0.1], [0.3, 1, 0.2], [0.1, 0.2, 1]])
    x = 0.004 * z @ chol.T + np.array([0.0003, 0.0002, -0.0001])
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    w = kl.multi_kelly(df)
    assert w.attrs["converged"]
    np.testing.assert_allclose(
        w.loc[["a", "b", "c"], "empirical"],
        w.loc[["a", "b", "c"], "gaussian"],
        rtol=0.1,
    )
    assert w.loc["growth", "empirical"] >= w.loc["growth", "gaussian"] - 1e-9
    lo = kl.multi_kelly(df, long_only=True)
    assert (lo.loc[["a", "b", "c"], "empirical"] >= -1e-8).all()
    capped = kl.multi_kelly(df, max_gross=2.0)
    assert capped.loc[["a", "b", "c"], "empirical"].abs().sum() <= 2.0 + 1e-4


def test_multi_kelly_single_asset_equals_scalar():
    r = _gauss()
    w = kl.multi_kelly(r.to_frame())
    assert w.loc["strat", "empirical"] == pytest.approx(
        kl.kelly_fraction(r, n_boot=0).f_star, rel=1e-3
    )


# ----------------------------------------------------- estimation error
def test_estimation_adjusted_formula_and_monte_carlo():
    mu, sigma, n = 0.0005, 0.01, 1000
    r = _gauss(n=n, mu=mu, sigma=sigma, seed=3)
    adj = kl.estimation_adjusted(r)
    assert 0 <= adj["c_star"] < 1
    assert adj["sharpe2"] == pytest.approx(adj["sharpe2_naive"] - 1 / n)
    t = adj["table"]
    assert t["expected_growth"].idxmax() == pytest.approx(adj["c_star"], abs=0.1)
    # Monte Carlo: realised growth of c * estimated Kelly vs the formula
    rng = np.random.default_rng(0)
    s2 = (mu / sigma) ** 2
    c = 0.5
    mu_hat = mu + sigma / math.sqrt(n) * rng.standard_normal(200_000)
    f = c * mu_hat / sigma**2
    sim = np.mean(f * mu - 0.5 * f**2 * sigma**2)
    assert sim == pytest.approx(c * s2 - c**2 * (s2 + 1 / n) / 2, rel=0.02)


def test_estimation_adjusted_no_edge():
    r = _gauss(n=200, mu=0.0, seed=9)
    r = r - r.mean() + 0.0001  # Sharpe^2 well below 1/n: no detectable edge
    adj = kl.estimation_adjusted(r)
    assert adj["sharpe2_naive"] < 1 / 200
    assert adj["c_star"] == 0 and adj["sharpe2"] == 0


# -------------------------------------------------------- drawdown risk
def test_prob_ever_below_known_values():
    assert kl.prob_ever_below(0.5, 1.0) == pytest.approx(0.5)
    assert kl.prob_ever_below(0.5, 0.5) == pytest.approx(0.125)
    assert kl.prob_ever_below(0.3, 2.0) == 1.0
    out = kl.prob_ever_below(np.array([0.5, 0.8]), np.array([1.0, 1.0]))
    np.testing.assert_allclose(out, [0.5, 0.8])
    with pytest.raises(ValueError):
        kl.prob_ever_below(1.2, 1.0)


def test_prob_ever_below_monte_carlo():
    # fine-step lognormal with known Kelly; finite horizon long enough that
    # most of the probability mass of hitting 0.5 is realised
    rng = np.random.default_rng(5)
    mu, sigma, dt = 0.1, 0.2, 1 / 50
    f_star = mu / sigma**2
    c = 1.0
    f = c * f_star
    steps, paths = 50 * 200, 1500
    drift = (f * mu - 0.5 * f**2 * sigma**2) * dt
    hit = np.zeros(paths, dtype=bool)
    lw = np.zeros(paths)
    for _ in range(steps):
        lw += drift + f * sigma * math.sqrt(dt) * rng.standard_normal(paths)
        hit |= lw <= math.log(0.5)
    assert hit.mean() == pytest.approx(kl.prob_ever_below(0.5, c), abs=0.06)


def test_simulate_wealth_orders_risk():
    r = _gauss(n=2000, mu=0.0006, sigma=0.012)
    tab = kl.simulate_wealth(r, horizon=252, n_paths=800, seed=2)
    assert list(tab.index) == [0.25, 0.5, 1.0, 1.5, 2.0]
    assert tab["p_drawdown"].is_monotonic_increasing
    assert tab["wealth_p05"].iloc[0] > tab["wealth_p05"].iloc[-1]
    assert tab.loc[2.0, "median_growth"] < tab.loc[1.0, "median_growth"]
    assert (tab["p_ruin"] == 0).all()


def test_simulate_wealth_ruin_paths():
    r = pd.Series([0.5, -0.4, 0.3, -0.2] * 50)
    tab, paths = kl.simulate_wealth(
        r, multiples=[3.0], f_star=1.0, horizon=50, n_paths=100, keep_paths=True
    )
    assert tab.loc[3.0, "p_ruin"] > 0
    assert np.isneginf(paths[3.0]).any()
    assert tab.loc[3.0, "p_below_floor"] >= tab.loc[3.0, "p_ruin"]


# -------------------------------------------------------- point in time
def test_rolling_kelly_no_look_ahead():
    r = _gauss(n=800)
    base = kl.rolling_kelly(r, window=100, fraction=0.5)
    shocked = r.copy()
    shocked.iloc[500:] = shocked.iloc[500:] * 3 - 0.01
    alt = kl.rolling_kelly(shocked, window=100, fraction=0.5)
    cut = r.index[500]
    pd.testing.assert_series_equal(
        base["leverage"].loc[:cut], alt["leverage"].loc[:cut]
    )
    # first sized return is window + lag rows in
    assert base.index[0] == r.index[100]


def test_rolling_kelly_leverage_and_summary():
    r = _gauss(n=1500, mu=0.001)
    res = kl.rolling_kelly(r, window=200, fraction=1.0, max_leverage=2.0)
    assert res["leverage"].between(0, 2.0).all()
    s = res.attrs["summary"]
    assert s.loc["full_sample_kelly", "look_ahead"]
    assert not s.loc["rolling_kelly", "look_ahead"]
    expected = (r.loc[res.index] * res["leverage"]).add(1).pipe(np.log).sum()
    assert res["log_wealth"].iloc[-1] == pytest.approx(expected)


def test_rolling_kelly_shrink_and_costs():
    r = _gauss(n=1500, mu=0.0003)
    plain = kl.rolling_kelly(r, window=250)
    shrunk = kl.rolling_kelly(r, window=250, shrink=True)
    assert (shrunk["leverage"] <= plain["leverage"] + 1e-12).all()
    costly = kl.rolling_kelly(r, window=250, cost_bps=10)
    assert costly["log_wealth"].iloc[-1] < plain["log_wealth"].iloc[-1]
    exp = kl.rolling_kelly(r, window=250, expanding=True)
    assert len(exp) == len(plain)
    with pytest.raises(ValueError):
        kl.rolling_kelly(r, lag=0)


# ------------------------------------------------------------------ plots
def test_plots_return_figures():
    r = _gauss(n=800)
    fig, ax = kl.growth_curve_plot(r)
    assert ax.get_lines()
    plt.close(fig)
    fig, ax = kl.drawdown_risk_plot()
    assert len(ax.get_lines()) == 5
    plt.close(fig)
    fig, ax = kl.wealth_fan_plot(r, horizon=50, n_paths=100)
    plt.close(fig)
    fig, axes = kl.rolling_kelly_plot(kl.rolling_kelly(r, window=100))
    assert len(axes) == 2
    plt.close(fig)
    fig = kl.kelly_dashboard(r, window=100)
    assert len(fig.axes) == 6
    plt.close(fig)


def test_rolling_kelly_full_sample_row_uses_same_clip():
    r = _gauss(n=1500, mu=0.001)
    res = kl.rolling_kelly(r, window=200, fraction=0.5, max_leverage=3.0)
    live = r.loc[res.index]
    f_full = kl.kelly_fraction(live, n_boot=0).f_star
    s = res.attrs["summary"]
    assert s.loc["full_sample_kelly", "mean_leverage"] == pytest.approx(
        min(0.5 * f_full, 3.0), rel=1e-6
    )
