"""Tests for riskplot.charts.cvaropt (mean-CVaR optimisation)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import cvaropt as co


def _crash_assets(t=1500, seed=1):
    """Asset C has lower volatility than B but a fat left tail."""
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0004, 0.010, t)
    b = rng.normal(0.0004, 0.012, t)
    crash = rng.random(t) < 0.02
    c = np.where(crash, -0.05, rng.normal(0.0014, 0.004, t))
    return pd.DataFrame({"A": a, "B": b, "C": c})


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


# ---------------------------------------------------------------- risk measure
def test_var_cvar_integer_tail():
    r = -np.arange(1, 101, dtype=float)  # losses 1..100
    var, cvar = co.historical_var_cvar(r, alpha=0.95)
    assert var == 95.0
    assert cvar == pytest.approx(np.mean([96, 97, 98, 99, 100]) + 0.0 * 95)
    # RU formula: 95 + (1+2+3+4+5)/5 = 98
    assert cvar == pytest.approx(98.0)


def test_var_cvar_fractional_tail():
    # T = 10, alpha = 0.75 -> tail mass 2.5 scenarios: 10, 9 and half of 8
    r = -np.arange(1, 11, dtype=float)
    var, cvar = co.historical_var_cvar(r, alpha=0.75)
    assert var == 8.0
    assert cvar == pytest.approx((10 + 9 + 0.5 * 8) / 2.5)


def test_var_cvar_validation():
    with pytest.raises(ValueError):
        co.historical_var_cvar([0.1, 0.2], alpha=1.0)
    with pytest.raises(ValueError):
        co.historical_var_cvar(np.ones((5, 2)))
    with pytest.raises(ValueError):
        co.historical_var_cvar(np.ones((5, 2)), weights=[1.0])


# ---------------------------------------------------------------- optimisation
def test_lp_objective_equals_direct_cvar_and_brute_force():
    df = _crash_assets(400)[["A", "C"]]
    p = co.min_cvar_portfolio(df, alpha=0.9)
    _, direct = co.historical_var_cvar(df, p.weights.to_numpy(), alpha=0.9)
    assert p.cvar == pytest.approx(direct, rel=1e-9)
    grid = np.linspace(0, 1, 2001)
    cv = [co.historical_var_cvar(df, [g, 1 - g], alpha=0.9)[1] for g in grid]
    assert p.cvar <= min(cv) + 1e-9
    assert p.weights["A"] == pytest.approx(grid[int(np.argmin(cv))], abs=2e-3)


def test_constraints_respected():
    df = _crash_assets(500)
    base = co.min_cvar_portfolio(df, upper=0.5).expected_return
    top = co.max_return_portfolio(df, upper=0.5).expected_return
    target = 0.5 * (base + top)
    p = co.min_cvar_portfolio(df, upper=0.5, target_return=target)
    assert p.weights.sum() == pytest.approx(1.0)
    assert (p.weights <= 0.5 + 1e-9).all() and (p.weights >= -1e-12).all()
    assert p.expected_return >= target - 1e-10
    with pytest.raises(ValueError):
        co.min_cvar_portfolio(df, target_return=1.0)
    with pytest.raises(ValueError):
        co.min_cvar_portfolio(df, upper=0.2)  # 3 * 0.2 < 1


def test_long_short_reduces_cvar():
    df = _crash_assets(500)
    lo = co.min_cvar_portfolio(df)
    ls = co.min_cvar_portfolio(df, lower=-1.0, upper=2.0)
    assert ls.cvar <= lo.cvar + 1e-12
    assert ls.weights.sum() == pytest.approx(1.0)


def test_min_cvar_penalises_crash_asset_vs_min_variance():
    df = _crash_assets()
    mc = co.min_cvar_portfolio(df, alpha=0.99)
    mv = co.min_variance_portfolio(df, alpha=0.99)
    assert mc.weights["C"] < mv.weights["C"]
    assert mc.cvar < mv.cvar
    assert mv.volatility <= mc.volatility + 1e-12


def test_gaussian_min_cvar_close_to_min_variance():
    rng = np.random.default_rng(3)
    cov = np.array([[1.0, 0.3, 0.1], [0.3, 1.5, 0.2], [0.1, 0.2, 2.0]]) * 1e-4
    r = rng.multivariate_normal([0, 0, 0], cov, size=20000)
    mc = co.min_cvar_portfolio(r, alpha=0.9)
    mv = co.min_variance_portfolio(r)
    np.testing.assert_allclose(mc.weights, mv.weights, atol=0.03)


def test_min_variance_matches_closed_form():
    rng = np.random.default_rng(4)
    r = rng.normal(size=(300, 3)) * [0.01, 0.02, 0.015]
    mv = co.min_variance_portfolio(r, lower=-10, upper=10)
    inv = np.linalg.inv(np.cov(r, rowvar=False))
    w = inv.sum(axis=1) / inv.sum()
    np.testing.assert_allclose(mv.weights, w, atol=1e-6)


def test_max_return_portfolio():
    df = _crash_assets(500)
    p = co.max_return_portfolio(df, upper=0.6)
    best = df.mean().sort_values(ascending=False)
    assert p.weights[best.index[0]] == pytest.approx(0.6)
    assert p.weights[best.index[1]] == pytest.approx(0.4)


def test_frontier_monotone_and_dominates():
    df = _crash_assets(800)
    f = co.cvar_frontier(df, alpha=0.95, n_points=8)
    mc = f[f["method"] == "min_cvar"]
    assert len(mc) == 8
    assert np.all(np.diff(mc["cvar"].to_numpy()) >= -1e-10)
    assert np.all(np.diff(mc["expected_return"].to_numpy()) >= -1e-10)
    mv = f[f["method"] == "min_variance"]
    assert (mv["cvar_gap"] >= -1e-8).all()
    assert {"w_A", "w_B", "w_C"} <= set(f.columns)


def test_compare_portfolios():
    df = _crash_assets(500)
    mc = co.min_cvar_portfolio(df)
    out = co.compare_portfolios(df, {"mc": mc, "eq": np.full(3, 1 / 3)})
    assert list(out.index) == ["mc", "eq"]
    assert out.loc["mc", "cvar"] <= out.loc["eq", "cvar"] + 1e-12
    assert out.loc["mc", "cvar"] >= out.loc["mc", "var"]


def test_markdown_and_dict():
    p = co.min_cvar_portfolio(_crash_assets(300))
    assert "CVaR" in p.to_markdown()
    assert set(p.to_dict()["weights"]) == {"A", "B", "C"}


# ---------------------------------------------------------------- backtest
def test_backtest_no_lookahead():
    df = _crash_assets(600)
    bt = co.backtest_cvar(df, window=200, step=50, n_boot=0)
    changed = df.copy()
    changed.iloc[450:] = changed.iloc[450:] * 5.0  # alter only the future
    bt2 = co.backtest_cvar(changed, window=200, step=50, n_boot=0)
    for name in bt.weights:
        early = bt.weights[name].index < df.index[451]
        pd.testing.assert_frame_equal(bt.weights[name][early], bt2.weights[name][early])
    np.testing.assert_allclose(bt.returns.iloc[:250], bt2.returns.iloc[:250])


def test_backtest_structure_and_realised_returns():
    df = _crash_assets(700)
    bt = co.backtest_cvar(df, window=250, step=100, n_boot=200, seed=1)
    assert len(bt.returns) == 450
    assert set(bt.summary.index) == {"min_cvar", "min_variance", "equal_weight"}
    assert set(bt.differences.index) == {"min_variance", "equal_weight"}
    # first holding period uses the first rebalance weights
    w0 = bt.weights["min_cvar"].iloc[0].to_numpy()
    np.testing.assert_allclose(
        bt.returns["min_cvar"].iloc[:100], df.iloc[250:350].to_numpy() @ w0
    )
    d = bt.differences.loc["equal_weight"]
    assert d["ci_low"] <= d["diff"] + 1e-12 or d["ci_high"] >= d["diff"]
    assert 0.0 <= d["p_value"] <= 1.0
    assert "Rolling backtest" in bt.to_markdown()


def test_backtest_custom_strategy_and_errors():
    df = _crash_assets(300)

    def only_a(est):
        return pd.Series({"A": 1.0})

    bt = co.backtest_cvar(df, window=100, step=50, strategies={"a": only_a}, n_boot=0)
    np.testing.assert_allclose(bt.returns["a"], df["A"].iloc[100:])
    with pytest.raises(ValueError):
        co.backtest_cvar(df, window=400)
    with pytest.raises(ValueError):
        co.backtest_cvar(df, window=100, strategies={"bad": lambda e: [1.0]})


def test_backtest_bootstrap_size_under_null():
    # two identical rules -> difference exactly 0, p == 1
    df = _crash_assets(400)
    eq = lambda e: np.full(3, 1 / 3)  # noqa: E731
    bt = co.backtest_cvar(
        df,
        window=100,
        step=50,
        strategies={"x": eq, "y": eq},
        reference="x",
        n_boot=100,
    )
    assert bt.differences.loc["y", "diff"] == 0.0
    assert bt.differences.loc["y", "p_value"] == 1.0


# ---------------------------------------------------------------- stability
def test_weight_stability():
    df = _crash_assets(500)
    st = co.weight_stability(df, n_boot=40, seed=2)
    assert st.boot_weights.shape[1] == 3
    np.testing.assert_allclose(st.boot_weights.sum(axis=1), 1.0, atol=1e-9)
    # a resampled optimum can never beat the full-sample optimum on full data
    assert (st.full_sample_cvar >= st.full_sample.cvar - 1e-10).all()
    assert st.cvar_penalty >= 0
    assert st.in_sample_optimism < 0  # resample optima look better in-sample
    assert (st.summary["p_held"].between(0, 1)).all()


# ---------------------------------------------------------------- plots
def test_plots_and_dashboard():
    df = _crash_assets(400)
    f = co.cvar_frontier(df, n_points=5)
    assert co.frontier_plot(f, show_assets=df) is not None
    assert co.frontier_weights_plot(f) is not None
    mc = co.min_cvar_portfolio(df)
    assert co.loss_distribution_plot(df, {"mc": mc, "eq": np.full(3, 1 / 3)})
    bt = co.backtest_cvar(df, window=150, step=50, n_boot=30)
    assert co.backtest_plot(bt) is not None
    st = co.weight_stability(df, n_boot=10)
    assert co.weight_stability_plot(st) is not None
    fig, axes = co.cvaropt_dashboard(df, n_points=4, n_boot=20, step=50)
    assert axes.shape == (2, 2)
