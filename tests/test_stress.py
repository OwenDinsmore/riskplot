"""Tests for riskplot.charts.stress (scenario stress testing)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import norm  # noqa: E402

import riskplot  # noqa: E402
from riskplot.charts.stress import (  # noqa: E402
    FactorShockResult,
    HistoricalStressResult,
    ReverseStressResult,
    _bh_rolling_pnl,
    _max_drawdown,
    factor_shock,
    historical_stress,
    reverse_stress,
    reverse_stress_plot,
    scenario_pnl_plot,
    shock_plot,
    stress_contribution_heatmap,
    stress_dashboard,
    worst_windows,
)


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.fixture
def returns():
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-01", periods=300)
    corr = np.array([[1.0, 0.6, -0.2], [0.6, 1.0, -0.1], [-0.2, -0.1, 1.0]])
    vol = np.array([0.015, 0.02, 0.005])
    cov = np.outer(vol, vol) * corr
    x = rng.multivariate_normal([0.0003, 0.0004, 0.0001], cov, size=300)
    # inject a crash between rows 100 and 109
    x[100:110, 0] -= 0.03
    x[100:110, 1] -= 0.035
    x[100:110, 2] += 0.004
    return pd.DataFrame(x, index=idx, columns=["Equity", "EM", "Bonds"])


@pytest.fixture
def cov4():
    names = ["Equity", "Credit", "Rates", "Gold"]
    vol = np.array([0.18, 0.08, 0.06, 0.15])
    corr = np.array(
        [
            [1.0, 0.6, -0.3, 0.1],
            [0.6, 1.0, -0.1, 0.0],
            [-0.3, -0.1, 1.0, 0.2],
            [0.1, 0.0, 0.2, 1.0],
        ]
    )
    return pd.DataFrame(np.outer(vol, vol) * corr, index=names, columns=names)


W = {"Equity": 0.6, "EM": 0.1, "Bonds": 0.3}


# ------------------------------------------------------------ helpers


def test_max_drawdown_simple_path():
    assert _max_drawdown(np.array([1.1, 0.88, 1.2]), 1.0) == pytest.approx(-0.2)
    assert _max_drawdown(np.array([1.1, 1.2]), 1.0) == 0.0


def test_bh_rolling_pnl_matches_brute_force(returns):
    w = np.array([0.6, 0.1, 0.3])
    x = returns.to_numpy()
    got = _bh_rolling_pnl(x, w, 5)
    brute = [((np.prod(1 + x[s : s + 5], axis=0) - 1) @ w) for s in range(len(x) - 4)]
    np.testing.assert_allclose(got, brute, rtol=1e-12, atol=1e-14)


# ------------------------------------------------------------ worst windows


def test_worst_windows_finds_injected_crash(returns):
    win = worst_windows(returns, W, window=10, n=3)
    assert list(win) == ["worst 1", "worst 2", "worst 3"]
    start, end = win["worst 1"]
    # crash rows 100..109 -> the worst window overlaps them heavily
    pos = returns.index.get_loc(start)
    assert 95 <= pos <= 105
    assert returns.index.get_loc(end) - pos == 9


def test_worst_windows_do_not_overlap(returns):
    win = worst_windows(returns, W, window=15, n=6)
    spans = sorted(
        (returns.index.get_loc(s), returns.index.get_loc(e)) for s, e in win.values()
    )
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 > e1
    # and they are ordered worst first
    res = historical_stress(returns, W, scenarios=win)
    pnl = res.table["pnl"].to_numpy()
    assert np.all(np.diff(pnl) >= -1e-15)


def test_worst_windows_validation(returns):
    with pytest.raises(ValueError, match="window"):
        worst_windows(returns, W, window=0)
    with pytest.raises(ValueError, match="complete rows"):
        worst_windows(returns.iloc[:5], W, window=10)
    with pytest.raises(ValueError, match="n must"):
        worst_windows(returns, W, n=0)


# ------------------------------------------------------------ historical


def test_historical_stress_exact_buy_and_hold(returns):
    scen = {"crash": (returns.index[100], returns.index[109])}
    res = historical_stress(returns, W, scenarios=scen)
    assert isinstance(res, HistoricalStressResult)
    block = returns.iloc[100:110]
    g = (1 + block).prod() - 1
    w = pd.Series(W)[returns.columns]
    assert res.table.loc["crash", "pnl"] == pytest.approx(float((w * g).sum()))
    np.testing.assert_allclose(res.contributions.loc["crash"], (w * g).to_numpy())
    np.testing.assert_allclose(res.contributions.sum(axis=1), res.table["pnl"])
    # path ends at 1 + pnl
    assert res.paths["crash"].iloc[-1] == pytest.approx(
        1 + res.table.loc["crash", "pnl"]
    )
    assert res.table.loc["crash", "n_periods"] == 10
    assert res.table.loc["crash", "worst_asset"] == "Equity"
    assert res.table.loc["crash", "max_drawdown"] <= min(
        res.table.loc["crash", "pnl"], 0
    )
    assert res.worst() == "crash"


def test_historical_stress_drawdown_beyond_end_loss():
    idx = pd.RangeIndex(4)
    r = pd.DataFrame({"A": [0.1, -0.5, 0.5, 0.1]}, index=idx)
    res = historical_stress(r, {"A": 1.0}, scenarios={"s": (0, 3)})
    # path 1.1, 0.55, 0.825, 0.9075 -> dd from 1.1 to 0.55 = -50%
    assert res.table.loc["s", "max_drawdown"] == pytest.approx(-0.5)
    assert res.table.loc["s", "trough"] == 1
    assert res.table.loc["s", "pnl"] == pytest.approx(-0.0925)


def test_historical_stress_simple_sum(returns):
    scen = {"a": (returns.index[0], returns.index[19])}
    res = historical_stress(returns, W, scenarios=scen, compounding=False)
    w = pd.Series(W)[returns.columns]
    assert res.table.loc["a", "pnl"] == pytest.approx(
        float((returns.iloc[:20].sum() * w).sum())
    )
    assert not res.compounding


def test_historical_stress_auto_scenarios_and_equal_weight(returns):
    res = historical_stress(returns, window=10, n_worst=2)
    assert len(res.table) == 2
    np.testing.assert_allclose(res.weights.to_numpy(), 1 / 3)


def test_historical_stress_missing_data_and_unheld_assets(returns):
    r = returns.copy()
    r.iloc[100:110, 2] = np.nan
    scen = {"crash": (r.index[100], r.index[109])}
    with pytest.raises(ValueError, match="no returns for held assets"):
        historical_stress(r, W, scenarios=scen)
    res = historical_stress(r, {"Equity": 0.5, "EM": 0.5}, scenarios=scen)
    assert res.contributions.loc["crash", "Bonds"] == 0.0


def test_historical_stress_validation(returns):
    with pytest.raises(TypeError):
        historical_stress(returns.to_numpy(), W)
    with pytest.raises(ValueError, match="unknown assets"):
        historical_stress(returns, {"Nope": 1.0})
    with pytest.raises(ValueError, match="selects no rows"):
        historical_stress(returns, W, scenarios={"x": ("1990-01-01", "1990-02-01")})
    with pytest.raises(ValueError, match="pair"):
        historical_stress(returns, W, scenarios={"x": "2020"})
    with pytest.raises(ValueError, match="-1"):
        historical_stress(returns - 2.0, W)
    with pytest.raises(ValueError, match="all zero"):
        historical_stress(returns, [0, 0, 0])
    with pytest.raises(ValueError, match="no scenarios"):
        historical_stress(returns, W, scenarios={})


def test_historical_stress_unsorted_index_is_sorted(returns):
    shuffled = returns.sample(frac=1.0, random_state=0)
    scen = {"crash": (returns.index[100], returns.index[109])}
    a = historical_stress(returns, W, scenarios=scen)
    b = historical_stress(shuffled, W, scenarios=scen)
    assert a.table.loc["crash", "pnl"] == pytest.approx(b.table.loc["crash", "pnl"])


# ------------------------------------------------------------ factor shock


def test_factor_shock_matches_conditional_gaussian(cov4):
    w = {"Equity": 0.4, "Credit": 0.3, "Rates": 0.2, "Gold": 0.1}
    res = factor_shock(cov4, {"Equity": -0.3}, weights=w)
    assert isinstance(res, FactorShockResult)
    s = cov4.to_numpy()
    beta = s[1:, 0] / s[0, 0]
    np.testing.assert_allclose(res.table["expected"].to_numpy()[1:], beta * -0.3)
    assert res.table.loc["Equity", "expected"] == -0.3
    assert res.table.loc["Equity", "std"] == 0.0
    cond = s[1:, 1:] - np.outer(s[1:, 0], s[0, 1:]) / s[0, 0]
    np.testing.assert_allclose(res.conditional_cov.to_numpy(), cond, atol=1e-14)
    np.testing.assert_allclose(res.table["std"].to_numpy()[1:], np.sqrt(np.diag(cond)))
    wv = np.array([0.4, 0.3, 0.2, 0.1])
    assert res.pnl == pytest.approx(float(wv @ res.table["expected"].to_numpy()))
    assert res.pnl_std == pytest.approx(np.sqrt(wv[1:] @ cond @ wv[1:]))
    z = norm.ppf(0.975)
    assert res.pnl_band[0] == pytest.approx(res.pnl - z * res.pnl_std)
    assert res.contributions.sum() == pytest.approx(res.pnl)
    # negatively correlated rates rally when equity sells off
    assert res.table.loc["Rates", "expected"] > 0


def test_factor_shock_with_mu_and_two_shocks(cov4):
    mu = pd.Series([0.01, 0.005, 0.002, 0.003], index=cov4.index)
    shocks = {"Equity": -0.2, "Rates": 0.05}
    res = factor_shock(cov4, shocks, weights=[0.25] * 4, mu=mu, confidence=0.9)
    s = cov4.to_numpy()
    si, ui = [0, 2], [1, 3]
    dev = np.array([-0.2, 0.05]) - mu.to_numpy()[si]
    expect = mu.to_numpy()[ui] + s[np.ix_(ui, si)] @ np.linalg.solve(
        s[np.ix_(si, si)], dev
    )
    np.testing.assert_allclose(res.table["expected"].to_numpy()[ui], expect)
    assert res.confidence == 0.9
    assert not res.rank_deficient


def test_factor_shock_monte_carlo_agreement(cov4):
    rng = np.random.default_rng(1)
    s = cov4.to_numpy()
    x = rng.multivariate_normal(np.zeros(4), s, size=400_000)
    # condition on Equity in a thin slab around -0.3
    sel = np.abs(x[:, 0] + 0.3) < 0.01
    res = factor_shock(cov4, {"Equity": -0.3})
    np.testing.assert_allclose(
        x[sel, 1:].mean(axis=0), res.table["expected"].to_numpy()[1:], atol=0.01
    )


def test_factor_shock_redundant_factors_pinv(cov4):
    # duplicate Equity as a perfectly correlated factor
    names = list(cov4.index) + ["Equity2"]
    s = np.zeros((5, 5))
    s[:4, :4] = cov4.to_numpy()
    s[4, :4] = s[0, :4]
    s[:4, 4] = s[:4, 0]
    s[4, 4] = s[0, 0]
    c = pd.DataFrame(s, index=names, columns=names)
    res = factor_shock(c, {"Equity": -0.3, "Equity2": -0.3}, weights={"Credit": 1.0})
    single = factor_shock(cov4, {"Equity": -0.3}, weights={"Credit": 1.0})
    assert res.rank_deficient
    assert res.pnl == pytest.approx(single.pnl)


def test_factor_shock_validation(cov4):
    with pytest.raises(ValueError, match="at least one"):
        factor_shock(cov4, {})
    with pytest.raises(ValueError, match="unknown"):
        factor_shock(cov4, {"Oil": -0.1})
    with pytest.raises(ValueError, match="confidence"):
        factor_shock(cov4, {"Equity": -0.1}, confidence=1.5)
    bad = cov4.copy()
    bad.iloc[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        factor_shock(bad, {"Equity": -0.1})
    with pytest.raises(ValueError, match="semi-definite"):
        factor_shock(-cov4, {"Equity": -0.1})
    with pytest.raises(ValueError, match="mu is missing"):
        factor_shock(cov4, {"Equity": -0.1}, mu={"Equity": 0.0})


def test_factor_shock_all_assets_shocked(cov4):
    shocks = dict(zip(cov4.index, [-0.1, -0.05, 0.02, 0.03]))
    res = factor_shock(cov4, shocks, weights=[0.25] * 4)
    assert res.pnl_std == 0.0
    assert res.pnl == pytest.approx(0.25 * sum(shocks.values()))


def test_factor_shock_accepts_array_cov(cov4):
    res = factor_shock(cov4.to_numpy(), {"asset_0": -0.3})
    ref = factor_shock(cov4, {"Equity": -0.3})
    np.testing.assert_allclose(
        res.table["expected"].to_numpy(), ref.table["expected"].to_numpy()
    )


# ------------------------------------------------------------ reverse stress


def test_reverse_stress_closed_form_meets_constraint(cov4):
    w = pd.Series([0.5, 0.3, 0.1, 0.1], index=cov4.index)
    res = reverse_stress(cov4, w, loss=0.15)
    assert isinstance(res, ReverseStressResult)
    assert float(w @ res.scenario) == pytest.approx(-0.15)
    assert res.contributions.sum() == pytest.approx(-0.15)
    sd = np.sqrt(w @ cov4.to_numpy() @ w)
    assert res.distance == pytest.approx(0.15 / sd)
    assert res.probability == pytest.approx(norm.cdf(-0.15 / sd))
    # Mahalanobis distance of the scenario equals reported distance
    d = np.sqrt(res.scenario @ np.linalg.solve(cov4.to_numpy(), res.scenario))
    assert d == pytest.approx(res.distance)


def test_reverse_stress_is_the_minimum_distance_solution(cov4):
    w = np.array([0.5, 0.3, 0.1, 0.1])
    s_inv = np.linalg.inv(cov4.to_numpy())
    res = reverse_stress(cov4, w, loss=0.1)
    opt = minimize(
        lambda x: x @ s_inv @ x,
        x0=np.full(4, -0.1),
        constraints=[{"type": "eq", "fun": lambda x: w @ x + 0.1}],
        method="SLSQP",
        options={"ftol": 1e-14},
    )
    np.testing.assert_allclose(res.scenario.to_numpy(), opt.x, atol=1e-6)


def test_reverse_stress_with_mu_and_hedge_rallies(cov4):
    mu = pd.Series([0.02, 0.01, 0.0, 0.0], index=cov4.index)
    w = {"Equity": 1.0}
    res = reverse_stress(cov4, w, loss=0.2, mu=mu)
    assert res.expected_pnl == pytest.approx(0.02)
    assert res.scenario["Equity"] == pytest.approx(-0.2)
    assert res.distance == pytest.approx(0.22 / 0.18)
    assert res.scenario["Rates"] > 0  # negatively correlated
    assert res.z_scores["Equity"] == pytest.approx(-0.22 / 0.18)
    summ = res.summary()
    assert list(summ.columns) == ["move", "z", "weight", "contribution"]


def test_reverse_stress_validation(cov4):
    with pytest.raises(ValueError, match="required"):
        reverse_stress(cov4, None, loss=0.1)
    z = pd.DataFrame(np.zeros((2, 2)), index=["a", "b"], columns=["a", "b"])
    with pytest.raises(ValueError, match="zero variance"):
        reverse_stress(z, [0.5, 0.5], loss=0.1)
    with pytest.raises(ValueError, match="finite"):
        reverse_stress(cov4, [0.25] * 4, loss=float("inf"))


# ------------------------------------------------------------ plots


def test_plots_render(returns, cov4):
    hist = historical_stress(returns, W, window=10, n_worst=3)
    shock = factor_shock(cov4, {"Equity": -0.25}, weights=[0.4, 0.3, 0.2, 0.1])
    rev = reverse_stress(cov4, [0.4, 0.3, 0.2, 0.1], loss=0.1)

    fig, ax = scenario_pnl_plot(hist)
    assert len(ax.patches) == 3
    assert ax.get_legend() is not None
    fig, ax = stress_contribution_heatmap(hist)
    assert ax.images[0].get_array().shape == (3, 3)
    fig, ax = stress_contribution_heatmap(shock)
    assert ax.images[0].get_array().shape == (1, 4)
    stress_contribution_heatmap(rev, pct=False, annotate=False)
    fig, ax = shock_plot(shock)
    assert len(ax.patches) == 4
    assert "Factor shock" in ax.get_title()
    fig, ax = reverse_stress_plot(rev)
    assert "Reverse stress" in ax.get_title()
    assert any("σ" in t.get_text() for t in ax.texts)

    fig, axes = stress_dashboard(hist, shock, rev)
    assert set(axes) == {"scenarios", "contributions", "shock", "reverse"}
    fig, axes = stress_dashboard(reverse=rev)
    assert set(axes) == {"reverse"}
    fig, axes = stress_dashboard(hist, shock)
    assert sum(a.get_visible() for a in fig.axes if a.get_label() != "<colorbar>") >= 3


def test_plot_type_errors(cov4):
    with pytest.raises(TypeError):
        scenario_pnl_plot("x")
    with pytest.raises(TypeError):
        stress_contribution_heatmap("x")
    with pytest.raises(TypeError):
        shock_plot("x")
    with pytest.raises(TypeError):
        reverse_stress_plot("x")
    with pytest.raises(ValueError):
        stress_dashboard()


def test_plot_on_given_axes(returns):
    hist = historical_stress(returns, W, window=10, n_worst=2)
    fig, ax = plt.subplots()
    f2, a2 = scenario_pnl_plot(hist, ax=ax, pct=False, title=None)
    assert a2 is ax and f2 is fig


def test_top_level_exports():
    for name in [
        "historical_stress",
        "worst_windows",
        "factor_shock",
        "reverse_stress",
        "stress_dashboard",
        "scenario_pnl_plot",
    ]:
        assert hasattr(riskplot, name)
        assert hasattr(riskplot.charts, name)
