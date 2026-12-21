"""Tests for riskplot.charts.frontier (mean-variance efficient frontier)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import riskplot  # noqa: E402
from riskplot.charts.frontier import (  # noqa: E402
    _max_return_weights,
    efficient_frontier,
    estimate_inputs,
    frontier_plot,
    frontier_weights_plot,
    portfolio_stats,
)


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.fixture
def four_assets():
    names = ["Bonds", "Credit", "Equity", "EM"]
    mu = pd.Series([0.03, 0.045, 0.07, 0.09], index=names)
    vol = np.array([0.05, 0.08, 0.16, 0.22])
    corr = np.array(
        [
            [1.0, 0.5, -0.1, 0.0],
            [0.5, 1.0, 0.3, 0.35],
            [-0.1, 0.3, 1.0, 0.7],
            [0.0, 0.35, 0.7, 1.0],
        ]
    )
    cov = pd.DataFrame(np.outer(vol, vol) * corr, index=names, columns=names)
    return mu, cov


def _random_long_only(rng, p, n):
    w = rng.dirichlet(np.ones(p), size=n)
    return w


# ---------------------------------------------------------------- inputs


def test_estimate_inputs_sample_matches_pandas():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0.0005, 0.01, (500, 3)), columns=list("abc"))
    mu, cov = estimate_inputs(df, periods_per_year=252)
    np.testing.assert_allclose(mu.to_numpy(), df.mean().to_numpy() * 252)
    np.testing.assert_allclose(cov.to_numpy(), df.cov().to_numpy() * 252)
    assert "shrinkage" not in cov.attrs


def test_estimate_inputs_drops_incomplete_rows():
    df = pd.DataFrame(
        {"a": [0.01, np.nan, 0.02, -0.01], "b": [0.0, 0.01, np.inf, 0.02]}
    )
    mu, cov = estimate_inputs(df, periods_per_year=1)
    kept = df.iloc[[0, 3]]
    np.testing.assert_allclose(mu.to_numpy(), kept.mean().to_numpy())


def _lw_reference(x):
    """Direct (loop) Ledoit-Wolf 2004 formula for cross-checking."""
    n, p = x.shape
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / n
    m = np.trace(s) / p
    d2 = np.sum((s - m * np.eye(p)) ** 2)
    b_bar2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in xc) / n**2
    delta = min(b_bar2, d2) / d2
    return delta * m * np.eye(p) + (1 - delta) * s, delta


def test_ledoit_wolf_matches_reference_formula():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(60, 5))
    x = a @ rng.normal(size=(5, 5)) * 0.01
    df = pd.DataFrame(x, columns=list("vwxyz"))
    mu, cov = estimate_inputs(df, periods_per_year=1, shrinkage="ledoit_wolf")
    ref, delta = _lw_reference(x)
    np.testing.assert_allclose(cov.to_numpy(), ref, rtol=1e-10, atol=1e-16)
    assert cov.attrs["shrinkage"] == pytest.approx(delta)
    assert 0 < delta < 1


def test_ledoit_wolf_shrinks_more_with_fewer_observations():
    rng = np.random.default_rng(2)
    # non-spherical truth, so the identity target is wrong and large samples
    # should lean on the sample covariance
    scales = np.linspace(0.5, 3.0, 10)
    x = rng.normal(size=(2000, 10)) * scales * 0.01
    _, few = estimate_inputs(pd.DataFrame(x[:30]), 1, shrinkage="ledoit_wolf")
    _, many = estimate_inputs(pd.DataFrame(x), 1, shrinkage="ledoit_wolf")
    assert few.attrs["shrinkage"] > many.attrs["shrinkage"]
    assert many.attrs["shrinkage"] < 0.2


def test_fixed_shrinkage_endpoints():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(100, 3))
    df = pd.DataFrame(x)
    _, c0 = estimate_inputs(df, 1, shrinkage=0.0)
    _, c1 = estimate_inputs(df, 1, shrinkage=1.0)
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / 100
    np.testing.assert_allclose(c0.to_numpy(), s)
    np.testing.assert_allclose(c1.to_numpy(), np.trace(s) / 3 * np.eye(3))


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"periods_per_year": 0}, ValueError),
        ({"shrinkage": "oas"}, ValueError),
        ({"shrinkage": 1.5}, ValueError),
    ],
)
def test_estimate_inputs_bad_args(kwargs, exc):
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(10, 2)))
    with pytest.raises(exc):
        estimate_inputs(df, **kwargs)


def test_estimate_inputs_rejects_non_frame_and_short_data():
    with pytest.raises(TypeError):
        estimate_inputs(np.zeros((5, 2)))
    with pytest.raises(ValueError, match="2 complete rows"):
        estimate_inputs(pd.DataFrame({"a": [0.1], "b": [0.2]}))


# ---------------------------------------------------------------- closed form


def test_closed_form_minimum_variance_and_tangency(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.02, bounds=None)
    s = cov.to_numpy()
    inv = np.linalg.inv(s)
    one = np.ones(4)
    w_mv = inv @ one / (one @ inv @ one)
    np.testing.assert_allclose(res.min_variance.weights.to_numpy(), w_mv, atol=1e-12)
    w_t = inv @ (mu.to_numpy() - 0.02)
    w_t /= w_t.sum()
    np.testing.assert_allclose(res.tangency.weights.to_numpy(), w_t, atol=1e-12)
    assert res.method == "closed_form"
    # tangency has the highest Sharpe of any frontier point
    assert res.tangency.sharpe >= res.frontier["sharpe"].max() - 1e-12


def test_closed_form_frontier_is_minimum_variance_for_each_target(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, bounds=None, n_points=15)
    s = cov.to_numpy()
    rng = np.random.default_rng(4)
    for i in [1, 5, 10, 14]:
        w = res.weights.iloc[i].to_numpy()
        assert w.sum() == pytest.approx(1.0)
        assert w @ mu.to_numpy() == pytest.approx(res.frontier["return"].iloc[i])
        # any perturbation that keeps sum and return fixed raises variance
        for _ in range(20):
            d = rng.normal(size=4)
            basis = np.vstack([np.ones(4), mu.to_numpy()])
            d -= basis.T @ np.linalg.lstsq(basis.T, d, rcond=None)[0]
            v = w + 0.05 * d
            assert v @ s @ v >= w @ s @ w - 1e-14


def test_closed_form_hyperbola_identity(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, bounds=None, n_points=30)
    inv = np.linalg.inv(cov.to_numpy())
    one = np.ones(4)
    m = mu.to_numpy()
    a, b, c = one @ inv @ one, one @ inv @ m, m @ inv @ m
    d = a * c - b**2
    r = res.frontier["return"].to_numpy()
    np.testing.assert_allclose(
        res.frontier["volatility"] ** 2, (a * r**2 - 2 * b * r + c) / d, rtol=1e-10
    )


def test_closed_form_no_tangency_when_rf_above_min_variance_return(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.2, bounds=None)
    assert res.tangency is None
    assert "none" in res.summary()


def test_closed_form_equal_returns_collapses_to_min_variance(four_assets):
    _, cov = four_assets
    mu = pd.Series(0.05, index=cov.index)
    res = efficient_frontier(mu, cov, bounds=None)
    assert len(res.frontier) == 1
    assert res.frontier["volatility"].iloc[0] == pytest.approx(
        res.min_variance.volatility
    )


def test_closed_form_max_return_must_exceed_min_variance(four_assets):
    mu, cov = four_assets
    with pytest.raises(ValueError, match="max_return"):
        efficient_frontier(mu, cov, bounds=None, max_return=0.0)


# ---------------------------------------------------------------- constrained


def test_long_only_frontier_basic_properties(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.02, n_points=25)
    assert res.method == "slsqp"
    W = res.weights.to_numpy()
    assert (W >= -1e-9).all() and (W <= 1 + 1e-9).all()
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-8)
    r = res.frontier["return"].to_numpy()
    v = res.frontier["volatility"].to_numpy()
    assert np.all(np.diff(r) > 0)
    assert np.all(np.diff(v) > -1e-9)  # efficient branch: risk rises with return
    # top of the long-only frontier is 100% in the highest-return asset
    assert r[-1] == pytest.approx(0.09)
    assert res.weights.iloc[-1]["EM"] == pytest.approx(1.0, abs=1e-6)


def test_long_only_dominates_random_portfolios(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, n_points=60)
    rng = np.random.default_rng(5)
    s, m = cov.to_numpy(), mu.to_numpy()
    for w in _random_long_only(rng, 4, 300):
        r = w @ m
        v = np.sqrt(w @ s @ w)
        if r < res.frontier["return"].iloc[0]:
            assert v >= res.min_variance.volatility - 1e-9
        else:
            fv = np.interp(r, res.frontier["return"], res.frontier["volatility"])
            # linear interpolation over-states frontier vol slightly (convex curve)
            assert v >= fv - 2e-4


def test_long_only_matches_closed_form_when_bounds_do_not_bind(four_assets):
    mu, cov = four_assets
    free = efficient_frontier(mu, cov, risk_free=0.02, bounds=None)
    # the unconstrained tangency is long-only here, so wide bounds must agree
    assert (free.tangency.weights > 0).all()
    wide = efficient_frontier(mu, cov, risk_free=0.02, bounds=(-5, 5))
    np.testing.assert_allclose(
        wide.tangency.weights.to_numpy(), free.tangency.weights.to_numpy(), atol=1e-5
    )
    np.testing.assert_allclose(
        wide.min_variance.weights.to_numpy(),
        free.min_variance.weights.to_numpy(),
        atol=1e-6,
    )


def test_tangency_beats_grid_and_random(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.02, n_points=10)
    assert res.tangency.sharpe >= res.frontier["sharpe"].max() - 1e-10
    rng = np.random.default_rng(6)
    s, m = cov.to_numpy(), mu.to_numpy()
    w = _random_long_only(rng, 4, 2000)
    sh = (w @ m - 0.02) / np.sqrt(np.einsum("ij,jk,ik->i", w, s, w))
    assert res.tangency.sharpe >= sh.max() - 1e-9


def test_per_asset_bounds_dict(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, bounds={"EM": (0, 0.2), "Bonds": (0.1, 1)})
    W = res.weights
    assert (W["EM"] <= 0.2 + 1e-8).all()
    assert (W["Bonds"] >= 0.1 - 1e-8).all()
    # greedy LP top: 10% bonds floor, 20% EM cap, rest to Equity
    top = W.iloc[-1]
    assert top["EM"] == pytest.approx(0.2, abs=1e-6)
    assert top["Equity"] == pytest.approx(0.7, abs=1e-6)
    assert top["Bonds"] == pytest.approx(0.1, abs=1e-6)


def test_max_return_lp_is_exact():
    rng = np.random.default_rng(7)
    from scipy.optimize import linprog

    for _ in range(20):
        p = 5
        m = rng.normal(size=p)
        lo = rng.uniform(-0.3, 0.1, p)
        hi = lo + rng.uniform(0.2, 0.8, p)
        if lo.sum() > 1 or hi.sum() < 1:
            continue
        b = np.column_stack([lo, hi])
        w = _max_return_weights(m, b)
        lp = linprog(-m, A_eq=np.ones((1, p)), b_eq=[1], bounds=list(map(tuple, b)))
        assert w @ m == pytest.approx(-lp.fun, abs=1e-9)
        assert w.sum() == pytest.approx(1)


def test_max_return_above_attainable_is_capped(four_assets):
    mu, cov = four_assets
    with pytest.warns(UserWarning, match="not attainable"):
        res = efficient_frontier(mu, cov, max_return=0.5)
    assert res.frontier["return"].iloc[-1] == pytest.approx(0.09)


def test_no_tangency_when_nothing_beats_risk_free(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.1)
    assert res.tangency is None


@pytest.mark.parametrize(
    "bounds",
    [(0.3, 1.0), (0.0, 0.2), [(0, 1)] * 3, {"Nope": (0, 1)}, (1, 0)],
)
def test_bad_bounds(four_assets, bounds):
    mu, cov = four_assets
    with pytest.raises(ValueError):
        efficient_frontier(mu, cov, bounds=bounds)


def test_infinite_bounds_need_closed_form(four_assets):
    mu, cov = four_assets
    with pytest.raises(ValueError, match="bounds=None"):
        efficient_frontier(mu, cov, bounds=(-np.inf, np.inf))


# ---------------------------------------------------------------- validation


def test_rejects_singular_covariance(four_assets):
    mu, cov = four_assets
    c = cov.copy()
    c["EM"] = c["Equity"]
    c.loc["EM"] = c.loc["Equity"]
    with pytest.raises(ValueError, match="singular"):
        efficient_frontier(mu, c)


def test_rejects_asymmetric_and_nonfinite(four_assets):
    mu, cov = four_assets
    bad = cov.copy()
    bad.iloc[0, 1] += 0.01
    with pytest.raises(ValueError, match="symmetric"):
        efficient_frontier(mu, bad)
    mu2 = mu.copy()
    mu2.iloc[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        efficient_frontier(mu2, cov)


def test_cov_is_aligned_by_name(four_assets):
    mu, cov = four_assets
    shuffled = cov.loc[cov.index[::-1], cov.columns[::-1]]
    a = efficient_frontier(mu, cov, bounds=None)
    b = efficient_frontier(mu, shuffled, bounds=None)
    np.testing.assert_allclose(a.frontier.to_numpy(), b.frontier.to_numpy())
    with pytest.raises(ValueError, match="missing"):
        efficient_frontier(mu, cov.drop(index="EM", columns="EM"))


def test_array_inputs_and_small_n():
    mu = np.array([0.05, 0.08])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    res = efficient_frontier(mu, cov, n_points=5)
    assert list(res.weights.columns) == ["asset_0", "asset_1"]
    with pytest.raises(ValueError, match="two assets"):
        efficient_frontier([0.1], [[0.04]])
    with pytest.raises(ValueError, match="n_points"):
        efficient_frontier(mu, cov, n_points=1)


# ---------------------------------------------------------------- efficiency


def test_portfolio_stats(four_assets):
    mu, cov = four_assets
    st = portfolio_stats({"Equity": 0.6, "Bonds": 0.4}, mu, cov, risk_free=0.01)
    w = np.array([0.4, 0, 0.6, 0])
    assert st["return"] == pytest.approx(w @ mu.to_numpy())
    assert st["volatility"] == pytest.approx(np.sqrt(w @ cov.to_numpy() @ w))
    assert st["sharpe"] == pytest.approx((st["return"] - 0.01) / st["volatility"])
    with pytest.raises(ValueError, match="unknown"):
        portfolio_stats({"Gold": 1.0}, mu, cov)
    with pytest.raises(ValueError, match="expected 4"):
        portfolio_stats([0.5, 0.5], mu, cov)


def test_efficiency_gaps(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, n_points=80)
    e = res.efficiency({"Equity": 0.6, "Bonds": 0.4})
    assert e["return_gap"] > 0
    assert e["vol_gap"] > 0
    assert e["frontier_vol_at_same_return"] < e["volatility"]
    # a frontier portfolio has (near) zero gaps
    on = res.efficiency(res.weights.iloc[40])
    assert abs(on["return_gap"]) < 1e-4 and abs(on["vol_gap"]) < 1e-4
    # below the min-variance return the min-variance portfolio dominates
    low = res.efficiency({"Bonds": 1.0})
    if low["return"] < res.frontier["return"].iloc[0]:
        assert low["frontier_vol_at_same_return"] == pytest.approx(
            res.min_variance.volatility
        )


def test_efficiency_out_of_range_is_nan(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov)
    lev = res.efficiency({"EM": 2.0, "Bonds": -1.0})  # outside the long-only frontier
    assert np.isnan(lev["frontier_return_at_same_vol"])
    assert np.isnan(lev["frontier_vol_at_same_return"])


# ---------------------------------------------------------------- plots


def test_frontier_plot_draws_everything(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.02)
    fig, ax = frontier_plot(res, portfolios={"60/40": {"Equity": 0.6, "Bonds": 0.4}})
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Efficient frontier" in labels
    assert "Max Sharpe" in labels
    assert any(lbl.startswith("Capital market line") for lbl in labels)
    texts = [t.get_text() for t in ax.texts]
    assert "60/40" in texts and "EM" in texts


def test_frontier_plot_without_tangency_and_by_sharpe(four_assets):
    mu, cov = four_assets
    res = efficient_frontier(mu, cov, risk_free=0.5)
    fig, ax = frontier_plot(res, color_by_sharpe=True, show_assets=False, title=None)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert not any("Capital market" in lbl for lbl in labels)
    assert len(fig.axes) == 2  # colourbar


def test_weights_plot_stacked_and_lines(four_assets):
    mu, cov = four_assets
    long_only = efficient_frontier(mu, cov, risk_free=0.02)
    fig, ax = frontier_weights_plot(long_only, min_weight=0.05)
    assert len(ax.collections) >= 1  # stackplot polygons
    shorts = efficient_frontier(mu, cov, bounds=None)
    assert (shorts.weights.to_numpy() < 0).any()
    fig2, ax2 = frontier_weights_plot(shorts, x="return")
    assert len(ax2.lines) >= 4
    with pytest.raises(ValueError):
        frontier_weights_plot(long_only, x="sharpe")


def test_summary_and_top_level_exports(four_assets):
    mu, cov = four_assets
    res = riskplot.efficient_frontier(mu, cov, risk_free=0.02)
    text = res.summary()
    assert "max Sharpe" in text and "tangency weights" in text
    for name in [
        "efficient_frontier",
        "estimate_inputs",
        "frontier_plot",
        "frontier_weights_plot",
        "portfolio_stats",
    ]:
        assert name in riskplot.__all__
