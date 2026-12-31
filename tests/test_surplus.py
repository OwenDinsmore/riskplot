"""Tests for riskplot.charts.surplus (asset-liability surplus risk)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import surplus as sp  # noqa: E402

NAMES = ["equity", "credit", "long_bond"]


@pytest.fixture
def market():
    vol = np.array([0.16, 0.07, 0.11])
    corr = np.array([[1.0, 0.5, 0.1], [0.5, 1.0, 0.6], [0.1, 0.6, 1.0]])
    cov = np.outer(vol, vol) * corr
    sl = 0.10
    rho_l = np.array([0.05, 0.6, 0.95])  # long bonds track liabilities
    liab_cov = rho_l * vol * sl
    mean = np.array([0.07, 0.045, 0.04])
    return {
        "cov": cov,
        "liab_cov": liab_cov,
        "liab_var": sl**2,
        "mean": mean,
        "liab_mean": 0.04,
    }


def _sim_returns(m, n=400_000, seed=1):
    full = np.block(
        [
            [m["cov"], m["liab_cov"][:, None]],
            [m["liab_cov"][None, :], np.array([[m["liab_var"]]])],
        ]
    )
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal(np.zeros(4), full, n)
    return x[:, :3], x[:, 3]


# --------------------------------------------------------------- liabilities
def test_zero_coupon_durations():
    r = sp.liability_pv([100.0], [10.0], 0.05)
    assert r["pv"] == pytest.approx(100 / 1.05**10)
    assert r["macaulay_duration"] == pytest.approx(10.0)
    assert r["modified_duration"] == pytest.approx(10 / 1.05)
    assert r["convexity"] == pytest.approx(10 * 11 / 1.05**2)


def test_duration_and_convexity_match_finite_differences():
    t = np.arange(1, 41, dtype=float)
    cf = 100 * np.exp(-0.05 * t)  # run-off annuity
    h = 1e-5
    pv = lambda y: sp.liability_pv(cf, t, y)["pv"]  # noqa: E731
    r = sp.liability_pv(cf, t, 0.04)
    d_num = -(pv(0.04 + h) - pv(0.04 - h)) / (2 * h) / r["pv"]
    c_num = (pv(0.04 + h) - 2 * r["pv"] + pv(0.04 - h)) / h**2 / r["pv"]
    assert r["modified_duration"] == pytest.approx(d_num, rel=1e-6)
    assert r["convexity"] == pytest.approx(c_num, rel=1e-4)
    assert r["dv01"] == pytest.approx(r["pv"] * d_num * 1e-4, rel=1e-6)


def test_zero_curve_callable_and_array_agree():
    t = np.array([1.0, 2.0, 5.0])
    curve = lambda x: 0.02 + 0.004 * x  # noqa: E731
    a = sp.liability_pv([10, 10, 110], t, curve)
    b = sp.liability_pv([10, 10, 110], t, curve(t))
    assert a["pv"] == pytest.approx(b["pv"])


def test_liability_returns_constant_rate_equals_rate():
    t = np.arange(1, 21, dtype=float)
    rets = sp.liability_returns(np.full(20, 5.0), t, np.full(11, 0.03))
    assert len(rets) == 10
    np.testing.assert_allclose(rets.values, 0.03, atol=1e-12)


def test_liability_returns_rate_rise_loses_about_duration():
    t = np.arange(1, 31, dtype=float)
    cf = np.full(30, 1.0)
    rets = sp.liability_returns(cf, t, [0.03, 0.0301])
    start = sp.liability_pv(cf, t, 0.03)["pv"]
    rest = sp.liability_pv(cf[1:], t[1:] - 1, 0.0301)
    assert rets.iloc[0] == pytest.approx((1.0 + rest["pv"]) / start - 1, rel=1e-12)
    assert rets.iloc[0] < 0.03
    # loss vs carry is about duration x 1bp on the remaining schedule
    carry = 0.03
    loss = carry - rets.iloc[0]
    approx = rest["modified_duration"] * 1e-4 * rest["pv"] * 1.03 / (1.0 + rest["pv"])
    assert loss == pytest.approx(approx, rel=0.02)


def test_rate_hedge_ratio():
    assert sp.rate_hedge_ratio(80, 15, 100, 12) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        sp.rate_hedge_ratio(1, 1, 0, 10)


# ---------------------------------------------------------------------- risk
def test_contributions_sum_and_match_simulation(market):
    w = np.array([0.5, 0.2, 0.3])
    r = sp.surplus_risk(
        w, market["cov"], market["liab_cov"], market["liab_var"], 0.9, names=NAMES
    )
    assert r["contributions"].sum() == pytest.approx(r["surplus_vol"], rel=1e-12)
    assert list(r["contributions"].index) == NAMES + ["liabilities"]
    ra, rl = _sim_returns(market)
    rs = ra @ w - rl / 0.9
    assert np.std(rs) == pytest.approx(r["surplus_vol"], rel=0.01)
    assert np.std(ra @ w - rl) == pytest.approx(r["tracking_error"], rel=0.01)


def test_contributions_match_numerical_euler_gradient(market):
    w = np.array([0.4, 0.3, 0.3])
    args = (market["cov"], market["liab_cov"], market["liab_var"], 1.1)
    r = sp.surplus_risk(w, *args)
    h = 1e-7
    for i in range(3):
        e = np.zeros(3)
        e[i] = h
        g = (
            sp.surplus_risk(w + e, *args)["surplus_vol"]
            - sp.surplus_risk(w - e, *args)["surplus_vol"]
        ) / (2 * h)
        assert r["contributions"].iloc[i] == pytest.approx(w[i] * g, rel=1e-5)


def test_large_funding_ratio_tends_to_asset_risk(market):
    w = np.array([0.6, 0.2, 0.2])
    r = sp.surplus_risk(w, market["cov"], market["liab_cov"], market["liab_var"], 1e9)
    assert r["surplus_vol"] == pytest.approx(r["asset_vol"], rel=1e-6)
    assert r["contributions"].iloc[-1] == pytest.approx(0.0, abs=1e-8)


def test_perfect_liability_asset_hedges_fully():
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    liab_cov = np.array([0.0, 0.01])  # asset 2 *is* the liability
    h = sp.liability_hedging_portfolio(cov, liab_cov, 0.01, 1.0)
    np.testing.assert_allclose(h["weights"].values, [0.0, 1.0], atol=1e-12)
    assert h["risk"]["surplus_vol"] == pytest.approx(0.0, abs=1e-9)
    assert h["risk"]["liability_beta"] == pytest.approx(1.0)


def test_hedging_portfolio_is_minimum(market):
    args = (market["cov"], market["liab_cov"], market["liab_var"], 0.85)
    h = sp.liability_hedging_portfolio(*args)
    assert h["weights"].sum() == pytest.approx(1.0)
    best = h["risk"]["surplus_vol"]
    rng = np.random.default_rng(3)
    for _ in range(500):
        w = h["weights"].values + rng.normal(0, 0.1, 3)
        w /= w.sum()
        assert sp.surplus_risk(w, *args)["surplus_vol"] >= best - 1e-12


def test_long_only_hedge_respects_bounds(market):
    # cash-like asset negatively correlated forces a short in the closed form
    cov = np.diag([0.04, 0.0001, 0.0121])
    liab_cov = np.array([0.0, -0.00005, 0.0105])
    free = sp.liability_hedging_portfolio(cov, liab_cov, 0.01, 0.8)
    assert (free["weights"] < 0).any()
    lo = sp.liability_hedging_portfolio(cov, liab_cov, 0.01, 0.8, long_only=True)
    assert (lo["weights"] >= 0).all()
    assert lo["weights"].sum() == pytest.approx(1.0, abs=1e-8)
    assert lo["risk"]["surplus_vol"] >= free["risk"]["surplus_vol"] - 1e-10
    # long-only result beats a grid of long-only portfolios
    best = lo["risk"]["surplus_vol"]
    for a in np.linspace(0, 1, 21):
        for b in np.linspace(0, 1 - a, 11):
            w = np.array([a, b, 1 - a - b])
            assert (
                sp.surplus_risk(w, cov, liab_cov, 0.01, 0.8)["surplus_vol"]
                >= best - 1e-6
            )


@pytest.mark.parametrize("long_only", [False, True])
def test_frontier_dominates_asset_only(market, long_only):
    fr = sp.surplus_frontier(
        market["mean"],
        market["cov"],
        market["liab_mean"],
        market["liab_cov"],
        market["liab_var"],
        0.9,
        n_points=15,
        long_only=long_only,
        names=NAMES,
    )
    s, a = fr["surplus"], fr["asset_only"]
    assert len(s) == 15
    merged = s.merge(a, on="target", suffixes=("_s", "_a"))
    assert (merged["surplus_vol_s"] <= merged["surplus_vol_a"] + 1e-9).all()
    np.testing.assert_allclose(merged["surplus_return_s"], merged["surplus_return_a"])
    # surplus vol rises along the efficient segment, starting at the hedge
    assert s["surplus_vol"].iloc[0] == pytest.approx(
        fr["hedge"]["risk"]["surplus_vol"], rel=1e-6
    )
    assert np.all(np.diff(s["surplus_vol"]) >= -1e-9)
    np.testing.assert_allclose(s[NAMES].sum(axis=1), 1.0, atol=1e-8)
    if long_only:
        assert (s[NAMES] >= -1e-10).all().all()
    expected = s["target"] - market["liab_mean"] / 0.9
    np.testing.assert_allclose(s["surplus_return"], expected, atol=1e-10)


def test_shortfall_matches_monte_carlo():
    kw = dict(mu_a=0.06, sigma_a=0.12, mu_l=0.04, sigma_l=0.09, rho=0.5)
    cf = sp.funding_ratio_shortfall(0.95, 0.9, 5, **kw)
    mc = sp.simulate_funding_ratio(
        0.95, 5, threshold=0.9, n_paths=60000, steps_per_year=2, seed=4, **kw
    )
    assert mc["shortfall"] == pytest.approx(cf["probability"], abs=0.008)
    lo, hi = mc["shortfall_ci"]
    assert lo <= mc["shortfall"] <= hi
    assert mc["first_passage"] >= mc["shortfall"]
    assert np.quantile(mc["paths"][:, -1], 0.05) == pytest.approx(
        cf["f_5pct"], rel=0.01
    )


def test_shortfall_vectorised_and_degenerate():
    p = sp.funding_ratio_shortfall(1.0, [0.8, 1.0, 1.2], 3, 0.05, 0.1, 0.05, 0.1, 1.0)
    # identical drift and risk with rho=1: F stays at 1 exactly
    np.testing.assert_array_equal(p["probability"], [0.0, 0.0, 1.0])
    q = sp.funding_ratio_shortfall(1.0, 1.0, [1, 10], 0.07, 0.15, 0.04, 0.1, 0.3)
    assert q["probability"][1] < q["probability"][0]  # positive drift
    with pytest.raises(ValueError):
        sp.funding_ratio_shortfall(1.0, 1.0, 1, 0.05, 0.1, 0.05, 0.1, 1.5)


def test_contributions_reduce_shortfall():
    kw = dict(
        mu_a=0.05, sigma_a=0.12, mu_l=0.04, sigma_l=0.08, rho=0.3, n_paths=5000, seed=2
    )
    base = sp.simulate_funding_ratio(0.85, 10, **kw)
    topped = sp.simulate_funding_ratio(0.85, 10, contribution=0.03, **kw)
    assert topped["shortfall"] < base["shortfall"]
    assert topped["surplus_at_risk"] < base["surplus_at_risk"]


def test_surplus_history_recursion(market):
    ra, rl = _sim_returns(market, n=24, seed=5)
    idx = pd.period_range("2020-01", periods=24, freq="M")
    R = pd.DataFrame(ra / 10, index=idx, columns=NAMES)
    w = np.array([0.5, 0.2, 0.3])
    h = sp.surplus_history(R, w, rl / 10, funding_ratio=0.9)
    f = 0.9
    for t in range(24):
        a = R.values[t] @ w
        lr = rl[t] / 10
        assert h["surplus_return"].iloc[t] == pytest.approx(a - lr / f)
        f *= (1 + a) / (1 + lr)
        assert h["funding_ratio"].iloc[t] == pytest.approx(f)
    # surplus return x assets = change in surplus (per unit liabilities)
    f0, f1 = 0.9, h["funding_ratio"].iloc[0]
    L1 = 1 + rl[0] / 10
    assert (f1 * L1 - L1) - (f0 - 1) == pytest.approx(h["surplus_return"].iloc[0] * f0)


def test_input_validation(market):
    with pytest.raises(ValueError):
        sp.surplus_risk([1, 0], market["cov"], market["liab_cov"], 0.01, 1.0)
    with pytest.raises(ValueError):
        sp.surplus_risk([1, 0, 0], market["cov"], market["liab_cov"], 0.01, 0.0)
    with pytest.raises(ValueError):
        sp.liability_pv([1, 2], [1], 0.03)
    with pytest.raises(ValueError):
        sp.liability_returns([1], [1], [0.03])


# --------------------------------------------------------------------- plots
def test_plots_smoke(market):
    w = np.array([0.5, 0.3, 0.2])
    r = sp.surplus_risk(
        w, market["cov"], market["liab_cov"], market["liab_var"], 0.9, names=NAMES
    )
    sp.contribution_plot(r)
    fr = sp.surplus_frontier(
        market["mean"],
        market["cov"],
        market["liab_mean"],
        market["liab_cov"],
        market["liab_var"],
        0.9,
        names=NAMES,
    )
    sp.frontier_plot(fr)
    sim = sp.simulate_funding_ratio(0.9, 5, 0.06, 0.1, 0.04, 0.08, 0.4, n_paths=200)
    sp.funding_fan_plot(sim)
    fig = sp.surplus_dashboard(
        market["mean"],
        market["cov"],
        market["liab_mean"],
        market["liab_cov"],
        market["liab_var"],
        w,
        0.9,
        names=NAMES,
        n_paths=300,
    )
    assert len(fig.axes) == 4
    plt.close("all")
