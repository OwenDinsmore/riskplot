"""Tests for riskplot.charts.ruin (Cramer-Lundberg ruin theory)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import ruin as r  # noqa: E402


def exp_psi(u, theta, mean):
    u = np.asarray(u, float)
    return np.exp(-theta * u / ((1 + theta) * mean)) / (1 + theta)


SEVERITIES = [
    r.exponential(2.0),
    r.gamma(2.0, 1.5),
    r.lognormal(0.0, 1.0),
    r.pareto(3.0, 2.0),
]


@pytest.mark.parametrize("sev", SEVERITIES, ids=lambda s: s.name)
def test_limited_mean_matches_numerical_integral(sev):
    # E[min(X, y)] = int_0^y P(X > x) dx
    for y in (0.5, 3.0, 12.0):
        x = np.linspace(0, y, 20001)
        f = sev.sf(x)
        num = float(np.sum((f[1:] + f[:-1]) * np.diff(x)) / 2)
        assert sev.limited_mean(np.array([y]))[0] == pytest.approx(num, rel=1e-5)
    assert sev.equilibrium_cdf(1e7) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("sev", SEVERITIES, ids=lambda s: s.name)
def test_sampler_mean(sev):
    x = sev.sample(np.random.default_rng(0), 200_000)
    assert x.min() >= 0
    tol = 0.05 if "Pareto" in sev.name else 0.02
    assert x.mean() == pytest.approx(sev.mean, rel=tol)


def test_empirical_limited_mean_exact():
    x = np.array([0.0, 1.0, 1.0, 4.0, 10.0])
    sev = r.empirical(x)
    for y in (0.0, 0.5, 1.0, 3.0, 10.0, 20.0):
        assert sev.limited_mean(np.array([y]))[0] == pytest.approx(
            np.minimum(x, y).mean()
        )
        assert sev.sf(np.array([y]))[0] == pytest.approx((x > y).mean())
    assert sev.mean == pytest.approx(x.mean())


def test_exponential_bracket_contains_closed_form():
    th, m = 0.2, 2.0
    u = np.array([0.0, 0.3, 1.0, 5.0, 10.0, 25.0, 50.0])
    d = r.ruin_probability(u, th, r.exponential(m), n=4000)
    exact = exp_psi(u, th, m)
    assert np.all(d["psi_lower"] <= exact + 1e-12)
    assert np.all(d["psi_upper"] >= exact - 1e-12)
    assert np.all(d["psi_upper"] - d["psi_lower"] < 2e-3)
    np.testing.assert_allclose(d["psi"], exact, rtol=2e-3)


def test_bracket_narrows_with_grid():
    sev = r.gamma(2.0, 1.0)
    w = [
        float(
            (lambda d: (d["psi_upper"] - d["psi_lower"]).iloc[0])(
                r.ruin_probability(8.0, 0.25, sev, n=n)
            )
        )
        for n in (250, 1000, 4000)
    ]
    assert w[0] > w[1] > w[2] > 0
    assert w[0] / w[2] == pytest.approx(16, rel=0.2)  # O(h)


@pytest.mark.parametrize("sev", SEVERITIES, ids=lambda s: s.name)
def test_psi_zero_and_monotone(sev):
    th = 0.3
    d = r.ruin_probability(np.linspace(0, 30, 31), th, sev, n=1500)
    assert d["psi"].iloc[0] == pytest.approx(1 / (1 + th))
    assert np.all(np.diff(d["psi_upper"]) <= 1e-12)
    assert np.all(np.diff(d["psi_lower"]) <= 1e-12)
    assert np.all(d["psi_lower"] <= d["psi_upper"])


def test_psi_decreasing_in_loading():
    sev = r.lognormal(0.0, 0.8)
    vals = [
        r.ruin_probability(5.0, th, sev)["psi"].iloc[0] for th in (0.1, 0.2, 0.5, 1)
    ]
    assert np.all(np.diff(vals) < 0)


def test_adjustment_coefficient():
    th = 0.2
    assert r.adjustment_coefficient(th, r.exponential(2.0)) == pytest.approx(
        th / ((1 + th) * 2.0), rel=1e-10
    )
    g = r.gamma(2.0, 1.5)
    R = r.adjustment_coefficient(th, g)
    assert 0 < R < 1 / 1.5
    assert g.mgf(R) == pytest.approx(1 + (1 + th) * g.mean * R, rel=1e-10)
    assert np.isnan(r.adjustment_coefficient(th, r.pareto(3, 2)))
    assert np.isnan(r.adjustment_coefficient(th, r.lognormal(0, 1)))
    # empirical from an exponential sample is close to the analytic value
    x = np.random.default_rng(3).exponential(2.0, 50_000)
    assert r.adjustment_coefficient(th, r.empirical(x)) == pytest.approx(
        th / (1.2 * 2.0), rel=0.05
    )


def test_ruin_table_bounds_and_cramer_lundberg():
    th = 0.25
    u = np.linspace(0, 40, 9)
    t = r.ruin_table(u, th, r.exponential(1.5))
    # exponential: Cramer-Lundberg approximation is exact, C = 1/(1+theta)
    assert t.attrs["C"] == pytest.approx(1 / (1 + th))
    np.testing.assert_allclose(t["cramer_lundberg"], exp_psi(u, th, 1.5), rtol=1e-9)
    # Lundberg inequality psi(u) <= exp(-R u) for any light-tailed law
    tg = r.ruin_table(u, th, r.gamma(3.0, 0.5), n=3000)
    assert np.all(tg["psi_lower"] <= tg["lundberg_bound"] + 1e-12)
    # Cramer-Lundberg is asymptotically exact
    last = tg.iloc[-1]
    assert last["cramer_lundberg"] == pytest.approx(last["psi"], rel=0.02)
    # heavy tails: no R, subexponential approximation reported
    tp = r.ruin_table(u, th, r.pareto(2.5, 1.5))
    assert tp["lundberg_bound"].isna().all()
    assert np.all(tp["heavy_tail"] > 0)


def test_heavy_tail_asymptote():
    th = 0.5
    sev = r.pareto(2.0, 1.0)
    u = 2000.0
    d = r.ruin_table(u, th, sev, n=8000).iloc[0]
    ratio = d["psi"] / d["heavy_tail"]
    assert 0.8 < ratio < 1.25


def test_finite_time_mc_matches_infinite_exponential():
    th, m = 0.3, 1.0
    u = np.array([0.0, 2.0, 5.0])
    mc = r.finite_time_ruin(u, th, r.exponential(m), [20, 400], n_paths=4000, seed=1)
    long = mc[mc["T"] == 400]
    exact = exp_psi(u, th, m)
    assert np.all(long["ci_lower"].to_numpy() - 0.01 <= exact)
    assert np.all(long["ci_upper"].to_numpy() + 0.01 >= exact)
    # monotone: more horizon -> more ruin; more capital -> less ruin
    piv = mc.pivot(index="u", columns="T", values="psi")
    assert np.all(piv[400] >= piv[20])
    assert np.all(np.diff(piv[400].to_numpy()) <= 0)


def test_finite_time_mc_vs_pk_gamma():
    th = 0.2
    sev = r.gamma(2.0, 1.0)
    pk = r.ruin_probability(4.0, th, sev)["psi"].iloc[0]
    mc = r.finite_time_ruin(4.0, th, sev, 600, n_paths=4000, seed=2).iloc[0]
    assert mc["ci_lower"] - 0.01 <= pk <= mc["ci_upper"] + 0.01


def test_finite_time_never_above_infinite_heavy_tail():
    th = 0.4
    sev = r.lognormal(0.0, 1.0)
    pk = r.ruin_probability([0.0, 5.0], th, sev)
    mc = r.finite_time_ruin([0.0, 5.0], th, sev, 200, n_paths=3000, seed=4)
    assert np.all(mc["ci_lower"].to_numpy() <= pk["psi_upper"].to_numpy() + 1e-9)


def test_simulate_ruin_exponential_deficit_memoryless():
    th, m = 0.2, 2.0
    sim = r.simulate_ruin(5.0, th, r.exponential(m), 500, n_paths=3000, seed=0)
    ruined = sim[sim["ruined"]]
    assert len(ruined) > 1000
    assert ruined["deficit"].mean() == pytest.approx(m, rel=0.08)
    assert (ruined["deficit"] > 0).all()
    assert sim.loc[~sim["ruined"], "ruin_time"].isna().all()
    # agrees with the grid estimator built from the same claims
    ft = r.finite_time_ruin(5.0, th, r.exponential(m), 500, n_paths=3000, seed=0)
    assert ft["psi"].iloc[0] == pytest.approx(sim["ruined"].mean())


def test_zero_claim_paths_handled():
    mc = r.finite_time_ruin([0.0, 1.0], 0.2, r.exponential(1.0), 1e-6, n_paths=50)
    assert (mc["psi"] == 0).all()
    sim = r.simulate_ruin(0.0, 0.2, r.exponential(1.0), 1e-6, n_paths=20)
    assert not sim["ruined"].any()


def test_capital_for_target_exponential():
    th, m, tgt = 0.2, 2.0, 0.01
    res = r.capital_for_target(tgt, th, r.exponential(m))
    exact = -np.log(tgt * (1 + th)) * (1 + th) * m / th
    assert res["capital_lower"] - 1e-9 <= exact <= res["capital"] + res["step"]
    assert res["cramer_lundberg"] == pytest.approx(exact, rel=1e-9)
    psi = r.ruin_probability(res["capital"], th, r.exponential(m), n=4000)
    assert psi["psi"].iloc[0] <= tgt * 1.001
    # targets above psi(0) need no capital
    assert r.capital_for_target(0.9, th, r.exponential(m))["capital"] == 0.0


def test_capital_heavy_tail_exceeds_light_tail_same_mean():
    th, tgt = 0.2, 0.01
    light = r.capital_for_target(tgt, th, r.exponential(1.0), n=2000)["capital"]
    heavy = r.capital_for_target(tgt, th, r.pareto(2.5, 1.5), n=2000)["capital"]
    assert np.isnan(
        r.capital_for_target(tgt, th, r.pareto(2.5, 1.5))["cramer_lundberg"]
    )
    assert heavy > 2 * light


def test_loading_for_target_exponential():
    m, u, tgt = 2.0, 20.0, 0.01
    th = r.loading_for_target(tgt, u, r.exponential(m), n=3000)
    exact = optimize_theta(tgt, u, m)
    assert th == pytest.approx(exact, rel=2e-3)
    assert th >= exact * (1 - 1e-4)  # conservative


def optimize_theta(tgt, u, m):
    from scipy.optimize import brentq

    return brentq(lambda t: exp_psi(u, t, m) - tgt, 1e-6, 100)


def test_ruin_surface_shape_and_order():
    s = r.ruin_surface([0, 5, 10], [0.1, 0.3], r.exponential(1.0), n=500)
    assert s.shape == (2, 3)
    assert (s.loc[0.1] >= s.loc[0.3]).all()
    np.testing.assert_allclose(
        s.loc[0.3].to_numpy(), exp_psi([0, 5, 10], 0.3, 1), rtol=5e-3
    )


def test_bootstrap_ruin_fixed_loading_and_premium():
    rng = np.random.default_rng(5)
    x = rng.exponential(2.0, 400)
    b = r.bootstrap_ruin(x, 10.0, theta=0.2, target=0.01, n_boot=80, seed=1)
    lo, hi = b["psi_ci"]
    assert lo < b["psi"] < hi
    assert b["theta_ci"] == (0.2, 0.2)
    assert b["capital_ci"][0] < b["capital"] < b["capital_ci"][1]
    p = r.bootstrap_ruin(x, 10.0, premium=1.2 * 2.0, n_boot=80, seed=1)
    assert p["theta_ci"][0] < p["theta_ci"][1]
    # a fixed money premium adds loading risk: wider interval
    assert (p["psi_ci"][1] - p["psi_ci"][0]) > (hi - lo)


def test_bootstrap_no_loading_counts_as_ruin():
    x = np.random.default_rng(0).exponential(1.0, 30)
    b = r.bootstrap_ruin(x, 1.0, premium=x.mean() * 1.01, n_boot=60, seed=0)
    assert 0 < b["share_no_loading"] < 1
    assert (b["draws"].loc[b["draws"]["theta"] <= 0, "psi"] == 1.0).all()


def test_validation():
    e = r.exponential(1.0)
    with pytest.raises(ValueError):
        r.ruin_probability(1.0, 0.0, e)
    with pytest.raises(ValueError):
        r.ruin_probability(-1.0, 0.2, e)
    with pytest.raises(ValueError):
        r.ruin_probability([1.0, 5.0], 0.2, e, u_max=2.0)
    with pytest.raises(ValueError):
        r.capital_for_target(1.5, 0.2, e)
    with pytest.raises(ValueError):
        r.pareto(1.0)
    with pytest.raises(ValueError):
        r.exponential(-1)
    with pytest.raises(ValueError):
        r.empirical([1.0])
    with pytest.raises(ValueError):
        r.empirical([-1.0, 2.0])
    with pytest.raises(ValueError):
        r.bootstrap_ruin([1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        r.finite_time_ruin(1.0, 0.2, e, -1)


def test_plots_smoke():
    sev = r.gamma(2.0, 1.0)
    mc = r.finite_time_ruin([0, 4, 8], 0.2, sev, [10, 50], n_paths=300)
    figs = [
        r.ruin_curve_plot(0.2, sev, mc=mc),
        r.ruin_curve_plot(0.3, r.pareto(3, 2)),
        r.surplus_paths_plot(3.0, 0.2, sev, 50, n_paths=10),
        r.finite_time_plot(mc, 0.2, sev),
        r.capital_plot(sev, thetas=(0.1, 0.3), targets=(0.05,), n=500),
        r.ruin_dashboard(0.2, sev, T=30, n_paths=200),
    ]
    for f in figs:
        assert isinstance(f, plt.Figure)
        plt.close(f)
