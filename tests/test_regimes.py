"""Tests for riskplot.charts.regimes (Markov-switching volatility regimes)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import regimes as rg  # noqa: E402

MU = [0.0006, -0.001]
SIG = [0.007, 0.02]
P = [[0.98, 0.02], [0.05, 0.95]]


@pytest.fixture(scope="module")
def sim():
    idx = pd.bdate_range("2015-01-01", periods=1500)
    return rg.simulate_regimes(1500, MU, SIG, P, random_state=7, index=idx)


@pytest.fixture(scope="module")
def fit(sim):
    return rg.fit_regimes(sim["returns"], random_state=0)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


# -- estimation -------------------------------------------------------------


def test_recovers_parameters(fit):
    assert fit.converged
    assert fit.sigmas[0] == pytest.approx(SIG[0], rel=0.1)
    assert fit.sigmas[1] == pytest.approx(SIG[1], rel=0.15)
    assert fit.transition[0, 0] == pytest.approx(0.98, abs=0.015)
    assert fit.transition[1, 1] == pytest.approx(0.95, abs=0.03)
    np.testing.assert_allclose(fit.transition.sum(axis=1), 1.0)


def test_regimes_ordered_by_volatility(fit):
    assert list(fit.names) == ["calm", "turbulent"]
    assert fit.sigmas[0] < fit.sigmas[1]


def test_classification_accuracy(sim, fit):
    truth = sim["regime"].to_numpy()
    sm = fit.classify("smoothed").map({"calm": 0, "turbulent": 1}).to_numpy()
    fl = fit.classify("filtered").map({"calm": 0, "turbulent": 1}).to_numpy()
    acc_s = (sm == truth).mean()
    acc_f = (fl == truth).mean()
    assert acc_s > 0.93
    # smoothing uses more information, so it should not be worse
    assert acc_s >= acc_f - 0.005


def test_em_loglik_monotone(fit):
    h = np.asarray(fit.loglik_history)
    assert np.all(np.diff(h) > -1e-6 * np.abs(h[:-1]).max())


def test_probabilities_are_distributions(fit):
    for frame in (fit.filtered, fit.smoothed, fit.predicted):
        arr = frame.to_numpy()
        assert np.all(arr >= -1e-12) and np.all(arr <= 1 + 1e-12)
        np.testing.assert_allclose(arr.sum(axis=1), 1.0, atol=1e-10)
    # last smoothed = last filtered by definition
    np.testing.assert_allclose(fit.smoothed.iloc[-1], fit.filtered.iloc[-1], atol=1e-10)


def test_predicted_is_filtered_times_transition(fit):
    f = fit.filtered.to_numpy()
    p = fit.predicted.to_numpy()
    np.testing.assert_allclose(p[1:], f[:-1] @ fit.transition, atol=1e-12)


def test_index_preserved(sim, fit):
    assert fit.filtered.index.equals(sim.index)
    assert isinstance(fit.smoothed.index, pd.DatetimeIndex)


def test_single_regime_is_normal_mle():
    x = np.random.default_rng(3).normal(0.001, 0.01, 400)
    f = rg.fit_regimes(x, 1)
    assert f.means[0] == pytest.approx(x.mean())
    assert f.sigmas[0] == pytest.approx(x.std(ddof=0))
    assert f.loglik == pytest.approx(stats.norm.logpdf(x, x.mean(), x.std()).sum())
    assert f.n_params == 2
    assert np.isinf(f.expected_durations.iloc[0])


def test_loglik_matches_brute_force_small():
    # exact likelihood by summing over all 2**T paths
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 8)
    mu = np.array([0.0, 0.001])
    sg = np.array([0.008, 0.02])
    Pm = np.array([[0.9, 0.1], [0.3, 0.7]])
    pi = np.array([0.6, 0.4])
    _, _, _, ll = rg._filter_smooth(x, mu, sg, Pm, pi)
    total = 0.0
    import itertools

    for path in itertools.product([0, 1], repeat=len(x)):
        p = pi[path[0]]
        for a, b in zip(path[:-1], path[1:]):
            p *= Pm[a, b]
        p *= np.prod(stats.norm.pdf(x, mu[list(path)], sg[list(path)]))
        total += p
    assert ll == pytest.approx(np.log(total), rel=1e-10)


def test_constant_mean_option(sim):
    f = rg.fit_regimes(sim["returns"], switching_mean=False)
    assert f.means[0] == pytest.approx(f.means[1])
    assert f.n_params == 6


def test_select_n_regimes_prefers_two(sim):
    tab = rg.select_n_regimes(sim["returns"], 3, n_init=3)
    assert list(tab.index) == [1, 2, 3]
    assert tab["best_bic"].idxmax() == 2
    assert tab.loc[2, "loglik"] > tab.loc[1, "loglik"]


def test_iid_data_does_not_prefer_two():
    x = np.random.default_rng(11).normal(0, 0.01, 1500)
    tab = rg.select_n_regimes(x, 2, n_init=3)
    assert tab["best_bic"].idxmax() == 1


def test_label_switch_invariance(sim):
    # warm start with swapped labels must still return calm first
    init = {
        "means": MU[::-1],
        "sigmas": SIG[::-1],
        "transition": [[0.95, 0.05], [0.02, 0.98]],
    }
    f = rg.fit_regimes(sim["returns"], init=init, n_init=1)
    assert f.sigmas[0] < f.sigmas[1]


# -- derived quantities -----------------------------------------------------


def test_durations_and_stationary(fit):
    d = fit.expected_durations
    assert d["calm"] == pytest.approx(1 / (1 - fit.transition[0, 0]))
    st = fit.stationary.to_numpy()
    np.testing.assert_allclose(st @ fit.transition, st, atol=1e-12)
    assert st.sum() == pytest.approx(1.0)


def test_summary_table(fit):
    s = fit.summary()
    assert list(s.index) == ["calm", "turbulent"]
    assert s.loc["turbulent", "ann_vol"] == pytest.approx(fit.sigmas[1] * np.sqrt(252))
    assert s["smoothed_share"].sum() == pytest.approx(1.0)
    assert fit.current_regime in fit.names


def test_forecast_converges_to_stationary(fit):
    fc = fit.forecast(2000)
    np.testing.assert_allclose(
        fc.iloc[-1][fit.names].to_numpy(), fit.stationary.to_numpy(), atol=1e-6
    )
    one = fit.filtered.iloc[-1].to_numpy() @ fit.transition
    np.testing.assert_allclose(fc.iloc[0][fit.names].to_numpy(), one)
    with pytest.raises(ValueError):
        fit.forecast(0)


def test_mixture_var_matches_monte_carlo(fit):
    w = np.array([0.7, 0.3])
    out = fit.mixture_var(0.99, probabilities=w)
    rng = np.random.default_rng(0)
    n = 2_000_000
    k = rng.random(n) < w[1]
    r = np.where(k, fit.means[1], fit.means[0]) + np.where(
        k, fit.sigmas[1], fit.sigmas[0]
    ) * rng.standard_normal(n)
    q = np.quantile(r, 0.01)
    assert out["var"] == pytest.approx(-q, rel=0.01)
    assert out["es"] == pytest.approx(-r[r <= q].mean(), rel=0.01)
    # fat-tailed mixture: 99% VaR beats the moment-matched normal
    assert out["var"] > out["gaussian_var"]
    assert out["es"] > out["var"]


def test_mixture_var_single_component_is_normal(fit):
    out = fit.mixture_var(0.975, probabilities=[1.0, 0.0])
    expect = -(fit.means[0] + fit.sigmas[0] * stats.norm.ppf(0.025))
    assert out["var"] == pytest.approx(expect, rel=1e-8)
    with pytest.raises(ValueError):
        fit.mixture_var(0.3)


def test_episodes(fit):
    ep = rg.regime_episodes(fit)
    assert ep["length"].sum() == fit.n_obs
    assert ep["ongoing"].sum() == 1 and bool(ep["ongoing"].iloc[-1])
    # alternating labels
    assert (ep["regime"].to_numpy()[1:] != ep["regime"].to_numpy()[:-1]).all()
    turb = ep[ep["regime"] == "turbulent"]
    calm = ep[ep["regime"] == "calm"]
    long_t = turb[turb["length"] > 10]["ann_vol"].median()
    long_c = calm[calm["length"] > 10]["ann_vol"].median()
    assert long_t > long_c
    long_only = rg.regime_episodes(fit, min_length=20)
    assert (long_only["length"] >= 20).all()


def test_conditional_stats_correlation_rises(sim, fit):
    # second asset: corr 0.2 in calm, 0.8 in turbulent periods
    rng = np.random.default_rng(5)
    s = sim["regime"].to_numpy()
    r = sim["returns"].to_numpy()
    rho = np.where(s == 1, 0.8, 0.2)
    z = (r - np.asarray(MU)[s]) / np.asarray(SIG)[s]
    other = 0.01 * (rho * z + np.sqrt(1 - rho**2) * rng.standard_normal(len(r)))
    assets = pd.DataFrame(
        {"mkt": r, "calm": other}, index=sim.index
    )  # name clash on purpose
    out = rg.regime_conditional_stats(fit, assets)
    c_calm = out["corr"]["calm"].loc["mkt", "calm"]
    c_turb = out["corr"]["turbulent"].loc["mkt", "calm"]
    assert c_calm == pytest.approx(0.2, abs=0.1)
    assert c_turb == pytest.approx(0.8, abs=0.1)
    assert out["vol"].loc["turbulent", "mkt"] > out["vol"].loc["calm", "mkt"]
    assert out["effective_n"].sum() == pytest.approx(fit.n_obs)


def test_conditional_stats_no_overlap(fit):
    other = pd.DataFrame(
        {"a": [0.1, 0.2]}, index=pd.to_datetime(["1990-01-01", "1990-01-02"])
    )
    with pytest.raises(ValueError):
        rg.regime_conditional_stats(fit, other)


# -- point in time ----------------------------------------------------------


def test_filtered_is_point_in_time(sim, fit):
    r = sim["returns"]
    full = rg.regime_probabilities(r, fit)
    part = rg.regime_probabilities(r.iloc[:700], fit)
    np.testing.assert_allclose(
        full["filtered"].iloc[:700], part["filtered"], atol=1e-12
    )
    # smoothed looks ahead, so it changes
    assert not np.allclose(full["smoothed"].iloc[:700], part["smoothed"])


def test_point_in_time_regimes_no_lookahead(sim):
    r = sim["returns"]
    a = rg.point_in_time_regimes(r, min_obs=400, refit_every=200, n_init=2)
    b = rg.point_in_time_regimes(r.iloc[:900], min_obs=400, refit_every=200, n_init=2)
    assert a.probabilities.iloc[:399].isna().all().all()
    pa = a.probabilities.iloc[:900].dropna()
    pb = b.probabilities.dropna()
    pd.testing.assert_frame_equal(pa, pb)
    assert len(a.params) == len(range(400, len(r) + 1, 200))
    assert a.probabilities.iloc[399:].notna().all().all()
    acc = (
        a.classify().map({"calm": 0, "turbulent": 1}) == sim["regime"].iloc[399:]
    ).mean()
    assert acc > 0.85


def test_point_in_time_validation(sim):
    with pytest.raises(ValueError):
        rg.point_in_time_regimes(sim["returns"].iloc[:100], min_obs=200)
    with pytest.raises(ValueError):
        rg.point_in_time_regimes(sim["returns"], min_obs=300, refit_every=0)


# -- inputs -----------------------------------------------------------------


def test_input_validation():
    with pytest.raises(ValueError):
        rg.fit_regimes(np.zeros(100))
    with pytest.raises(ValueError):
        rg.fit_regimes(np.random.default_rng(0).normal(size=10))
    with pytest.raises(ValueError):
        rg.fit_regimes(np.r_[np.random.default_rng(0).normal(size=100), np.inf])
    with pytest.raises(ValueError):
        rg.fit_regimes(pd.DataFrame(np.ones((50, 2))))
    with pytest.raises(ValueError):
        rg.fit_regimes(np.random.default_rng(0).normal(size=100), 0)


def test_nans_dropped(sim):
    r = sim["returns"].copy()
    r.iloc[[3, 50, 51]] = np.nan
    f = rg.fit_regimes(r, n_init=2)
    assert f.n_obs == len(r) - 3
    assert f.filtered.index.equals(r.dropna().index)


def test_extreme_outlier_does_not_crash():
    x = np.random.default_rng(1).normal(0, 0.01, 500)
    x[250] = 5.0
    f = rg.fit_regimes(x, n_init=2)
    assert np.isfinite(f.loglik)
    assert np.isfinite(f.filtered.to_numpy()).all()


def test_simulate_validation():
    with pytest.raises(ValueError):
        rg.simulate_regimes(10, [0, 0], [0.01, 0.02], [[0.5, 0.4], [0.5, 0.5]])
    with pytest.raises(ValueError):
        rg.simulate_regimes(10, [0, 0], [0.01, -0.02], P)
    s = rg.simulate_regimes(20000, MU, SIG, P, random_state=0)
    share = (s["regime"] == 1).mean()
    assert share == pytest.approx(0.02 / 0.07, abs=0.05)


def test_three_regimes_named():
    s = rg.simulate_regimes(
        3000,
        [0, 0, 0],
        [0.005, 0.012, 0.03],
        [[0.98, 0.015, 0.005], [0.02, 0.96, 0.02], [0.01, 0.04, 0.95]],
        random_state=2,
    )
    f = rg.fit_regimes(s["returns"], 3, n_init=4)
    assert f.names == ["calm", "normal", "turbulent"]
    assert np.all(np.diff(f.sigmas) > 0)
    assert f.transition_frame().shape == (3, 3)


# -- plots ------------------------------------------------------------------


def test_plots(fit):
    ax = rg.regime_probability_plot(fit)
    assert ax.get_ylim() == (0, 1)
    ax = rg.regime_shaded_plot(fit, log=True)
    assert ax.get_yscale() == "log"
    ax = rg.regime_density_plot(fit)
    assert len(ax.get_lines()) == 4
    fig = rg.regime_dashboard(fit)
    assert len(fig.axes) == 4


def test_shaded_plot_integer_index():
    x = rg.simulate_regimes(400, MU, SIG, P, random_state=3)["returns"]
    f = rg.fit_regimes(x, n_init=2)
    ax = rg.regime_shaded_plot(f, prob="filtered")
    assert ax is not None
    with pytest.raises(ValueError):
        f.classify("bogus")
