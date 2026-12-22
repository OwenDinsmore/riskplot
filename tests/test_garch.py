"""Tests for riskplot.charts.garch (GARCH / GJR-GARCH volatility models)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from riskplot.charts import garch as g
from riskplot.charts.garch import (
    GarchResult,
    compare_garch_models,
    fit_garch,
    garch_dashboard,
    plot_conditional_volatility,
    plot_news_impact,
    plot_standardized_residuals,
    plot_volatility_term_structure,
    simulate_garch,
)


@pytest.fixture(scope="module")
def garch_returns():
    r, sig = simulate_garch(4000, omega=0.02, alpha=0.08, beta=0.90, seed=11)
    idx = pd.bdate_range("2010-01-01", periods=len(r))
    return pd.Series(r, index=idx), sig


@pytest.fixture(scope="module")
def garch_fit(garch_returns):
    return fit_garch(garch_returns[0])


@pytest.fixture(scope="module")
def gjr_t_returns():
    r, _ = simulate_garch(
        4000, omega=0.02, alpha=0.02, beta=0.88, gamma=0.14, dist="t", nu=6, seed=5
    )
    return r


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _loop_loglik(r, mu, omega, alpha, gamma, beta, nu=np.inf):
    """Straightforward per-period recursion as an independent reference."""
    eps = r - mu
    s2 = np.mean(eps**2)
    ll = 0.0
    for t in range(len(r)):
        if t > 0:
            e = eps[t - 1]
            s2 = omega + (alpha + gamma * (e < 0)) * e * e + beta * s2
        if np.isinf(nu):
            ll += stats.norm.logpdf(eps[t], scale=np.sqrt(s2))
        else:
            sc = np.sqrt(s2 * (nu - 2) / nu)
            ll += stats.t.logpdf(eps[t] / sc, nu) - np.log(sc)
    return ll


# -- estimation ----------------------------------------------------------------


def test_recovers_garch_parameters(garch_fit):
    p = garch_fit.params
    assert garch_fit.converged
    assert list(p.index) == ["mu", "omega", "alpha", "beta"]
    assert abs(p["alpha"] - 0.08) < 0.03
    assert abs(p["beta"] - 0.90) < 0.03
    assert abs(garch_fit.persistence - 0.98) < 0.015
    # Robust SEs are finite and roughly cover the truth.
    se = garch_fit.std_errors
    assert np.all(np.isfinite(se))
    assert abs(p["beta"] - 0.90) < 4 * se["beta"]


def test_conditional_vol_tracks_true_vol(garch_returns, garch_fit):
    _, true_sig = garch_returns
    est = garch_fit.conditional_volatility.to_numpy()
    assert np.corrcoef(est[50:], true_sig[50:])[0, 1] > 0.95
    assert garch_fit.conditional_volatility.index.equals(garch_returns[0].index)


@pytest.mark.filterwarnings("ignore:persistence")
@pytest.mark.parametrize("model,dist", [("garch", "normal"), ("gjr", "t")])
def test_loglik_matches_independent_recursion(gjr_t_returns, model, dist):
    r = gjr_t_returns[:800]
    res = fit_garch(r, model=model, dist=dist)
    ref = _loop_loglik(
        r,
        res.mu,
        res.params["omega"],
        res.params["alpha"],
        res.params.get("gamma", 0.0),
        res.params["beta"],
        res.nu,
    )
    assert res.loglik == pytest.approx(ref, rel=1e-8, abs=1e-6)


def test_recovers_gjr_t(gjr_t_returns):
    res = fit_garch(gjr_t_returns, model="gjr", dist="t")
    p = res.params
    assert list(p.index) == ["mu", "omega", "alpha", "gamma", "beta", "nu"]
    assert p["gamma"] > 0.06
    assert abs(p["beta"] - 0.88) < 0.04
    assert 4 < p["nu"] < 9
    assert res.summary().loc["gamma", "p_value"] < 0.01


def test_scale_invariance(garch_returns):
    r = garch_returns[0].iloc[:1500]
    a = fit_garch(r)
    b = fit_garch(r * 100)  # percent returns
    for k in ("alpha", "beta"):
        assert a.params[k] == pytest.approx(b.params[k], abs=1e-4)
    assert b.params["omega"] == pytest.approx(a.params["omega"] * 1e4, rel=1e-3)
    assert b.params["mu"] == pytest.approx(a.params["mu"] * 100, rel=1e-3)
    assert b.std_errors["omega"] == pytest.approx(a.std_errors["omega"] * 1e4, rel=0.02)
    # Log-likelihood shifts by n*log(100) exactly when units change.
    assert a.loglik - b.loglik == pytest.approx(len(r) * np.log(100), rel=1e-6)
    assert a.unconditional_volatility * 100 == pytest.approx(
        b.unconditional_volatility, rel=1e-3
    )


def test_zero_mean_and_information_criteria(garch_returns):
    r = garch_returns[0].iloc[:1500]
    res = fit_garch(r, mean="zero")
    assert "mu" not in res.params.index and res.mu == 0.0
    assert res.n_params == 3
    assert res.aic == pytest.approx(6 - 2 * res.loglik)
    assert res.bic == pytest.approx(3 * np.log(len(r)) - 2 * res.loglik)


def test_constraints_respected_on_iid_noise():
    rng = np.random.default_rng(3)
    r = rng.standard_normal(1500) * 0.01
    with pytest.warns(UserWarning, match="no ARCH effect"):
        res = fit_garch(r, model="gjr")
    p = res.params
    assert p["beta"] == 0 and p["alpha"] == 0 and p["gamma"] == 0
    assert {"alpha", "beta"} <= set(res.at_bound)
    # Constant variance: flat term structure at the sample vol.
    ts = res.term_structure([1, 252])
    assert ts.iloc[0] == pytest.approx(ts.iloc[1])
    assert p["omega"] > 0 and p["alpha"] >= 0 and p["beta"] >= 0
    assert p["alpha"] + p["gamma"] >= -1e-8
    assert res.persistence < 1
    # Long-run vol close to sample vol on homoscedastic data.
    assert res.unconditional_volatility == pytest.approx(
        np.std(r) * np.sqrt(252), rel=0.1
    )


def test_at_bound_params_get_nan_se():
    rng = np.random.default_rng(8)
    r = rng.standard_normal(1200)
    with pytest.warns(UserWarning):
        res = fit_garch(r, model="gjr")
    assert res.at_bound
    assert np.isfinite(res.std_errors["omega"])
    for name in res.at_bound:
        assert np.isnan(res.std_errors[name])
        assert bool(res.summary().loc[name, "at_bound"])


def test_input_validation():
    with pytest.raises(ValueError, match="at least"):
        fit_garch(np.random.default_rng(0).standard_normal(50))
    with pytest.raises(ValueError, match="model"):
        fit_garch(np.ones(200), model="egarch")
    with pytest.raises(ValueError, match="constant"):
        fit_garch(np.ones(200))
    with pytest.raises(ValueError, match="infinite"):
        fit_garch(np.r_[np.random.default_rng(0).standard_normal(200), np.inf])
    with pytest.raises(ValueError, match="one series"):
        fit_garch(pd.DataFrame(np.random.default_rng(0).standard_normal((200, 2))))
    with pytest.raises(ValueError, match="1-D"):
        fit_garch(np.zeros((200, 2)))
    with pytest.raises(ValueError, match="periods_per_year"):
        fit_garch(np.random.default_rng(0).standard_normal(200), periods_per_year=0)


def test_missing_values_dropped_with_warning(garch_returns):
    r = garch_returns[0].iloc[:600].copy()
    r.iloc[[10, 20]] = np.nan
    with pytest.warns(UserWarning, match="dropping 2"):
        res = fit_garch(r)
    assert res.n_obs == 598
    assert len(res.conditional_volatility) == 598


# -- forecasting ----------------------------------------------------------------


def test_one_step_forecast_matches_recursion(garch_fit):
    p = garch_fit.params
    e = garch_fit.residuals.iloc[-1]
    s2 = garch_fit.conditional_volatility.iloc[-1] ** 2
    expected = p["omega"] + p["alpha"] * e**2 + p["beta"] * s2
    fc = garch_fit.forecast_variance(5)
    assert fc.loc[1, "variance"] == pytest.approx(expected, rel=1e-10)
    assert fc.loc[1, "term_vol"] == pytest.approx(np.sqrt(expected * 252))


def test_forecast_converges_to_long_run(garch_fit):
    fc = garch_fit.forecast_variance(3000)
    assert fc["variance"].iloc[-1] == pytest.approx(
        garch_fit.unconditional_variance, rel=1e-6
    )
    # Monotone toward the long run from either side.
    d = np.diff(fc["variance"].to_numpy())
    assert np.all(d >= -1e-15) or np.all(d <= 1e-15)
    # Term vol equals root-mean of spot variances.
    h = 40
    assert fc.loc[h, "term_vol"] == pytest.approx(
        np.sqrt(fc["variance"].iloc[:h].mean() * 252)
    )


def test_forecast_from_in_sample_origin(garch_fit):
    idx = garch_fit.returns.index
    hi = garch_fit.conditional_volatility.iloc[:-1].idxmax()
    pos = idx.get_loc(hi)
    fc = garch_fit.forecast_variance(3, origin=pos - 1)
    assert fc.loc[1, "volatility"] == pytest.approx(
        garch_fit.conditional_volatility.iloc[pos]
    )
    # Label and position give the same answer; dates between labels pad back.
    by_label = garch_fit.forecast_variance(3, origin=idx[pos - 1])
    pd.testing.assert_frame_equal(fc, by_label)
    ts = garch_fit.term_structure([1, 21, 252], origin=pos - 1)
    assert ts.loc[1] > ts.loc[252]  # high-vol state: inverted term structure
    with pytest.raises(KeyError):
        garch_fit.forecast_variance(3, origin="1990-01-01")
    with pytest.raises(IndexError):
        garch_fit.forecast_variance(3, origin=10**7)
    with pytest.raises(ValueError):
        garch_fit.forecast_variance(0)


def test_news_impact_symmetry(garch_fit, gjr_t_returns):
    ni = garch_fit.news_impact(np.array([-1.0, 1.0]))
    assert ni.iloc[0] == pytest.approx(ni.iloc[1])
    gjr = fit_garch(gjr_t_returns, model="gjr", dist="t")
    ni = gjr.news_impact(np.array([-1.0, 0.0, 1.0]))
    assert ni.iloc[0] > ni.iloc[2] > ni.iloc[1]
    assert ni.iloc[1] == pytest.approx(
        gjr.params["omega"] + gjr.params["beta"] * gjr.unconditional_variance
    )


def test_var_es_normal_and_t(garch_fit, gjr_t_returns):
    v = garch_fit.value_at_risk([0.99])
    sig = np.sqrt(garch_fit.forecast_variance(1).loc[1, "variance"])
    assert v.loc[0.99, "VaR"] == pytest.approx(
        -(garch_fit.mu + sig * stats.norm.ppf(0.01))
    )
    assert v.loc[0.99, "ES"] > v.loc[0.99, "VaR"]
    # Standardised-t ES agrees with numerical integration of the tail.
    nu, tail = 6.0, 0.025
    sc = np.sqrt((nu - 2) / nu)
    q = stats.t.ppf(tail, nu)
    num, _ = integrate.quad(lambda x: -x * stats.t.pdf(x, nu), -np.inf, q)
    assert g._z_es(tail, nu) == pytest.approx(num / tail * sc, rel=1e-6)
    with pytest.raises(ValueError):
        garch_fit.value_at_risk([1.5])


# -- diagnostics ----------------------------------------------------------------


def test_diagnostics_detect_clustering_and_absorb_it(garch_fit):
    d = garch_fit.diagnostics(lags=10)
    assert d.loc["ljung_box_raw_sq", "p_value"] < 1e-6
    assert d.loc["ljung_box_z_sq", "p_value"] > 0.01
    assert d.loc["arch_lm", "p_value"] > 0.01
    assert d.loc["ljung_box_z_sq", "df"] == 8
    assert set(d.columns) >= {"statistic", "p_value", "pass", "note"}


def test_ljung_box_matches_formula():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(300)
    q, p = g._ljung_box(x, 5, 5)
    xc = x - x.mean()
    rho = [np.sum(xc[k:] * xc[:-k]) / np.sum(xc**2) for k in range(1, 6)]
    ref = 300 * 302 * sum(r**2 / (300 - k) for k, r in enumerate(rho, start=1))
    assert q == pytest.approx(ref)
    assert p == pytest.approx(stats.chi2.sf(ref, 5))


def test_sign_bias_flags_asymmetry_for_symmetric_model():
    r, _ = simulate_garch(5000, omega=0.02, alpha=0.0, beta=0.88, gamma=0.2, seed=0)
    sym = fit_garch(r, model="garch")
    asym = fit_garch(r, model="gjr")
    p_sym = sym.diagnostics().loc["sign_bias", "p_value"]
    p_asym = asym.diagnostics().loc["sign_bias", "p_value"]
    assert p_sym < 0.01
    assert p_asym > 0.05


def test_compare_models_prefers_true_spec(gjr_t_returns):
    comp = compare_garch_models(gjr_t_returns)
    assert comp.table.index[0] == ("gjr", "t")
    assert comp.best.model == "gjr" and comp.best.dist == "t"
    assert comp.table["delta_bic"].iloc[0] == 0
    assert len(comp.results) == 4
    assert comp.table["bic"].is_monotonic_increasing


def test_to_dict_is_json_safe(garch_fit):
    import json

    d = garch_fit.to_dict()
    json.dumps(d)
    assert d["model"] == "garch" and d["n_obs"] == garch_fit.n_obs


def test_simulate_validation():
    with pytest.raises(ValueError):
        simulate_garch(100, omega=0.1, alpha=0.5, beta=0.6)
    with pytest.raises(ValueError):
        simulate_garch(100, omega=0.1, alpha=0.1, beta=0.6, dist="t")
    r, s = simulate_garch(100, omega=0.1, alpha=0.1, beta=0.6, seed=0)
    assert r.shape == s.shape == (100,)
    r2, _ = simulate_garch(100, omega=0.1, alpha=0.1, beta=0.6, seed=0)
    np.testing.assert_array_equal(r, r2)


# -- plots ----------------------------------------------------------------------


def test_plots_return_figures(garch_fit, gjr_t_returns):
    fig, ax = plot_conditional_volatility(garch_fit)
    assert isinstance(fig, plt.Figure) and len(ax.lines) >= 2
    idx = garch_fit.returns.index
    fig, ax = plot_volatility_term_structure(
        garch_fit, horizon=100, origins=[idx[500], "2012-06-15"]
    )
    assert len(ax.lines) >= 4
    gjr = fit_garch(gjr_t_returns, model="gjr", dist="t")
    fig, ax = plot_news_impact({"GARCH": garch_fit, "GJR": gjr})
    assert len(ax.get_legend().get_texts()) == 2
    fig, ax = plot_news_impact([garch_fit, gjr], annualize=False)
    with pytest.raises(ValueError):
        plot_news_impact([])
    fig, axes = plot_standardized_residuals(gjr, lags=15)
    assert len(axes) == 2 and len(axes[1].patches) == 30
    fig, axes = garch_dashboard(garch_fit, horizon=60)
    assert len(axes) == 4


def test_result_is_dataclass(garch_fit):
    assert isinstance(garch_fit, GarchResult)
    assert garch_fit.half_life == pytest.approx(
        np.log(0.5) / np.log(garch_fit.persistence)
    )
