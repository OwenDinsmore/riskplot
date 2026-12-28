"""Tests for riskplot.charts.longevity (Lee-Carter mortality/longevity risk)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import longevity as lv  # noqa: E402


@pytest.fixture(scope="module")
def sim():
    return lv.simulate_mortality(exposure=1e6, seed=7)


@pytest.fixture(scope="module")
def lc(sim):
    return lv.lee_carter(deaths=sim["deaths"], exposure=sim["exposure"])


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _exact_rates(ages=range(60, 71), years=range(2000, 2011)):
    ages = np.asarray(list(ages))
    years = np.asarray(list(years))
    a = -9.0 + 0.09 * ages
    b = np.linspace(2, 1, ages.size)
    b /= b.sum()
    k = np.linspace(5, -5, years.size) + np.sin(np.arange(years.size))
    k -= k.mean()
    m = np.exp(a[:, None] + b[:, None] * k[None, :])
    return (
        pd.DataFrame(m, pd.Index(ages, name="age"), pd.Index(years, name="year")),
        a,
        b,
        k,
    )


# ------------------------------------------------------------------ fitting


def test_exact_rank_one_rates_recovered():
    rates, a, b, k = _exact_rates()
    fit = lv.lee_carter(rates)
    np.testing.assert_allclose(fit.a, a, atol=1e-10)
    np.testing.assert_allclose(fit.b, b, atol=1e-10)
    np.testing.assert_allclose(fit.k, k, atol=1e-9)
    assert fit.explained == pytest.approx(1.0)
    assert not fit.reestimated
    np.testing.assert_allclose(fit.residuals().to_numpy(), 0, atol=1e-10)


def test_identification_constraints(lc):
    assert lc.b.sum() == pytest.approx(1.0)
    assert lc.k.sum() == pytest.approx(0.0, abs=1e-8)


def test_synthetic_parameters_recovered(sim, lc):
    np.testing.assert_allclose(lc.b, sim["b"].to_numpy(), atol=2e-3)
    np.testing.assert_allclose(lc.a, sim["a"].to_numpy(), atol=0.02)
    assert np.corrcoef(lc.k, sim["k"].to_numpy())[0, 1] > 0.999
    true_drift = (sim["k"].iloc[-1] - sim["k"].iloc[0]) / (sim["k"].size - 1)
    assert lc.drift == pytest.approx(true_drift, abs=0.05)
    assert lc.sigma == pytest.approx(0.6, rel=0.3)
    assert lc.explained > 0.98


def test_reestimation_matches_total_deaths(sim, lc):
    fitted = (sim["exposure"] * lc.fitted_rates).sum(axis=0)
    np.testing.assert_allclose(fitted.to_numpy(), sim["deaths"].sum(axis=0), rtol=1e-8)
    plain = lv.lee_carter(
        deaths=sim["deaths"], exposure=sim["exposure"], reestimate=False
    )
    assert not plain.reestimated
    assert not np.allclose(plain.k, lc.k)


def test_rates_and_deaths_inputs_agree_without_reestimation(sim):
    r = sim["deaths"] / sim["exposure"]
    a = lv.lee_carter(r)
    b = lv.lee_carter(deaths=sim["deaths"], exposure=sim["exposure"], reestimate=False)
    np.testing.assert_allclose(a.k, b.k)
    np.testing.assert_allclose(a.b, b.b)


def test_deviance_residuals_small_for_correct_model(lc):
    r = lc.residuals().to_numpy()
    assert abs(r.mean()) < 0.2
    assert 0.6 < r.std() < 1.6  # Poisson deviance residuals ~ unit variance


def test_summary_and_markdown(lc):
    s = lc.summary()
    assert s["reestimated"] and s["ages"] == "50-100"
    assert s["annual_improvement_avg"] > 0
    md = lc.to_markdown()
    assert "drift" in md and md.count("\n") == 7
    assert list(lc.params.columns) == ["a", "b"]
    assert lc.kappa.index.name == "year"


def test_mortality_from_long_roundtrip(sim):
    d = sim["deaths"].stack().rename("deaths").reset_index()
    e = sim["exposure"].stack().rename("exposure").reset_index()
    long = d.merge(e, on=["age", "year"]).sample(frac=1, random_state=0)
    dd, ee = lv.mortality_from_long(long)
    pd.testing.assert_frame_equal(
        dd, sim["deaths"], check_names=False, check_dtype=False
    )
    pd.testing.assert_frame_equal(
        ee, sim["exposure"], check_names=False, check_dtype=False
    )
    with pytest.raises(KeyError):
        lv.mortality_from_long(long, deaths="nope")


@pytest.mark.parametrize(
    "kwargs, err",
    [
        ({}, ValueError),
        ({"deaths": "D"}, ValueError),
    ],
)
def test_missing_inputs(kwargs, err, sim):
    kwargs = {k: sim["deaths"] for k in kwargs}
    with pytest.raises(err):
        lv.lee_carter(**kwargs)


def test_bad_inputs(sim):
    r = sim["rates"].copy()
    with pytest.raises(ValueError):
        lv.lee_carter(r, deaths=sim["deaths"])
    bad = r.copy()
    bad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        lv.lee_carter(bad)
    bad.iloc[0, 0] = 0.0
    with pytest.raises(ValueError, match="positive"):
        lv.lee_carter(bad)
    with pytest.raises(ValueError, match="at least"):
        lv.lee_carter(r.iloc[:, :2])
    with pytest.raises(TypeError):
        lv.lee_carter(r.to_numpy())
    d = sim["deaths"].copy()
    d.iloc[3, 3] = 0
    with pytest.raises(ValueError, match="zero deaths"):
        lv.lee_carter(deaths=d, exposure=sim["exposure"])
    with pytest.raises(ValueError, match="exposure"):
        lv.lee_carter(deaths=sim["deaths"], exposure=-sim["exposure"])


# -------------------------------------------------------------- forecasting


def test_forecast_kappa_formula(lc):
    fc = lv.forecast_kappa(lc, horizon=20, level=0.9)
    T = lc.k.size
    h = np.arange(1, 21)
    np.testing.assert_allclose(fc["mean"], lc.k[-1] + h * lc.drift)
    np.testing.assert_allclose(fc["se"], lc.sigma * np.sqrt(h + h**2 / (T - 1)))
    assert fc.index[0] == lc.years[-1] + 1
    assert (fc["upper"] > fc["lower"]).all()
    with pytest.raises(ValueError):
        lv.forecast_kappa(lc, horizon=0)
    with pytest.raises(ValueError):
        lv.forecast_kappa(lc, level=1.2)


def test_simulate_kappa_moments(lc):
    h = 25
    p = lv.simulate_kappa(lc, h, 40000, parameter_uncertainty=False, seed=1)
    assert p.shape == (40000, h)
    assert p[:, -1].mean() == pytest.approx(lc.k[-1] + h * lc.drift, abs=0.05)
    assert p[:, -1].var() == pytest.approx(h * lc.sigma**2, rel=0.03)
    q = lv.simulate_kappa(lc, h, 40000, parameter_uncertainty=True, seed=1)
    T = lc.k.size
    expected = lc.sigma**2 * (T - 2) / (T - 4) * (h + h**2 / (T - 1))
    assert q[:, -1].var() == pytest.approx(expected, rel=0.05)
    assert q[:, -1].var() > p[:, -1].var()
    np.testing.assert_array_equal(
        lv.simulate_kappa(lc, 5, 10, seed=3), lv.simulate_kappa(lc, 5, 10, seed=3)
    )
    with pytest.raises(ValueError):
        lv.simulate_kappa(lc, 0, 10)


def test_projected_rates_improve(lc):
    fc = lv.forecast_kappa(lc, 10)
    m = lv.projected_rates(lc, fc["mean"])
    assert m.shape == (lc.ages.size, 10)
    assert (m.diff(axis=1).iloc[:, 1:] < 0).all().all()  # all b > 0, drift < 0


# ------------------------------------------------------ life tables/annuity


def test_constant_rate_closed_forms():
    m = 0.05
    assert lv.life_expectancy(np.full(30, m)) == pytest.approx(1 / m)
    assert lv.life_expectancy([m]) == pytest.approx(1 / m)
    r = 0.03
    v = 1 / (1 + r)
    exact = v * np.exp(-m) / (1 - v * np.exp(-m))
    assert lv.annuity_value(np.full(40, m), r) == pytest.approx(exact)
    assert lv.annuity_value([m], r) == pytest.approx(exact)
    assert lv.annuity_value(np.full(2, m), r) == pytest.approx(exact)


def test_life_table_vectorised_and_monotone():
    base = np.linspace(0.01, 0.4, 36)
    two = np.vstack([base, base * 0.8])
    e = lv.life_expectancy(two)
    a = lv.annuity_value(two, 0.02)
    assert e.shape == (2,) and e[1] > e[0]
    assert a[1] > a[0]
    assert lv.annuity_value(base, 0.0) > lv.annuity_value(base, 0.05)
    assert e[0] == pytest.approx(lv.life_expectancy(base))
    with pytest.raises(ValueError):
        lv.life_expectancy([0.1, -0.1])
    with pytest.raises(ValueError):
        lv.annuity_value(base, rate=-1)


def test_period_and_cohort_life_expectancy(lc):
    e = lv.period_life_expectancy(lc, 65)
    assert e.index.equals(pd.Index(lc.years, name="year"))
    assert e.iloc[-1] > e.iloc[0]  # improving mortality
    obs = lv.period_life_expectancy(lc, 65, fitted=False)
    assert np.abs(obs - e).max() < 0.3
    coh = lv.cohort_life_expectancy(lc, 65)
    assert coh > e.iloc[-1]  # cohort benefits from future improvements
    with pytest.raises(ValueError, match="outside"):
        lv.period_life_expectancy(lc, 30)


def test_life_expectancy_forecast(lc):
    fc = lv.life_expectancy_forecast(lc, 65, horizon=15, n_sims=800, seed=0)
    assert list(fc.columns) == ["central", "mean", "lower", "upper"]
    assert (fc["lower"] < fc["central"]).all() and (fc["central"] < fc["upper"]).all()
    width = fc["upper"] - fc["lower"]
    assert width.iloc[-1] > width.iloc[0]
    assert fc["central"].iloc[-1] > lv.period_life_expectancy(lc, 65).iloc[-1]


def test_cohort_rates_diagonal(lc):
    path = np.linspace(-1, -40, 60)
    m = lv.cohort_rates(lc, 98, path)
    pos = int(np.nonzero(lc.ages == 98)[0][0])
    expected = np.exp(lc.a[pos:] + lc.b[pos:] * path[:3])
    np.testing.assert_allclose(m, expected)
    with pytest.raises(ValueError, match="at least"):
        lv.cohort_rates(lc, 50, path[:10])


def test_non_consecutive_ages_rejected():
    rates, *_ = _exact_rates(ages=range(60, 82, 2))
    fit = lv.lee_carter(rates)
    with pytest.raises(ValueError, match="consecutive"):
        lv.cohort_life_expectancy(fit, 60)


def test_longevity_shock(lc):
    s = lv.longevity_shock(lc, 65, 0.03, 0.2)
    assert s["shocked"] > s["best_estimate"] > 0
    assert 0.03 < s["capital_pct"] < 0.12
    assert s["life_expectancy_shocked"] > s["life_expectancy"]
    zero = lv.longevity_shock(lc, 65, shock=0.0)
    assert zero["capital"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        lv.longevity_shock(lc, shock=1.0)


def test_annuity_distribution(lc):
    res = lv.annuity_distribution(lc, 65, 0.03, n_sims=3000, seed=0)
    assert res.values.shape == (3000,)
    assert res.mean == pytest.approx(res.best_estimate, rel=0.01)
    assert res.sd > 0 and res.var_capital > 0
    s = res.summary()
    assert s["q995"] > s["q95"] > s["q75"]
    assert s["shock_capital"] == pytest.approx(lv.longevity_shock(lc, 65)["capital"])
    # a 20% permanent shock is far in the tail of pure trend risk here
    assert s["shock_quantile"] > 0.99
    fixed = lv.annuity_distribution(
        lc, 65, n_sims=3000, parameter_uncertainty=False, seed=0
    )
    assert fixed.sd < res.sd


# ------------------------------------------------------------------ backtest


def test_backtest_beats_naive_on_trending_data(sim):
    bt = lv.backtest(
        deaths=sim["deaths"], exposure=sim["exposure"], holdout=8, age=65, seed=0
    )
    assert len(bt) == 8 and bt["horizon"].tolist() == list(range(1, 9))
    assert (bt["rmse_lee_carter"].iloc[3:] < bt["rmse_naive"].iloc[3:]).all()
    assert bt["e_inside"].mean() >= 0.75
    bt2 = lv.backtest(sim["rates"], holdout=5, n_sims=300, seed=0)
    assert bt2.index[-1] == sim["rates"].columns[-1]
    with pytest.raises(ValueError):
        lv.backtest(sim["rates"], holdout=48)
    with pytest.raises(ValueError):
        lv.backtest(deaths=sim["deaths"], holdout=5)


def test_simulate_mortality_validation():
    with pytest.raises(ValueError):
        lv.simulate_mortality(years=range(2000, 2002))
    with pytest.raises(ValueError):
        lv.simulate_mortality(ages=range(60, 65), b=[1, 2])
    s = lv.simulate_mortality(ages=range(60, 65), years=range(2000, 2010), seed=0)
    assert s["b"].sum() == pytest.approx(1.0)
    assert s["k"].sum() == pytest.approx(0.0, abs=1e-12)


# --------------------------------------------------------------------- plots


def test_plots_return_figures(lc):
    fig, axes = lv.parameter_plot(lc)
    assert len(axes) == 3
    fig, ax = lv.kappa_fan_plot(lc, horizon=10, n_sims=200, seed=0)
    assert ax.get_title().startswith("Mortality index")
    fig, ax = lv.residual_heatmap(lc)
    assert "deviance" in ax.get_title()
    fig, ax = lv.life_expectancy_plot(lc, 65, horizon=10, n_sims=200, seed=0)
    assert "65" in ax.get_title()
    res = lv.annuity_distribution(lc, 65, n_sims=300, seed=0)
    fig, ax = lv.annuity_distribution_plot(res)
    assert len(ax.lines) == 3


def test_plots_on_existing_axes(lc):
    fig, axes = plt.subplots(1, 3)
    out_fig, _ = lv.parameter_plot(lc, axes=axes)
    assert out_fig is fig
    fig, ax = plt.subplots()
    out_fig, out_ax = lv.residual_heatmap(lv.lee_carter(_exact_rates()[0]), ax=ax)
    assert out_ax is ax and "log-rate" in ax.get_title()


def test_dashboard(lc):
    fig, axes = lv.longevity_dashboard(lc, age=70, horizon=10, n_sims=200)
    assert axes.shape == (2, 2)
