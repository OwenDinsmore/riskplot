"""Tests for riskplot.charts.evt (peaks-over-threshold tail risk)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import evt  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def t3():
    """Student-t(3) losses: true tail index xi = 1/3."""
    return stats.t.rvs(3, size=20000, random_state=np.random.default_rng(0))


@pytest.fixture(scope="module")
def t3_fit(t3):
    return evt.fit_gpd(t3, threshold_quantile=0.95)


def test_fit_matches_scipy_mle(t3_fit):
    xi, _, sigma = stats.genpareto.fit(t3_fit.excesses, floc=0)
    assert t3_fit.method == "mle" and t3_fit.converged
    assert t3_fit.xi == pytest.approx(xi, abs=1e-3)
    assert t3_fit.sigma == pytest.approx(sigma, rel=1e-3)
    assert t3_fit.n_exceed == 1000
    assert t3_fit.exceed_rate == pytest.approx(0.05)


def test_shape_recovers_true_tail_index(t3_fit):
    lo, hi = t3_fit.xi - 2.5 * t3_fit.xi_se, t3_fit.xi + 2.5 * t3_fit.xi_se
    assert lo < 1 / 3 < hi


def test_exact_gpd_recovery():
    rng = np.random.default_rng(1)
    y = stats.genpareto.rvs(0.2, scale=2.0, size=5000, random_state=rng)
    f = evt.fit_gpd(y, threshold=0.0)
    assert f.xi == pytest.approx(0.2, abs=0.05)
    assert f.sigma == pytest.approx(2.0, rel=0.07)


def test_var_formula_and_extrapolation(t3_fit):
    p = 0.999
    f = t3_fit
    t = (f.n / f.n_exceed) * (1 - p)
    expected = f.threshold + f.sigma / f.xi * (t ** (-f.xi) - 1)
    assert f.var(p) == pytest.approx(expected)
    # true t3 quantile lies inside the profile CI
    lo, hi = f.var_ci(p)
    assert lo < stats.t.ppf(p, 3) < hi
    assert lo < f.var(p) < hi


def test_var_at_threshold_quantile_equals_threshold(t3_fit):
    p = 1 - t3_fit.exceed_rate
    assert t3_fit.var(p) == pytest.approx(t3_fit.threshold)


def test_es_formula(t3_fit):
    f = t3_fit
    v = f.var(0.99)
    assert f.es(0.99) == pytest.approx((v + f.sigma - f.xi * f.threshold) / (1 - f.xi))
    assert f.es(0.99) > v


def test_es_infinite_when_xi_ge_one():
    rng = np.random.default_rng(2)
    y = stats.genpareto.rvs(1.3, scale=1.0, size=4000, random_state=rng)
    f = evt.fit_gpd(y, threshold=0.0)
    assert f.xi > 1
    assert np.isinf(f.es(0.99))
    assert f.tail_moments_finite == 0


def test_level_below_threshold_rejected(t3_fit):
    with pytest.raises(ValueError, match="below the threshold"):
        t3_fit.var(0.9)


def test_profile_ci_is_asymmetric_and_contains_delta_center(t3_fit):
    v = t3_fit.var(0.9995)
    lo, hi = t3_fit.var_ci(0.9995)
    assert (hi - v) > (v - lo)  # right-skewed for heavy tails
    dlo, dhi = t3_fit.var_ci(0.9995, method="delta")
    assert dlo < v < dhi
    with pytest.raises(ValueError):
        t3_fit.var_ci(0.999, method="bogus")


def test_profile_ci_coverage_small_sample():
    """Coverage of the profile CI on exact GPD excesses (loose bounds)."""
    rng = np.random.default_rng(3)
    xi, sigma, p = 0.25, 1.0, 0.99
    true = stats.genpareto.ppf(p, xi, scale=sigma)
    hits = 0
    trials = 60
    for _ in range(trials):
        y = stats.genpareto.rvs(xi, scale=sigma, size=200, random_state=rng)
        f = evt.fit_gpd(y, threshold=0.0)
        lo, hi = f.var_ci(p)
        hits += lo <= true <= hi
    assert hits / trials >= 0.8


def test_returns_convention(t3):
    s = pd.Series(-t3)
    a = evt.fit_gpd(s, losses=False, threshold_quantile=0.95)
    b = evt.fit_gpd(t3, threshold_quantile=0.95)
    assert a.xi == pytest.approx(b.xi)
    assert a.threshold == pytest.approx(b.threshold)


def test_nan_dropped_and_frame_input(t3):
    x = np.r_[t3[:2000], [np.nan, np.inf]]
    f = evt.fit_gpd(pd.DataFrame({"loss": x}))
    assert f.n == 2000
    with pytest.raises(ValueError, match="single series"):
        evt.fit_gpd(pd.DataFrame({"a": t3[:100], "b": t3[:100]}))


def test_input_validation():
    with pytest.raises(ValueError, match="at least 20"):
        evt.fit_gpd(np.arange(5.0))
    with pytest.raises(ValueError, match="exceedances"):
        evt.fit_gpd(np.arange(100.0), threshold=95.0)
    with pytest.raises(ValueError):
        evt.fit_gpd(np.arange(100.0), threshold_quantile=1.5)


def test_bounded_tail_falls_back_to_pwm():
    u = np.random.default_rng(4).uniform(size=3000)
    f = evt.fit_gpd(u)
    assert f.method == "pwm"
    assert f.xi < -0.5
    assert np.isnan(f.xi_se)
    assert f.upper_endpoint == pytest.approx(1.0, abs=0.05)


def test_exponential_tail_zero_shape():
    rng = np.random.default_rng(5)
    x = rng.exponential(2.0, size=20000)
    f = evt.fit_gpd(x, threshold_quantile=0.9)
    assert abs(f.xi) < 0.08
    assert f.sigma == pytest.approx(2.0, rel=0.1)
    # survival at threshold is the exceedance rate
    assert f.survival(f.threshold) == pytest.approx(f.exceed_rate)


def test_survival_consistent_with_var(t3_fit):
    v = t3_fit.var(0.998)
    assert t3_fit.survival(v) == pytest.approx(0.002, rel=1e-6)


def test_return_level(t3_fit):
    assert t3_fit.return_level(1000) == pytest.approx(t3_fit.var(0.999))
    with pytest.raises(ValueError):
        t3_fit.return_level(1)


def test_goodness_of_fit_good_and_bad(t3_fit):
    good = t3_fit.goodness_of_fit()
    assert good["ks_pvalue"] > 0.05
    # force a badly wrong model: fit with a too-low threshold on a mixture
    rng = np.random.default_rng(6)
    x = np.r_[rng.normal(0, 1, 5000), rng.normal(8, 0.3, 500)]
    bad = evt.fit_gpd(x, threshold=0.0).goodness_of_fit()
    assert bad["ks_pvalue"] < 0.01


def test_mean_excess_slope_matches_shape(t3):
    table = evt.mean_excess(t3, quantiles=(0.95, 0.995))
    assert list(table.columns) == ["threshold", "mean_excess", "lo", "hi", "n_exceed"]
    assert (table["lo"] <= table["mean_excess"]).all()
    slope = np.polyfit(table["threshold"], table["mean_excess"], 1)[0]
    assert 0.2 < slope < 0.9  # xi/(1-xi) = 0.5 for t3


def test_mean_excess_exponential_flat():
    x = np.random.default_rng(7).exponential(1.0, size=30000)
    table = evt.mean_excess(x, quantiles=(0.5, 0.98))
    assert table["mean_excess"].between(0.85, 1.15).all()


def test_threshold_stability_modified_scale(t3):
    table = evt.threshold_stability(t3, quantiles=(0.9, 0.98))
    assert {"xi", "xi_lo", "xi_hi", "sigma_star"} <= set(table.columns)
    assert np.allclose(
        table["sigma_star"], table["sigma"] - table["xi"] * table["threshold"]
    )
    assert (table["n_exceed"].diff().dropna() <= 0).all()


def test_suggest_threshold_reasonable(t3):
    u = evt.suggest_threshold(t3)
    assert np.quantile(t3, 0.5) <= u <= np.quantile(t3, 0.98)


def test_hill_estimates(t3):
    table = evt.hill_estimates(t3, k_max=400)
    assert table["k"].iloc[0] == 2 and table["k"].iloc[-1] == 400
    mid = table.loc[table["k"].between(50, 200), "xi"]
    assert mid.median() == pytest.approx(1 / 3, abs=0.1)
    pos = np.sort(t3[t3 > 0])[::-1]
    k = 100
    expected = np.mean(np.log(pos[:k])) - np.log(pos[k])
    assert table.loc[table["k"] == k, "xi"].item() == pytest.approx(expected)
    with pytest.raises(ValueError):
        evt.hill_estimates(-np.abs(t3[:50]))


def test_tail_risk_table(t3, t3_fit):
    tbl = evt.tail_risk_table(t3, fit=t3_fit)
    assert list(tbl.index) == [0.99, 0.995, 0.999]
    assert (tbl["evt_var_lo"] <= tbl["evt_var"]).all()
    assert (tbl["evt_var"] <= tbl["evt_var_hi"]).all()
    # fat tails: EVT and empirical far above normal at 99.9%
    row = tbl.loc[0.999]
    assert row["evt_var"] > 1.5 * row["normal_var"]
    assert row["evt_var"] == pytest.approx(row["empirical_var"], rel=0.2)
    assert row["n_beyond_empirical"] == 20


def test_summary(t3_fit):
    s = t3_fit.summary()
    assert s["n_exceed"] == 1000 and s["method"] == "mle"


def test_plots_return_figures(t3, t3_fit):
    fig, ax = evt.mean_excess_plot(t3, mark_threshold=t3_fit.threshold)
    assert ax.get_xlabel() == "threshold u"
    fig, axes = evt.threshold_stability_plot(t3, quantiles=(0.9, 0.98))
    assert len(axes) == 2
    fig, ax = evt.hill_plot(t3, k_max=300)
    assert len(ax.lines) >= 1
    fig, axes = evt.gpd_diagnostics_plot(t3_fit)
    assert axes.size == 4
    fig, ax = evt.return_level_plot(t3_fit, periods=[100, 1000, 10000])
    assert ax.get_xscale() == "log"


def test_plot_on_given_ax(t3):
    fig, ax = plt.subplots()
    out_fig, out_ax = evt.mean_excess_plot(t3, ax=ax)
    assert out_ax is ax and out_fig is fig


def test_dashboard(t3):
    fig, fit = evt.evt_dashboard(t3[:5000])
    assert isinstance(fit, evt.GPDFit)
    assert len(fig.axes) == 6


def test_diagnostics_plot_bounded_tail():
    u = np.random.default_rng(8).uniform(size=2000)
    fig, axes = evt.gpd_diagnostics_plot(evt.fit_gpd(u))
    assert axes.size == 4
