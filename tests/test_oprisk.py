"""Tests for riskplot.charts.oprisk (operational-risk LDA)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import oprisk as op  # noqa: E402


def _events(lam=40, mu=10.0, sigma=2.0, threshold=2e4, n_years=10, seed=0):
    """Poisson counts of losses above ``threshold`` from a lognormal."""
    rng = np.random.default_rng(seed)
    sev = op.LognormalSeverity(mu, sigma, threshold)
    rows = []
    for y in range(2011, 2011 + n_years):
        n = rng.poisson(lam)
        rows += [(y, v) for v in sev.rvs(n, rng)]
    return pd.DataFrame(rows, columns=["year", "amount"])


def _spliced_losses(n=3000, xi=0.7, seed=1):
    rng = np.random.default_rng(seed)
    sev = op.SplicedSeverity(10.0, 1.0, u=6e4, p_tail=0.15, xi=xi, beta=4e4)
    return sev, sev.rvs(n, rng)


# -- severity -----------------------------------------------------------------


def test_lognormal_sf_ppf_roundtrip_and_truncation():
    sev = op.LognormalSeverity(10.0, 2.0, threshold=2e4)
    q = np.array([0.01, 0.5, 0.99, 0.999999])
    np.testing.assert_allclose(sev.cdf(sev.ppf(q)), q, rtol=1e-8)
    assert sev.sf(1e4) == 1.0 and sev.sf(2e4) == pytest.approx(1.0)
    # conditional mean matches simulation
    rng = np.random.default_rng(0)
    x = sev.rvs(400_000, rng)
    assert x.min() > 2e4
    assert np.median(x) == pytest.approx(sev.ppf(0.5), rel=0.02)
    assert sev.mean == pytest.approx(x.mean(), rel=0.05)


def test_truncated_fit_recovers_parameters_where_naive_fit_is_biased():
    rng = np.random.default_rng(3)
    x = np.exp(rng.normal(10, 2, 60_000))
    x = x[x > 5e4]
    fit = op.fit_lognormal(x, threshold=5e4)
    assert fit.mu == pytest.approx(10, abs=0.15)
    assert fit.sigma == pytest.approx(2, abs=0.06)
    naive = op.fit_lognormal(x)
    assert naive.sigma < 1.5  # ignoring truncation understates the tail


def test_spliced_continuity_inverse_and_tail_recovery():
    sev, x = _spliced_losses(n=20_000, xi=0.7)
    assert sev.sf(sev.u) == pytest.approx(sev.p_tail)
    assert sev.sf(sev.u * (1 - 1e-9)) == pytest.approx(sev.p_tail, rel=1e-6)
    q = np.array([0.1, 0.5, 0.84, 0.86, 0.99, 0.99999])
    np.testing.assert_allclose(sev.cdf(sev.ppf(q)), q, rtol=1e-7)
    fit = op.fit_spliced(x, tail_quantile=0.85)
    assert fit.xi == pytest.approx(0.7, abs=0.12)
    assert fit.p_tail == pytest.approx(0.15, abs=0.01)
    assert np.isfinite(fit.mean)
    assert op.SplicedSeverity(10, 1, 6e4, 0.1, 1.2, 4e4).mean == float("inf")


def test_spliced_needs_enough_tail_points():
    with pytest.raises(ValueError, match="splice point"):
        op.fit_spliced(
            np.exp(np.random.default_rng(0).normal(size=50)) + 1, tail_quantile=0.9
        )


def test_auto_severity_picks_spliced_for_heavy_tail():
    _, x = _spliced_losses(n=4000, xi=0.9, seed=4)
    df = pd.DataFrame({"year": np.repeat(np.arange(2000, 2020), 200), "amount": x})
    m = op.fit_lda(df)
    assert m.severity.name == "spliced"
    assert m.aic["spliced"] < m.aic["lognormal"]
    s = m.summary()
    assert s["infinite_variance"] and not s["infinite_mean"]


def test_bad_losses_rejected():
    with pytest.raises(ValueError):
        op.fit_lognormal([1.0, -2.0, 3, 4, 5])
    with pytest.raises(ValueError, match="threshold"):
        op.fit_lognormal([1.0, 2, 3, 4, 5], threshold=2)


# -- frequency ----------------------------------------------------------------


def test_frequency_auto_poisson_vs_negbin_and_size():
    rng = np.random.default_rng(1)
    rej = np.mean(
        [op.fit_frequency(rng.poisson(50, 10)).family == "negbin" for _ in range(1000)]
    )
    assert 0.02 < rej < 0.09
    nb = rng.negative_binomial(5, 1 / (1 + 8), 40)  # mean 40, var 360
    f = op.fit_frequency(nb)
    assert f.family == "negbin"
    assert f.variance == pytest.approx(nb.var(ddof=1))
    assert f.r * f.beta == pytest.approx(nb.mean())


def test_zero_loss_years_count():
    df = pd.DataFrame(
        {"year": [2010] * 30 + [2012] * 30, "amount": np.arange(60) + 1.0}
    )
    m = op.fit_lda(df, severity="lognormal", frequency="poisson")
    np.testing.assert_array_equal(m.counts, [30, 0, 30])
    m2 = op.fit_lda(df, years=range(2008, 2013), severity="lognormal")
    assert m2.frequency.mean == pytest.approx(12.0)
    with pytest.raises(ValueError, match="outside"):
        op.fit_lda(df, years=[2010, 2011])


def test_threshold_drops_small_losses_with_warning():
    df = _events()
    df.loc[len(df)] = (2012, 10.0)
    with pytest.warns(UserWarning, match="dropped 1"):
        m = op.fit_lda(df, threshold=2e4, severity="lognormal")
    assert m.losses.min() > 2e4
    assert m.summary()["lambda_all_losses"] > m.frequency.mean


# -- compound -----------------------------------------------------------------


def test_panjer_and_fft_match_closed_form_compound_geometric():
    # NB(r=1) (geometric, mean b) with Exp(theta) severity:
    # P(S > x) = b/(1+b) * exp(-x / (theta (1+b)))
    b, theta = 4.0, 1.0
    freq = op.FrequencyModel("negbin", b, r=1.0, beta=b)
    h, n = 0.01, 6000
    x = np.arange(n) * h
    edges = np.r_[0.0, (np.arange(1, n) - 0.5) * h]
    s = np.exp(-edges / theta)
    f = np.r_[s[:-1] - s[1:], s[-1]]
    f[0] += 1 - s[0]
    exact = b / (1 + b) * np.exp(-x / (theta * (1 + b)))
    for g in (op.compound_panjer(freq, f), op.compound_fft(freq, f)):
        sf = 1 - np.cumsum(g)
        np.testing.assert_allclose(sf[100:3000], exact[100:3000], rtol=0.01, atol=1e-6)


def test_fft_tilting_removes_wraparound():
    freq = op.FrequencyModel("poisson", 30.0)
    sev = op.LognormalSeverity(0, 1.5)
    f = op.discretize_severity(sev, 1.0, 256)  # grid far too short: heavy aliasing
    untilted = op.compound_fft(freq, f, tilt=0.0, pad=1)
    tilted = op.compound_fft(freq, f)
    panjer = op.compound_panjer(freq, f)
    assert np.abs(tilted - panjer).max() < 1e-6
    # wrapped-around tail mass lands at the bottom of the grid
    assert untilted[0] > 1000 * panjer[0]
    np.testing.assert_allclose(tilted[:50], panjer[:50], rtol=1e-3)


def test_discretize_preserves_mass():
    sev = op.LognormalSeverity(10, 2, 2e4)
    f = op.discretize_severity(sev, 1e3, 1000)
    assert f.sum() == pytest.approx(1.0)
    assert f[:20].sum() == 0  # no mass below the threshold


def test_methods_agree_and_mc_ci_covers_fft():
    m = op.fit_lda(_events(lam=30, seed=5), threshold=2e4, severity="lognormal")
    t = m.method_comparison(q=0.999, n_sim=200_000, seed=0)
    assert abs(t.loc["panjer", "vs_fft"]) < 0.005
    assert t.loc["mc", "lo"] <= t.loc["fft", "var"] <= t.loc["mc", "hi"]
    assert abs(t.loc["sla_corrected", "vs_fft"]) < 0.06
    assert t.loc["sla", "var"] < t.loc["fft", "var"]


def test_annual_loss_mean_matches_frequency_times_severity():
    m = op.fit_lda(_events(seed=2), threshold=2e4, severity="lognormal")
    d = m.annual_loss("fft")
    el = m.frequency.mean * m.severity.mean
    assert d.mean == pytest.approx(el, rel=0.01)
    assert d.tail_mass < 1e-3
    assert d.expected_shortfall(0.999) > d.quantile(0.999)


def test_mc_quantile_ci_and_es():
    d = op.AnnualLossDistribution("mc", samples=np.arange(1, 10_001, dtype=float))
    assert d.quantile(0.99) == 9900
    lo, hi = d.quantile_ci(0.99)
    assert lo < 9900 < hi
    assert d.expected_shortfall(0.99) == pytest.approx(9950.5, rel=1e-3)
    assert d.sf(5000) == pytest.approx(0.5)


def test_single_loss_approximation_formula():
    sev = op.LognormalSeverity(10, 2.5)
    freq = op.FrequencyModel("poisson", 20.0)
    sla = op.single_loss_approximation(sev, freq, 0.999)
    assert sla["sla"] == pytest.approx(sev.ppf(1 - 0.001 / 20))
    assert sla["sla_corrected"] == pytest.approx(sla["sla"] + 19 * sev.mean)
    with pytest.raises(ValueError):
        op.single_loss_approximation(sev, op.FrequencyModel("poisson", 0.0005), 0.999)


def test_panjer_underflow_raises():
    freq = op.FrequencyModel("poisson", 2000.0)
    f = op.discretize_severity(op.LognormalSeverity(0, 1), 0.1, 64)
    with pytest.raises(FloatingPointError):
        op.compound_panjer(freq, f)


def test_capital_bootstrap_ci_reproducible():
    m = op.fit_lda(_events(seed=7), threshold=2e4, severity="lognormal")
    c1 = m.capital(n_boot=40, seed=1)
    c2 = m.capital(n_boot=40, seed=1)
    assert c1["var_ci"] == c2["var_ci"]
    lo, hi = c1["var_ci"]
    assert lo < c1["var"] < hi
    assert c1["unexpected_loss"] == pytest.approx(c1["var"] - c1["expected_loss"])
    assert "VaR 99.9%" in m.to_markdown()


# -- aggregation --------------------------------------------------------------


def _two_cells():
    a = op.fit_lda(
        _events(lam=30, seed=11), threshold=2e4, severity="lognormal", name="a"
    )
    b = op.fit_lda(
        _events(lam=50, mu=9, sigma=1.5, seed=12), threshold=2e4, severity="lognormal"
    )
    return {"a": a, "b": b}


def test_aggregation_comonotonic_and_independent():
    cells = _two_cells()
    full = op.aggregate_cells(cells, correlation=1.0, n_sim=100_000, seed=0)
    assert full.total_var == pytest.approx(full.comonotonic_var, rel=1e-3)
    ind = op.aggregate_cells(cells, correlation=0.0, n_sim=100_000, seed=0)
    assert ind.diversification_benefit > 0.01
    assert ind.contributions.sum() == pytest.approx(ind.total_var)
    assert ind.summary()["subadditive"]
    mid = op.aggregate_cells(cells, correlation=0.5, n_sim=100_000, seed=0)
    assert ind.total_var <= mid.total_var <= full.total_var * 1.001


def test_aggregation_correlation_validation():
    cells = _two_cells()
    with pytest.raises(ValueError):
        op.aggregate_cells(cells, correlation=np.array([[1, 2], [2, 1]]), n_sim=1000)
    with pytest.raises(ValueError):
        op.aggregate_cells(cells, correlation=np.eye(3), n_sim=1000)


def test_fit_cells_shares_observation_years():
    a = _events(seed=1).assign(cell="retail")
    b = _events(seed=2).query("year < 2016").assign(cell="trading")
    cells = op.fit_cells(pd.concat([a, b]), threshold=2e4, severity="lognormal")
    assert set(cells) == {"retail", "trading"}
    assert cells["trading"].years.size == 10
    assert cells["trading"].counts[-1] == 0


# -- SMA ----------------------------------------------------------------------


def test_sma_buckets_and_ilm():
    small = op.sma_capital(0.5e9, average_annual_loss=1e9)
    assert small["bic"] == pytest.approx(0.06e9)
    assert small["ilm"] == 1.0 and small["bucket"] == 1
    mid = op.sma_capital(10e9, average_annual_loss=0.098e9)
    assert mid["bic"] == pytest.approx(0.12e9 + 9e9 * 0.15)
    assert mid["loss_component"] == pytest.approx(1.47e9)
    assert mid["ilm"] == pytest.approx(1.0)  # LC = BIC
    big = op.sma_capital(40e9, annual_losses=[1e9] * 10)
    assert big["bic"] == pytest.approx(0.12e9 + 29e9 * 0.15 + 10e9 * 0.18)
    assert big["ilm"] == pytest.approx(np.log(np.e - 1 + (15e9 / big["bic"]) ** 0.8))
    assert op.sma_capital(40e9, 1e9, ilm_one=True)["ilm"] == 1.0
    with pytest.raises(ValueError):
        op.sma_capital(-1)


# -- plots --------------------------------------------------------------------


def test_plots_and_dashboard_render():
    m = op.fit_lda(_events(seed=9), threshold=2e4)
    for fn in (op.severity_fit_plot, op.frequency_plot, op.annual_loss_plot):
        fig, ax = fn(m)
        assert ax.has_data()
        plt.close(fig)
    fig, ax = op.method_comparison_plot(m, seed=0)
    assert len(ax.patches) == 5
    plt.close(fig)
    agg = op.aggregate_cells(_two_cells(), correlation=0.3, n_sim=20_000, seed=0)
    fig, ax = op.cell_aggregation_plot(agg)
    assert len(ax.patches) == 4
    plt.close(fig)
    fig, axes = op.oprisk_dashboard(m)
    assert axes.shape == (2, 2)
    plt.close(fig)
    mc = m.annual_loss("mc", n_sim=20_000, seed=0)
    fig, ax = op.annual_loss_plot(m, dist=mc)
    plt.close(fig)


def test_heavier_tail_more_capital():
    x_light = stats.lognorm.rvs(1.0, scale=np.exp(10), size=2000, random_state=0)
    x_heavy = stats.lognorm.rvs(2.0, scale=np.exp(10), size=2000, random_state=0)
    yrs = np.repeat(np.arange(2000, 2020), 100)
    light = op.fit_lda(
        pd.DataFrame({"year": yrs, "amount": x_light}), severity="lognormal"
    )
    heavy = op.fit_lda(
        pd.DataFrame({"year": yrs, "amount": x_heavy}), severity="lognormal"
    )
    cl, ch = light.capital(), heavy.capital()
    assert ch["var"] / ch["expected_loss"] > cl["var"] / cl["expected_loss"]
