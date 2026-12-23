"""Tests for riskplot.charts.creditportfolio (Vasicek / ASRF credit loss)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate, stats  # noqa: E402

import riskplot  # noqa: E402
from riskplot.charts.creditportfolio import (  # noqa: E402
    CreditPortfolioResult,
    _homogeneous_loss_pmf,
    basel_irb_capital,
    contribution_plot,
    correlation_sensitivity,
    correlation_sensitivity_plot,
    credit_portfolio_dashboard,
    granularity_curve,
    granularity_plot,
    loss_distribution_plot,
    simulate_portfolio_loss,
    vasicek_cdf,
    vasicek_es,
    vasicek_pdf,
    vasicek_quantile,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------------------
# large homogeneous portfolio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pd_, rho", [(0.01, 0.2), (0.002, 0.12), (0.1, 0.4)])
def test_quantile_inverts_cdf(pd_, rho):
    for a in (0.5, 0.9, 0.99, 0.999):
        x = vasicek_quantile(a, pd_, rho)
        assert vasicek_cdf(x, pd_, rho) == pytest.approx(a, abs=1e-10)


def test_quantile_known_value():
    # Phi((Phi^-1(0.01) + sqrt(0.2) Phi^-1(0.999)) / sqrt(0.8))
    expected = stats.norm.cdf(
        (stats.norm.ppf(0.01) + math.sqrt(0.2) * stats.norm.ppf(0.999)) / math.sqrt(0.8)
    )
    assert vasicek_quantile(0.999, 0.01, 0.2) == pytest.approx(expected)
    assert vasicek_quantile(0.999, 0.01, 0.2) == pytest.approx(0.14553, abs=1e-4)
    assert vasicek_quantile(0.999, 0.01, 0.2, lgd=0.45) == pytest.approx(
        0.45 * expected
    )


def test_pdf_integrates_to_one_and_matches_cdf_derivative():
    pd_, rho, lgd = 0.02, 0.15, 0.6
    total, _ = integrate.quad(
        lambda x: vasicek_pdf(x, pd_, rho, lgd), 0, lgd, limit=200
    )
    assert total == pytest.approx(1.0, abs=1e-6)
    mean, _ = integrate.quad(
        lambda x: x * vasicek_pdf(x, pd_, rho, lgd), 0, lgd, limit=200
    )
    assert mean == pytest.approx(lgd * pd_, rel=1e-5)
    xs = np.array([0.005, 0.02, 0.08])
    h = 1e-6
    deriv = (
        vasicek_cdf(xs + h, pd_, rho, lgd) - vasicek_cdf(xs - h, pd_, rho, lgd)
    ) / (2 * h)
    np.testing.assert_allclose(vasicek_pdf(xs, pd_, rho, lgd), deriv, rtol=1e-4)


def test_pdf_cdf_outside_support():
    assert vasicek_pdf(-0.1, 0.01, 0.2) == 0.0
    assert vasicek_pdf(1.2, 0.01, 0.2) == 0.0
    assert vasicek_cdf(0.0, 0.01, 0.2) == 0.0
    assert vasicek_cdf(0.5, 0.01, 0.2, lgd=0.5) == 1.0


@pytest.mark.parametrize(
    "pd_, rho, alpha", [(0.01, 0.2, 0.999), (0.05, 0.1, 0.99), (0.003, 0.3, 0.995)]
)
def test_es_matches_quantile_integral(pd_, rho, alpha):
    num, _ = integrate.quad(
        lambda u: vasicek_quantile(u, pd_, rho), alpha, 1 - 1e-14, limit=400
    )
    num /= 1 - alpha
    assert vasicek_es(alpha, pd_, rho) == pytest.approx(num, rel=2e-4)
    assert vasicek_es(alpha, pd_, rho) > vasicek_quantile(alpha, pd_, rho)


def test_degenerate_cases():
    assert vasicek_quantile(0.999, 0.01, 0.0) == pytest.approx(0.01)
    assert vasicek_es(0.999, 0.01, 0.0, lgd=0.5) == pytest.approx(0.005)
    assert vasicek_quantile(0.999, 0.0, 0.2) == 0.0
    assert vasicek_es(0.999, 0.0, 0.2) == 0.0
    assert vasicek_quantile(0.999, 1.0, 0.2, lgd=0.4) == pytest.approx(0.4)
    assert vasicek_es(0.999, 1.0, 0.2, lgd=0.4) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        vasicek_cdf(0.1, 0.01, 0.0)
    with pytest.raises(ValueError):
        vasicek_pdf(0.1, 0.01, 0.2, lgd=0.0)


def test_lhp_input_validation():
    with pytest.raises(ValueError):
        vasicek_quantile(1.0, 0.01, 0.2)
    with pytest.raises(ValueError):
        vasicek_quantile(0.99, 1.2, 0.2)
    with pytest.raises(ValueError):
        vasicek_quantile(0.99, 0.01, 1.0)
    with pytest.raises(ValueError):
        vasicek_es(0.99, 0.01, np.nan)


def test_quantile_broadcasts():
    out = vasicek_quantile(0.999, np.array([0.01, 0.02]), np.array([0.1, 0.2]))
    assert out.shape == (2,)
    assert out[1] > out[0]


# ---------------------------------------------------------------------------
# Basel IRB
# ---------------------------------------------------------------------------


def test_basel_corporate_known_risk_weight():
    # BCBS reference point: PD 1%, LGD 45%, M 2.5 -> RW 92.32%.
    row = basel_irb_capital(0.01, lgd=0.45, maturity=2.5).iloc[0]
    assert row["risk_weight"] == pytest.approx(0.9232, abs=5e-4)
    assert row["correlation"] == pytest.approx(0.1928, abs=1e-4)


def test_basel_matches_formula_and_vasicek():
    pd_, lgd, m = 0.02, 0.4, 3.0
    row = basel_irb_capital(pd_, lgd=lgd, maturity=m, ead=200.0).iloc[0]
    w = (1 - math.exp(-50 * pd_)) / (1 - math.exp(-50))
    r = 0.12 * w + 0.24 * (1 - w)
    b = (0.11852 - 0.05478 * math.log(pd_)) ** 2
    ma = (1 + (m - 2.5) * b) / (1 - 1.5 * b)
    k = (lgd * vasicek_quantile(0.999, pd_, r) - pd_ * lgd) * ma
    assert row["K"] == pytest.approx(k)
    assert row["rwa"] == pytest.approx(12.5 * k * 200)
    assert row["capital"] == pytest.approx(k * 200)


def test_basel_correlation_bounds_maturity_and_floor():
    tiny = basel_irb_capital(1e-6).iloc[0]
    assert tiny["pd"] == pytest.approx(0.0003)  # floored
    high = basel_irb_capital(0.5).iloc[0]
    assert high["correlation"] == pytest.approx(0.12, abs=1e-6)
    assert basel_irb_capital(0.0003).iloc[0]["correlation"] < 0.24
    one_year = basel_irb_capital(0.01, maturity=1.0).iloc[0]
    assert one_year["maturity_adjustment"] == pytest.approx(1.0)
    # maturity clipped to [1, 5]
    assert basel_irb_capital(0.01, maturity=10).iloc[0]["K"] == pytest.approx(
        basel_irb_capital(0.01, maturity=5).iloc[0]["K"]
    )
    assert basel_irb_capital(1.0).iloc[0]["K"] == 0.0


def test_basel_sme_and_retail():
    base = basel_irb_capital(0.01).iloc[0]
    small = basel_irb_capital(0.01, sales=5).iloc[0]
    big = basel_irb_capital(0.01, sales=80).iloc[0]
    assert small["correlation"] == pytest.approx(base["correlation"] - 0.04)
    assert big["correlation"] == pytest.approx(base["correlation"])
    mort = basel_irb_capital(0.01, asset_class="retail_mortgage").iloc[0]
    assert mort["correlation"] == 0.15 and mort["maturity_adjustment"] == 1.0
    assert mort["K"] == pytest.approx(
        0.45 * vasicek_quantile(0.999, 0.01, 0.15) - 0.0045
    )
    assert (
        basel_irb_capital(0.01, asset_class="retail_revolving").iloc[0]["correlation"]
        == 0.04
    )
    other = basel_irb_capital(0.01, asset_class="retail_other").iloc[0]
    assert 0.03 < other["correlation"] < 0.16
    with pytest.raises(ValueError):
        basel_irb_capital(0.01, asset_class="sovereign_bond")


def test_basel_vectorised():
    out = basel_irb_capital([0.001, 0.01, 0.05], lgd=0.45, ead=[1, 2, 3])
    assert len(out) == 3
    assert out["risk_weight"].is_monotonic_increasing


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------


def _homog_exact(n, pd_, rho, alpha):
    return granularity_curve(pd_, rho, lgd=1.0, alpha=alpha, n_obligors=[n]).iloc[0]


def test_mc_matches_exact_homogeneous_portfolio():
    n, pd_, rho, alpha = 200, 0.02, 0.15, 0.99
    res = simulate_portfolio_loss(
        ead=np.ones(n), pd=pd_, lgd=1.0, rho=rho, alpha=alpha, n_sims=120_000, seed=3
    )
    exact = _homog_exact(n, pd_, rho, alpha)
    assert res.el == pytest.approx(n * pd_, rel=0.02)
    assert res.el_analytic == pytest.approx(n * pd_)
    assert res.var / n == pytest.approx(exact["var"], abs=1.5 / n)
    assert res.es / n == pytest.approx(exact["es"], rel=0.03)
    # Unexpected loss vs exact mixture variance
    pmf = _homogeneous_loss_pmf(n, pd_, rho)
    k = np.arange(n + 1)
    sd = math.sqrt(pmf @ k**2 - (pmf @ k) ** 2)
    assert res.ul == pytest.approx(sd, rel=0.03)


def test_mc_asrf_and_granularity_gap():
    n = 2000
    res = simulate_portfolio_loss(
        ead=np.ones(n), pd=0.01, lgd=0.5, rho=0.2, alpha=0.99, n_sims=20_000, seed=0
    )
    assert res.asrf_var == pytest.approx(n * vasicek_quantile(0.99, 0.01, 0.2, 0.5))
    assert abs(res.granularity_gap) / res.asrf_var < 0.05
    # Concentrated book: one name holds half the exposure -> big positive gap
    ead = np.r_[np.ones(50), 50.0]
    conc = simulate_portfolio_loss(
        ead=ead, pd=0.01, lgd=0.5, rho=0.2, alpha=0.995, n_sims=40_000, seed=0
    )
    assert conc.granularity_gap > 0
    assert conc.effective_n < 5
    assert conc.obligors["es_share"].iloc[-1] > 0.4


def test_contributions_sum_to_es_and_are_symmetric():
    n = 100
    res = simulate_portfolio_loss(
        ead=np.ones(n), pd=0.02, lgd=0.45, rho=0.2, alpha=0.99, n_sims=50_000, seed=11
    )
    o = res.obligors
    assert o["es_contribution"].sum() == pytest.approx(res.es, rel=1e-12)
    assert o["es_share"].sum() == pytest.approx(1.0)
    assert o["es_contribution"].std() / o["es_contribution"].mean() < 0.15
    assert (o["es_capital_contribution"] == o["es_contribution"] - o["el"]).all()
    assert res.es >= res.var >= res.el
    assert res.economic_capital == pytest.approx(res.var - res.el)
    assert res.es_capital == pytest.approx(res.es - res.el)
    assert np.isfinite(res.es_standard_error) and res.es_standard_error > 0


def test_tail_set_definition():
    res = simulate_portfolio_loss(
        ead=np.ones(30), pd=0.05, rho=0.3, alpha=0.95, n_sims=2_000, seed=5
    )
    k = math.ceil(0.05 * 2000)
    srt = np.sort(res.losses)
    assert res.var == srt[-k]
    assert res.es == pytest.approx(srt[-k:].mean())
    assert res.exceedance_probability(res.var) <= 0.05


def test_seed_reproducibility():
    kw = dict(ead=np.ones(20), pd=0.03, rho=0.2, n_sims=5_000, alpha=0.99)
    a = simulate_portfolio_loss(**kw, seed=42)
    b = simulate_portfolio_loss(**kw, seed=42)
    c = simulate_portfolio_loss(**kw, seed=43)
    np.testing.assert_array_equal(a.losses, b.losses)
    pd.testing.assert_frame_equal(a.obligors, b.obligors)
    assert not np.array_equal(a.losses, c.losses)


def test_many_blocks_large_portfolio():
    # 2_000_000 // 3000 = 666 scenarios per block -> many blocks
    res = simulate_portfolio_loss(
        ead=np.ones(3000), pd=0.01, lgd=1.0, rho=0.1, alpha=0.99, n_sims=3_000, seed=1
    )
    assert res.losses.shape == (3000,)
    assert res.el == pytest.approx(30, rel=0.05)
    assert res.obligors["es_contribution"].sum() == pytest.approx(res.es)


def test_t_copula_keeps_pd_and_fattens_tail():
    kw = dict(
        ead=np.ones(300), pd=0.01, lgd=1.0, rho=0.15, alpha=0.999, n_sims=60_000, seed=2
    )
    g = simulate_portfolio_loss(**kw)
    t = simulate_portfolio_loss(**kw, copula="t", dof=4)
    assert t.el == pytest.approx(3.0, rel=0.05)
    assert t.es > g.es
    assert t.copula == "t" and t.dof == 4.0 and g.dof is None


def test_zero_correlation_is_binomial():
    n, pd_ = 400, 0.05
    res = simulate_portfolio_loss(
        ead=np.ones(n), pd=pd_, lgd=1.0, rho=0.0, alpha=0.99, n_sims=50_000, seed=9
    )
    assert res.var == pytest.approx(stats.binom.ppf(0.99, n, pd_), abs=1)
    assert res.ul == pytest.approx(math.sqrt(n * pd_ * (1 - pd_)), rel=0.03)


def test_edge_obligors():
    book = pd.DataFrame(
        {
            "ead": [10.0, 5.0, 0.0, 1.0],
            "pd": [0.0, 1.0, 0.2, 0.05],
            "lgd": [0.5, 0.4, 0.5, 0.5],
        },
        index=["safe", "defaulted", "no_exposure", "normal"],
    )
    res = simulate_portfolio_loss(book, rho=0.2, alpha=0.99, n_sims=10_000, seed=0)
    o = res.obligors
    assert o.loc["safe", "es_contribution"] == 0.0
    assert o.loc["defaulted", "es_contribution"] == pytest.approx(2.0)
    assert o.loc["no_exposure", "es_contribution"] == 0.0
    assert (res.losses >= 2.0).all()
    assert list(o.index) == list(book.index)


def test_portfolio_defaults_and_errors():
    res = simulate_portfolio_loss(
        pd.DataFrame({"ead": [1.0, 2.0], "pd": [0.01, 0.02]}), rho=0.1, n_sims=500
    )
    assert (res.obligors["lgd"] == 0.45).all()
    with pytest.raises(ValueError):
        simulate_portfolio_loss(pd.DataFrame({"ead": [1.0]}), rho=0.1)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(pd.DataFrame({"ead": [1.0], "pd": [0.1]}))
    with pytest.raises(TypeError):
        simulate_portfolio_loss([1, 2, 3])
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0, -1.0], pd=0.01, rho=0.1)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[0.0, 0.0], pd=0.01, rho=0.1)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0], pd=0.01, rho=1.0)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0], pd=0.01, rho=0.1, copula="clayton")
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0], pd=0.01, rho=0.1, n_sims=1)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0], pd=0.01, rho=0.1, alpha=1.0)
    with pytest.raises(ValueError):
        simulate_portfolio_loss(ead=[1.0])


def test_summary_fields():
    res = simulate_portfolio_loss(ead=np.ones(10), pd=0.05, rho=0.2, n_sims=1_000)
    s = res.summary()
    assert isinstance(res, CreditPortfolioResult)
    for key in (
        "var",
        "es",
        "economic_capital",
        "asrf_var",
        "granularity_gap",
        "effective_n",
    ):
        assert key in s.index
    assert s["effective_n"] == pytest.approx(10)
    assert res.hhi == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# sensitivities
# ---------------------------------------------------------------------------


def test_correlation_sensitivity():
    tab = correlation_sensitivity(0.01, [0.0, 0.1, 0.2, 0.3], lgd=0.45, alpha=0.999)
    assert tab["var"].is_monotonic_increasing
    assert tab["es"].is_monotonic_increasing
    assert tab.loc[0, "var"] == pytest.approx(0.0045)
    assert tab.loc[0, "capital"] == pytest.approx(0.0, abs=1e-12)
    assert (tab["es"] >= tab["var"] - 1e-12).all()
    assert len(correlation_sensitivity(0.02)) == 26


def test_granularity_curve_converges():
    tab = granularity_curve(
        0.01, 0.2, lgd=0.45, alpha=0.999, n_obligors=[10, 100, 1000, 10000]
    )
    assert (tab["var_add_on"] >= -1e-3).all()
    assert tab["es_add_on"].abs().is_monotonic_decreasing
    assert abs(tab["es_add_on"].iloc[-1]) < 1e-3
    assert abs(tab["var_add_on"].iloc[-1]) < 2e-3


def test_homogeneous_pmf():
    pmf = _homogeneous_loss_pmf(50, 0.03, 0.25)
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf @ np.arange(51) == pytest.approx(1.5, rel=1e-6)
    np.testing.assert_allclose(
        _homogeneous_loss_pmf(20, 0.1, 0.0), stats.binom.pmf(np.arange(21), 20, 0.1)
    )
    with pytest.raises(ValueError):
        granularity_curve(0.01, 0.2, n_obligors=[0])


def test_granularity_single_name():
    row = granularity_curve(0.01, 0.2, lgd=1.0, alpha=0.995, n_obligors=[1]).iloc[0]
    # one name defaults with prob 1% > 0.5% -> VaR is the full loss
    assert row["var"] == 1.0 and row["es"] == pytest.approx(1.0)
    row = granularity_curve(0.001, 0.2, lgd=1.0, alpha=0.99, n_obligors=[1]).iloc[0]
    assert row["var"] == 0.0
    assert row["es"] == pytest.approx(0.001 / 0.01)


# ---------------------------------------------------------------------------
# plots and exports
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def result():
    rng = np.random.default_rng(0)
    book = pd.DataFrame(
        {
            "ead": rng.lognormal(0, 1, 60),
            "pd": rng.uniform(0.005, 0.05, 60),
            "lgd": 0.45,
            "rho": 0.15,
        }
    )
    return simulate_portfolio_loss(book, alpha=0.99, n_sims=8_000, seed=1)


def test_plots(result):
    fig, ax = loss_distribution_plot(result)
    assert ax.get_yscale() == "log"
    assert len(ax.get_legend().get_texts()) >= 4
    fig, ax = contribution_plot(result, top=5)
    assert len(ax.get_yticks()) == 5
    fig, ax = correlation_sensitivity_plot(
        correlation_sensitivity(0.02), current_rho=0.15
    )
    assert len(ax.lines) == 4
    fig, ax = granularity_plot(granularity_curve(0.02, 0.15))
    assert ax.get_xscale() == "log"
    fig, axes = credit_portfolio_dashboard(result)
    assert axes.shape == (2, 2)
    _, ax2 = plt.subplots()
    fig, ax = loss_distribution_plot(result, ax=ax2, log_scale=False, show_lhp=False)
    assert ax is ax2


def test_t_copula_plot_skips_lhp():
    res = simulate_portfolio_loss(
        ead=np.ones(20), pd=0.02, rho=0.2, n_sims=2_000, copula="t", dof=5
    )
    fig, ax = loss_distribution_plot(res)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert not any("LHP" in label for label in labels)


def test_top_level_exports():
    assert riskplot.simulate_portfolio_loss is simulate_portfolio_loss
    assert riskplot.charts.basel_irb_capital is basel_irb_capital
    assert "vasicek_es" in riskplot.charts.__all__
