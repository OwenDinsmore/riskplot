"""Tests for riskplot.charts.prepayment (mortgage prepayment risk)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import prepayment as pp  # noqa: E402


def _annuity_balance(b0, rate, term, t):
    c = rate / 12
    return b0 * ((1 + c) ** term - (1 + c) ** t) / ((1 + c) ** term - 1)


# ---------------------------------------------------------------- speeds


def test_cpr_smm_roundtrip_and_known_value():
    assert pp.cpr_to_smm(0.06) == pytest.approx(0.005143, abs=1e-6)
    x = np.linspace(0, 0.99, 17)
    np.testing.assert_allclose(pp.smm_to_cpr(pp.cpr_to_smm(x)), x, atol=1e-12)
    with pytest.raises(ValueError):
        pp.cpr_to_smm(1.2)
    with pytest.raises(ValueError):
        pp.smm_to_cpr(-0.1)


def test_psa_benchmark_ramp():
    c = pp.psa_cpr(360, 100)
    assert c[0] == pytest.approx(0.002)
    assert c[29] == pytest.approx(0.06)
    assert np.all(c[29:] == pytest.approx(0.06))
    np.testing.assert_allclose(pp.psa_cpr(360, 250), 2.5 * c)
    # seasoning shifts the ramp
    assert pp.psa_cpr(1, 100, age=3)[0] == pytest.approx(0.008)
    assert pp.psa_cpr(12, 5000).max() == 1.0


def test_refi_curve_shape():
    x = np.linspace(-0.03, 0.04, 50)
    c = pp.refi_cpr(x)
    assert np.all(np.diff(c) > 0)
    assert pp.refi_cpr(0.0075) == pytest.approx((0.06 + 0.45) / 2)
    assert c[0] == pytest.approx(0.06, abs=1e-3)
    assert c[-1] == pytest.approx(0.45, abs=1e-3)
    seasoned = pp.refi_cpr(0.01, loan_age=np.array([15, 30, 60]))
    assert seasoned[0] == pytest.approx(0.5 * seasoned[1])
    assert seasoned[1] == pytest.approx(seasoned[2])
    with pytest.raises(ValueError):
        pp.refi_cpr(0.0, base=0.5, max_cpr=0.2)


# ---------------------------------------------------------------- cash flows


def test_no_prepay_matches_annuity():
    cf = pp.pool_cashflows(1000.0, 0.06, 360)
    t = np.arange(1, 361)
    np.testing.assert_allclose(
        cf["end_balance"].to_numpy(), _annuity_balance(1000.0, 0.06, 360, t), atol=1e-8
    )
    assert cf["payment"].std() < 1e-9  # level payment
    assert cf["payment"].iloc[0] == pytest.approx(5.99551, abs=1e-5)
    assert cf["prepayment"].sum() == 0
    assert (cf["scheduled_principal"].sum()) == pytest.approx(1000.0)


def test_constant_smm_balance_identity_and_conservation():
    smm = 0.01
    cf = pp.pool_cashflows(500.0, 0.07, 240, smm=smm, pass_through_rate=0.065)
    t = np.arange(1, 241)
    expected = _annuity_balance(500.0, 0.07, 240, t) * (1 - smm) ** t
    np.testing.assert_allclose(
        cf["end_balance"].to_numpy()[:-1], expected[:-1], rtol=1e-10
    )
    principal = cf["scheduled_principal"] + cf["prepayment"]
    assert principal.sum() == pytest.approx(500.0)
    # servicing strip is the rate difference on the balance
    np.testing.assert_allclose(
        cf["servicing"], cf["begin_balance"] * 0.005 / 12, rtol=1e-12
    )
    np.testing.assert_allclose(cf["cpr"], pp.smm_to_cpr(smm))


def test_zero_rate_and_full_prepay():
    cf = pp.pool_cashflows(120.0, 0.0, 12)
    np.testing.assert_allclose(cf["scheduled_principal"], 10.0)
    cf1 = pp.pool_cashflows(100.0, 0.05, 360, smm=1.0)
    assert cf1["end_balance"].iloc[0] == pytest.approx(0.0)
    a = pp.pool_analytics(cf1, yield_=0.05)
    assert a["wal"] == pytest.approx(1 / 12)
    assert a["final_month"] == 1


def test_input_validation():
    with pytest.raises(ValueError):
        pp.pool_cashflows(100, 0.05, 360, cpr=0.1, psa=100)
    with pytest.raises(ValueError):
        pp.pool_cashflows(100, 0.05, 360, pass_through_rate=0.06)
    with pytest.raises(ValueError):
        pp.pool_cashflows(100, 0.05, 0)
    with pytest.raises(ValueError):
        pp.pool_cashflows(100, 0.05, 10, smm=np.full(9, 0.01))


# ---------------------------------------------------------------- analytics


@pytest.mark.parametrize("psa", [0, 100, 300])
def test_par_at_coupon_for_any_speed(psa):
    cf = pp.pool_cashflows(1e6, 0.07, 357, psa=psa, pass_through_rate=0.065, age=3)
    assert pp.pool_analytics(cf, yield_=0.065)["price"] == pytest.approx(100.0)


def test_fabozzi_165_psa_average_life():
    # Fabozzi's textbook pool: 7.5% pass-through, 8.125% WAC, 357 months left,
    # seasoned 3 months; the Handbook reports an average life of ~8.76 years.
    cf = pp.pool_cashflows(400e6, 0.08125, 357, psa=165, pass_through_rate=0.075, age=3)
    wal = pp.pool_analytics(cf, yield_=0.075)["wal"]
    assert wal == pytest.approx(8.76, abs=0.05)
    # faster speeds shorten the life monotonically
    wals = [
        pp.pool_analytics(
            pp.pool_cashflows(1.0, 0.08125, 357, psa=s, pass_through_rate=0.075, age=3),
            yield_=0.075,
        )["wal"]
        for s in (0, 50, 100, 165, 300, 500)
    ]
    assert np.all(np.diff(wals) < 0)


def test_yield_price_roundtrip_and_duration_numeric():
    cf = pp.pool_cashflows(100.0, 0.065, 360, psa=150, pass_through_rate=0.06)
    a = pp.pool_analytics(cf, yield_=0.055)
    b = pp.pool_analytics(cf, price=a["price"])
    assert b["yield"] == pytest.approx(0.055, abs=1e-10)
    h = 1e-5
    up = pp.pool_analytics(cf, yield_=0.055 + h)["price"]
    dn = pp.pool_analytics(cf, yield_=0.055 - h)["price"]
    assert (dn - up) / (2 * h * a["price"]) == pytest.approx(
        a["modified_duration"], rel=1e-6
    )
    assert (dn + up - 2 * a["price"]) / (h**2 * a["price"]) == pytest.approx(
        a["convexity"], rel=1e-3
    )
    assert a["dv01"] == pytest.approx(a["modified_duration"] * a["price"] / 1e4)
    with pytest.raises(ValueError):
        pp.pool_analytics(cf)


def test_effective_duration_equals_static_without_rate_response():
    flat = {"base": 0.08, "max_cpr": 0.08}
    e = pp.effective_duration(100, 0.065, 360, 0.06, 0.06, 0.06, curve=flat, bump=1e-4)
    assert e["duration"] == pytest.approx(e["static_duration"], rel=1e-4)
    assert e["convexity"] == pytest.approx(e["static_convexity"], rel=2e-2)
    assert not e["negative_convexity"]


def test_effective_duration_negative_convexity_near_the_money():
    e = pp.effective_duration(100, 0.065, 360, 0.06, 0.06, pass_through_rate=0.06)
    assert e["negative_convexity"]
    assert e["convexity"] < 0 < e["bond_convexity"]
    assert e["duration"] < e["bond_duration"]
    assert e["scenario_cpr"]["down"] > e["cpr"] > e["scenario_cpr"]["up"]
    # price gain from a rally is smaller than the loss from a selloff
    assert e["prices"]["down"] - e["price"] < e["price"] - e["prices"]["up"]
    # deep out of the money the option is nearly worthless: convexity turns positive
    far = pp.effective_duration(100, 0.065, 360, 0.09, 0.09, pass_through_rate=0.06)
    assert far["convexity"] > 0


def test_price_rate_profile_option_cost():
    prof = pp.price_rate_profile(
        100, 0.065, 360, 0.06, 0.06, pass_through_rate=0.06, shifts=[-0.02, 0, 0.02]
    )
    assert list(prof.index) == [-0.02, 0.0, 0.02]
    # premium pool: prepayments cost the holder; discount pool: par paydowns help
    assert prof["option_cost"].iloc[0] > 5
    assert prof["option_cost"].iloc[1] == pytest.approx(0.0, abs=1e-9)
    assert prof["option_cost"].iloc[-1] < 0
    assert prof["mbs_price"].iloc[0] < prof["bond_price"].iloc[0]
    assert prof["wal"].is_monotonic_increasing
    assert prof["cpr"].is_monotonic_decreasing


# ---------------------------------------------------------------- estimation


def test_empirical_smm_recovers_projection():
    smm = np.linspace(0.002, 0.03, 60)
    cf = pp.pool_cashflows(1e6, 0.07, 360, smm=np.r_[smm, np.zeros(300)])
    head = cf.iloc[:60]
    est = pp.empirical_smm(
        head["begin_balance"], head["end_balance"], 0.07, 360 - np.arange(60)
    )
    np.testing.assert_allclose(est["smm"], smm, atol=1e-12)
    np.testing.assert_allclose(est["prepayment"], head["prepayment"], rtol=1e-9)


def test_empirical_smm_wilson_interval_coverage():
    rng = np.random.default_rng(0)
    p, m, reps = 0.02, 400, 2000
    k = rng.binomial(m, p, size=reps)
    est = pp.empirical_smm(
        np.full(reps, 1e5),
        np.full(reps, 9e4),
        0.06,
        300,
        loans=m,
        loans_prepaid=k,
    )
    cover = np.mean((est["smm_low"] <= p) & (p <= est["smm_high"]))
    assert 0.92 < cover < 0.98
    assert np.all(est["cpr_low"] <= est["cpr_high"])


def test_empirical_smm_rejects_impossible_balances():
    with pytest.raises(ValueError):
        pp.empirical_smm(100.0, 120.0, 0.06, 300)
    with pytest.raises(ValueError):
        pp.empirical_smm(100.0, 90.0, 0.06, 300, loans=10)


def test_fit_refi_curve_recovers_parameters():
    rng = np.random.default_rng(1)
    true = {"base": 0.05, "max_cpr": 0.50, "midpoint": 0.01, "slope": 300.0}
    x = rng.uniform(-0.02, 0.035, 400)
    y = pp.refi_cpr(x, **true) + rng.normal(0, 0.01, x.size)
    w = rng.uniform(1, 5, x.size)
    fit = pp.fit_refi_curve(x, y, weights=w)
    for k, v in true.items():
        assert abs(fit["params"][k] - v) < 4 * fit["se"][k] + 1e-9
    assert fit["rmse"] == pytest.approx(0.01, rel=0.2)
    again = pp.refi_cpr(0.01, **fit["params"].to_dict())
    assert again == pytest.approx(pp.refi_cpr(0.01, **true), abs=0.02)
    with pytest.raises(ValueError):
        pp.fit_refi_curve(x[:4], y[:4])


# ---------------------------------------------------------------- plots


def test_plots_return_figures():
    cf = pp.pool_cashflows(100.0, 0.065, 360, psa=150, pass_through_rate=0.06)
    fig, _ = pp.cashflow_plot(cf)
    assert isinstance(fig, plt.Figure)
    prof = pp.price_rate_profile(
        100, 0.065, 360, 0.06, 0.06, shifts=np.linspace(-0.01, 0.01, 5)
    )
    fig2, _ = pp.price_rate_plot(prof)
    x = np.linspace(-0.01, 0.02, 20)
    fig3, _ = pp.scurve_plot(x, pp.refi_cpr(x), weights=np.ones_like(x))
    fig4 = pp.prepayment_dashboard(100, 0.065, 360, 0.06, 0.06, pass_through_rate=0.06)
    assert len(fig4.axes) >= 4
    assert isinstance(prof, pd.DataFrame)
    plt.close("all")
