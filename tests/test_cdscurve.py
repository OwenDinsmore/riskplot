"""Tests for riskplot.charts.cdscurve."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import cdscurve as cc  # noqa: E402

TENORS = [1, 3, 5, 7, 10]
SPREADS = [60, 90, 120, 140, 150]


@pytest.fixture
def curve():
    return cc.bootstrap_hazard(TENORS, SPREADS, recovery=0.4, discount=0.03)


def _brute_legs(curve, maturity, n=400_000):
    """Fine-grid midpoint quadrature of both legs (independent check)."""
    edges = np.linspace(0.0, maturity, n + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    ds = np.diff(edges)
    dens = curve.forward_hazard(mid) * curve.survival(mid) * curve.discount.df(mid)
    prot = (1 - curve.recovery) * np.sum(dens * ds)
    sched = cc._schedule(maturity, curve.freq)
    ends = sched[1:]
    rpv = np.sum(np.diff(sched) * curve.survival(ends) * curve.discount.df(ends))
    prev = sched[np.searchsorted(sched, mid, side="right") - 1]
    rpv += np.sum((mid - prev) * dens * ds)
    return prot, rpv * curve.accrual_factor


# -- curves ------------------------------------------------------------------


def test_discount_curve_reproduces_zero_rates():
    dc = cc.DiscountCurve([0.02, 0.03, 0.035], [1, 2, 5])
    t = np.array([1.0, 2.0, 5.0])
    np.testing.assert_allclose(dc.df(t), np.exp(-dc.zero_rates * t), rtol=1e-14)
    # flat forward extrapolation beyond the last knot
    f_last = dc.values[-1]
    assert np.isclose(dc.df(7.0), dc.df(5.0) * np.exp(-2 * f_last))
    flat = cc.DiscountCurve(0.04)
    assert np.isclose(flat.df(3.0), np.exp(-0.12))
    assert np.isclose(flat.shifted(0.01).df(2.0), np.exp(-0.10))


def test_flat_hazard_protection_leg_closed_form():
    lam, r, R, T = 0.02, 0.03, 0.4, 5.0
    cv = cc.HazardCurve([T], [lam], R, r)
    prot, _ = cc.cds_legs(cv, T)
    expected = (1 - R) * lam / (lam + r) * (1 - np.exp(-(lam + r) * T))
    assert np.isclose(prot, expected, rtol=1e-13)


def test_rpv01_without_accrual_on_default_is_coupon_sum():
    lam, r = 0.03, 0.02
    cv = cc.HazardCurve([5], [lam], 0.4, r, freq=1, accrual_on_default=False)
    _, rpv = cc.cds_legs(cv, 5)
    expected = cc.ACT360 * np.exp(-(lam + r) * np.arange(1, 6)).sum()
    assert np.isclose(rpv, expected, rtol=1e-13)


def test_par_spread_approaches_credit_triangle_with_frequent_coupons():
    lam, R = 0.025, 0.4
    triangle = lam * (1 - R) / cc.ACT360 / cc.BP
    quarterly = cc.HazardCurve([5], [lam], R, 0.03).par_spread(5.0)
    monthly = cc.HazardCurve([5], [lam], R, 0.03, freq=12).par_spread(5.0)
    assert abs(monthly - triangle) < abs(quarterly - triangle)
    assert abs(quarterly - triangle) / triangle < 0.005


def test_exact_legs_match_brute_force_quadrature():
    dc = cc.DiscountCurve([0.01, 0.025, 0.04], [0.5, 2.0, 6.0])
    cv = cc.HazardCurve([1, 2.5, 4, 8], [0.01, 0.03, 0.02, 0.05], 0.35, dc)
    for T in (0.6, 3.3, 4.9, 9.0):
        exact = cc.cds_legs(cv, T)
        brute = _brute_legs(cv, T)
        np.testing.assert_allclose(exact, brute, rtol=2e-6)


def test_schedule_keeps_short_front_stub():
    s = cc._schedule(4.9, 4)
    assert s[0] == 0 and np.isclose(s[-1], 4.9)
    assert np.isclose(s[1], 0.15)
    np.testing.assert_allclose(np.diff(s)[1:], 0.25)


# -- bootstrap ---------------------------------------------------------------


def test_bootstrap_reprices_every_quote(curve):
    np.testing.assert_allclose(curve.par_spread(TENORS), SPREADS, atol=1e-8)
    q = curve.quotes
    assert not q["arbitrage"].any()
    assert np.all(np.diff(curve.survival(np.linspace(0, 12, 50))) < 0)
    assert np.all(curve.hazards > 0)


def test_flat_spreads_give_flat_hazard():
    cv = cc.bootstrap_hazard([1, 2, 5, 10], [200] * 4, recovery=0.4, discount=0.02)
    np.testing.assert_allclose(cv.hazards, cv.hazards[0], rtol=1e-4)
    assert np.isclose(cv.hazards[0], 0.02 * cc.ACT360 / 0.6, rtol=5e-3)


def test_bootstrap_from_upfronts_round_trips():
    coupon = 100.0
    ref = cc.bootstrap_hazard(TENORS, SPREADS, recovery=0.4, discount=0.03)
    ups = [cc.CDSTrade(t, coupon, notional=1.0).value(ref) for t in TENORS]
    cv = cc.bootstrap_hazard(
        TENORS, upfronts=ups, coupon_bp=coupon, recovery=0.4, discount=0.03
    )
    np.testing.assert_allclose(cv.hazards, ref.hazards, rtol=1e-9)
    np.testing.assert_allclose(cv.quotes["par_spread_bp"], SPREADS, atol=1e-7)


def test_upfront_spread_conversion():
    up = cc.spread_to_upfront(300, 100, 5, recovery=0.4, discount=0.03)
    assert up > 0
    back = cc.upfront_to_spread(up, 100, 5, recovery=0.4, discount=0.03)
    assert np.isclose(back, 300, atol=1e-8)
    assert abs(cc.spread_to_upfront(100, 100, 5)) < 1e-12
    assert cc.spread_to_upfront(60, 100, 5) < 0


def test_inverted_spreads_beyond_arbitrage_are_floored_and_flagged():
    cv = cc.bootstrap_hazard([1, 2], [1000, 100], recovery=0.4)
    q = cv.quotes
    assert q["arbitrage"].tolist() == [False, True]
    assert cv.hazards[1] == 0.0
    assert q.loc[1, "pricing_error"] > 0
    assert q.loc[1, "par_spread_bp"] > 100  # cannot reach the quote
    # mildly inverted curve is fine
    ok = cc.bootstrap_hazard([1, 5], [300, 250], recovery=0.4)
    assert not ok.quotes["arbitrage"].any()
    assert ok.hazards[1] < ok.hazards[0]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(tenors=[1, 1], spreads_bp=[10, 20]),
        dict(tenors=[0, 1], spreads_bp=[10, 20]),
        dict(tenors=[1, 2], spreads_bp=[10]),
        dict(tenors=[1, 2], spreads_bp=[10, -5]),
        dict(tenors=[1], spreads_bp=[10], upfronts=[0.01]),
        dict(tenors=[1], upfronts=[0.01]),
        dict(tenors=[1], upfronts=[0.7], coupon_bp=100),
        dict(tenors=[1], spreads_bp=[10], recovery=1.0),
    ],
)
def test_bootstrap_validation(kwargs):
    with pytest.raises(ValueError):
        cc.bootstrap_hazard(**kwargs)


def test_default_probabilities_table(curve):
    tab = cc.default_probabilities(curve)
    assert tab["horizon"].tolist() == list(range(1, 11))
    assert np.all(np.diff(tab["cumulative_pd"]) > 0)
    np.testing.assert_allclose(tab["cumulative_pd"], 1 - tab["survival"])
    s = tab["survival"].to_numpy()
    prev = np.concatenate([[1.0], s[:-1]])
    np.testing.assert_allclose(tab["conditional_pd"], 1 - s / prev)
    # credit triangle is a decent approximation of the average hazard
    np.testing.assert_allclose(tab["average_hazard"], tab["triangle_hazard"], rtol=0.06)


# -- trades and risk ---------------------------------------------------------


def test_par_trade_has_zero_mtm(curve):
    tr = cc.CDSTrade(5, 120)
    assert abs(tr.value(curve)) < 1e-6
    d = tr.details(curve)
    assert np.isclose(d["par_spread_bp"], 120)
    assert np.isclose(d["protection_leg"], d["premium_leg"])


def test_buyer_and_seller_are_mirror_images(curve):
    buy = cc.cds_risk(cc.CDSTrade(5, 100, side="buy"), curve).trades
    sell = cc.cds_risk(cc.CDSTrade(5, 100, side="sell"), curve).trades
    for col in ("mtm", "cs01", "rec01", "ir01"):
        assert np.isclose(buy[col][0], -sell[col][0])
    assert buy["mtm"][0] > 0  # spread 120 > coupon 100
    assert buy["cs01"][0] > 0


def test_cs01_close_to_risky_duration(curve):
    tr = cc.CDSTrade(5, 120, notional=1e7)
    rep = cc.cds_risk(tr, curve)
    rpv = rep.trades["rpv01"][0]
    assert np.isclose(rep.trades["cs01"][0], 1e7 * rpv * cc.BP, rtol=0.02)
    # long protection: short credit convexity is small and negative
    assert rep.trades["convexity"][0] < 0


def test_bucketed_cs01_sums_to_parallel_and_ignores_later_tenors(curve):
    rep = cc.cds_risk(cc.CDSTrade(5, 100), curve)
    b = rep.bucketed_cs01["total"]
    assert np.isclose(b.sum(), rep.trades["cs01"][0], rtol=0.01)
    assert abs(b.loc[7.0]) < 1e-6 and abs(b.loc[10.0]) < 1e-6
    assert b.loc[5.0] > 0.9 * b.sum()


def test_jump_to_default(curve):
    tr = cc.CDSTrade(5, 100, notional=1e7)
    rep = cc.cds_risk(tr, curve).trades
    assert np.isclose(rep["jtd"][0], 1e7 * 0.6 - rep["mtm"][0])
    seller = cc.cds_risk(cc.CDSTrade(5, 100, side="sell"), curve).trades
    assert seller["jtd"][0] < -5e6


def test_rec01_and_ir01_signs_off_market(curve):
    # buyer of protection with spread above coupon: MtM = (s - c) * RPV01,
    # and both higher recovery and higher rates shrink RPV01.
    rep = cc.cds_risk(cc.CDSTrade(5, 50), curve).trades
    assert rep["rec01"][0] < 0
    assert rep["ir01"][0] < 0
    # par trade is nearly insensitive to recovery with spreads held
    par = cc.cds_risk(cc.CDSTrade(5, 120), curve).trades
    assert abs(par["rec01"][0]) < 1.0


def test_book_summary_adds_trades(curve):
    trades = [cc.CDSTrade(5, 100), cc.CDSTrade(10, 100, side="sell", notional=5e6)]
    rep = cc.cds_risk(trades, curve)
    s = rep.summary()
    assert np.isclose(s["mtm"], rep.trades["mtm"].sum())
    assert list(rep.bucketed_cs01.columns) == [t.name for t in trades] + ["total"]
    assert np.isclose(s["bucketed_sum"], s["cs01"], rtol=0.05, atol=50)


def test_spread_scenarios_quadratic_beats_linear(curve):
    tr = cc.CDSTrade(5, 100)
    scen = cc.spread_scenarios(tr, curve, shifts_bp=[-100, -25, 0, 25, 100, 200])
    assert -100 not in scen["shift"].tolist()  # 1y spread would go negative
    zero = scen[scen["shift"] == 0]
    assert abs(zero["pnl"].iloc[0]) < 1e-6
    moved = scen[scen["shift"].abs() <= 100]
    moved = moved[moved["shift"] != 0]
    assert np.all(moved["quadratic_error"].abs() < moved["linear_error"].abs())
    nz = scen[scen["shift"] != 0]
    assert np.all(np.sign(nz["pnl"]) == np.sign(nz["shift"]))
    rel = cc.spread_scenarios(tr, curve, shifts_bp=[50], relative=True)
    assert np.isclose(rel["avg_spread_move_bp"][0], 0.5 * np.mean(SPREADS))


def test_trade_validation():
    with pytest.raises(ValueError):
        cc.CDSTrade(5, 100, side="long")
    with pytest.raises(ValueError):
        cc.CDSTrade(0, 100)
    with pytest.raises(TypeError):
        cc.cds_risk([], cc.HazardCurve([5], [0.01]))


# -- plots -------------------------------------------------------------------


def test_plots_render(curve):
    rep = cc.cds_risk(cc.CDSTrade(5, 100), curve)
    scen = cc.spread_scenarios(cc.CDSTrade(5, 100), curve)
    for fig, ax in (
        cc.hazard_curve_plot(curve),
        cc.default_probability_plot(curve),
        cc.cs01_ladder_plot(rep),
        cc.spread_scenario_plot(scen),
    ):
        assert ax.has_data()
        plt.close(fig)
    bad = cc.bootstrap_hazard([1, 2], [1000, 100])
    fig, _ = cc.hazard_curve_plot(bad)
    plt.close(fig)


def test_dashboard(curve):
    fig, rep, scen = cc.cds_dashboard([cc.CDSTrade(5, 100)], curve)
    assert len(fig.axes) >= 4
    assert "CS01" in fig._suptitle.get_text()
    assert len(scen) > 0 and rep.trades.shape[0] == 1
    plt.close(fig)
