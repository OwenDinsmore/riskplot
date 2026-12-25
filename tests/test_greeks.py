"""Tests for riskplot.charts.greeks."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import greeks as gk  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


BASE = dict(spot=100.0, strike=95.0, expiry=0.75, vol=0.25, rate=0.03, div=0.01)


def book():
    return pd.DataFrame(
        [
            dict(
                type="call",
                strike=100,
                expiry=0.5,
                quantity=-10,
                multiplier=100,
                spot=100,
                vol=0.2,
                rate=0.02,
                underlying="SPX",
            ),
            dict(
                type="put",
                strike=90,
                expiry=0.25,
                quantity=15,
                multiplier=100,
                spot=100,
                vol=0.25,
                rate=0.02,
                underlying="SPX",
            ),
            dict(type="stock", quantity=300, spot=100, underlying="SPX"),
            dict(
                type="call",
                strike=55,
                expiry=1.0,
                quantity=20,
                multiplier=100,
                spot=50,
                vol=0.35,
                rate=0.02,
                div=0.01,
                underlying="XYZ",
                beta=1.5,
            ),
        ]
    )


def test_put_call_parity():
    c = gk.bsm_price(kind="call", **BASE)
    p = gk.bsm_price(kind="put", **BASE)
    S, K, T, r, q = (BASE[k] for k in ("spot", "strike", "expiry", "rate", "div"))
    assert c - p == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


def test_known_value():
    # Hull example: S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    assert gk.bsm_price(42, 40, 0.5, 0.2, 0.1) == pytest.approx(4.7594, abs=1e-4)
    assert gk.bsm_price(42, 40, 0.5, 0.2, 0.1, kind="put") == pytest.approx(
        0.8086, abs=1e-4
    )


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = gk.bsm_greeks(kind=kind, **BASE)
    h = 1e-4

    def P(**kw):
        a = dict(BASE)
        a.update(kw)
        return gk.bsm_price(kind=kind, **a)

    def G(name, **kw):
        a = dict(BASE)
        a.update(kw)
        return gk.bsm_greeks(kind=kind, **a)[name]

    S, v, T, r = BASE["spot"], BASE["vol"], BASE["expiry"], BASE["rate"]
    assert g["delta"] == pytest.approx(
        (P(spot=S + h) - P(spot=S - h)) / (2 * h), rel=1e-6
    )
    assert g["gamma"] == pytest.approx(
        (P(spot=S + 1e-2) - 2 * P() + P(spot=S - 1e-2)) / 1e-4, rel=1e-4
    )
    assert g["vega"] == pytest.approx((P(vol=v + h) - P(vol=v - h)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(
        -(P(expiry=T + h) - P(expiry=T - h)) / (2 * h), rel=1e-5
    )
    assert g["rho"] == pytest.approx(
        (P(rate=r + h) - P(rate=r - h)) / (2 * h), rel=1e-6
    )
    assert g["vanna"] == pytest.approx(
        (G("delta", vol=v + h) - G("delta", vol=v - h)) / (2 * h), rel=1e-5
    )
    assert g["volga"] == pytest.approx(
        (G("vega", vol=v + h) - G("vega", vol=v - h)) / (2 * h), rel=1e-5
    )
    assert g["charm"] == pytest.approx(
        -(G("delta", expiry=T + h) - G("delta", expiry=T - h)) / (2 * h), rel=1e-5
    )


def test_expired_and_vectorised():
    out = gk.bsm_greeks([110, 90], 100, 0.0, 0.2, kind=["call", "put"])
    np.testing.assert_allclose(out["price"], [10, 10])
    np.testing.assert_allclose(out["delta"], [1, -1])
    np.testing.assert_allclose(out["gamma"], [0, 0])
    with pytest.raises(ValueError):
        gk.bsm_price(100, 100, 1, 0.2, kind="straddle")


def test_implied_vol_roundtrip_and_bounds():
    vols = np.array([0.05, 0.2, 0.8])
    for kind in ("call", "put"):
        px = gk.bsm_price(100, [95, 100, 110], 0.5, vols, 0.02, 0.0, kind)
        iv = gk.implied_vol(px, 100, [95, 100, 110], 0.5, 0.02, 0.0, kind)
        np.testing.assert_allclose(iv, vols, rtol=1e-6)
    assert np.isnan(gk.implied_vol(0.0, 100, 50, 0.5))  # below intrinsic
    assert np.isnan(gk.implied_vol(150.0, 100, 50, 0.5))  # above spot


def test_load_positions_validation():
    with pytest.raises(ValueError, match="type"):
        gk.load_positions([dict(type="swap", quantity=1, spot=1)])
    with pytest.raises(ValueError, match="strike"):
        gk.load_positions([dict(type="call", quantity=1, spot=1, expiry=1, vol=0.2)])
    with pytest.raises(ValueError, match="inconsistent spot"):
        gk.load_positions(
            [
                dict(type="stock", quantity=1, spot=1),
                dict(type="stock", quantity=1, spot=2),
            ]
        )
    df = gk.load_positions([dict(type="Stock", quantity=5, spot=10)])
    assert df.loc[0, "type"] == "stock" and df.loc[0, "underlying"] == "U"


def test_position_and_book_greeks():
    pg = gk.position_greeks(book())
    stock = pg[pg["type"] == "stock"].iloc[0]
    assert stock["delta"] == 300 and stock["gamma"] == 0
    assert stock["delta_1pct"] == pytest.approx(300.0)
    bg = gk.book_greeks(book())
    assert list(bg.index) == ["SPX", "XYZ", "TOTAL"]
    assert bg.loc["TOTAL", "vega_1pt"] == pytest.approx(pg["vega_1pt"].sum())
    assert np.isnan(bg.loc["TOTAL", "delta"])  # not additive across assets
    xyz = pg[pg["underlying"] == "XYZ"].iloc[0]
    assert xyz["beta_delta_1pct"] == pytest.approx(1.5 * xyz["delta_1pct"])
    one = gk.book_greeks(book()[book()["underlying"] == "SPX"], by=None)
    assert one.loc["BOOK", "delta"] == pytest.approx(bg.loc["SPX", "delta"])


def test_dollar_greeks_predict_small_moves():
    b = book()
    bg = gk.book_greeks(b).loc["TOTAL"]
    # +1% market move (beta-scaled): delta + gamma terms ~ full revaluation
    full = gk.revalue(b, 0.01) - gk.revalue(b)
    dg = gk.scenario_ladder(b, [0.01], [0.0]).delta_gamma.iloc[0, 0]
    assert full == pytest.approx(dg, rel=2e-2)
    assert bg["beta_delta_1pct"] == pytest.approx(
        gk.scenario_ladder(b, [0.01], [0.0]).delta.iloc[0, 0]
    )
    # +1 vol point
    full_v = gk.revalue(b, 0.0, 0.01) - gk.revalue(b)
    assert full_v == pytest.approx(bg["vega_1pt"], rel=2e-2)
    # one day
    full_t = gk.revalue(b, 0.0, 0.0, 1 / 365) - gk.revalue(b)
    assert full_t == pytest.approx(bg["theta_1d"], rel=2e-2)


def test_ladder_shapes_and_zero_center():
    lad = gk.scenario_ladder(book(), horizon=0.0)
    assert lad.full.shape == (5, 9)
    assert lad.full.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-9)
    assert lad.taylor.loc[0.0, 0.0] == pytest.approx(0.0, abs=1e-9)
    s = lad.summary()
    assert s["worst_pnl"] <= 0 <= s["best_pnl"]
    # Taylor error grows away from the centre
    err = lad.error.abs()
    assert err.loc[0.0, 0.05] < err.loc[0.0, 0.2]
    assert lad.trust_region(1e-6).loc[0.0, 0.0]


def test_taylor_beats_delta_gamma_with_vol_moves():
    lad = gk.scenario_ladder(book(), [-0.02, 0.02], [-0.02, 0.02])
    e_ty = (lad.taylor - lad.full).abs().to_numpy().max()
    e_dg = (lad.delta_gamma - lad.full).abs().to_numpy().max()
    assert e_ty < e_dg


def test_short_gamma_book_loses_on_big_moves_both_ways():
    short = [
        dict(type="call", strike=100, expiry=0.5, quantity=-1, spot=100, vol=0.2),
        dict(type="put", strike=100, expiry=0.5, quantity=-1, spot=100, vol=0.2),
    ]
    sl = gk.spot_ladder(short, [-0.2, 0.0, 0.2])
    assert sl.loc[-0.2, "full"] < 0 and sl.loc[0.2, "full"] < 0
    assert sl.loc[0.2, "delta"] == pytest.approx(-sl.loc[-0.2, "delta"])
    # theta of a short straddle is positive: a day passing makes money
    lad = gk.scenario_ladder(short, [0.0], [0.0], horizon=1 / 365)
    assert lad.full.iloc[0, 0] > 0


def test_spot_ladder_by_underlying():
    out = gk.spot_ladder(book(), [-0.1, 0.1], by_underlying=True)
    assert list(out.columns) == ["SPX", "XYZ", "total_separately"]
    spx_only = book()[book()["underlying"] == "SPX"]
    assert out.loc[0.1, "SPX"] == pytest.approx(
        gk.revalue(spx_only, 0.1) - gk.revalue(spx_only)
    )


def test_revalue_dict_and_errors():
    b = book()
    a = gk.revalue(b, {"XYZ": 0.1})
    spx = b[b["underlying"] == "SPX"]
    xyz = b[b["underlying"] == "XYZ"]
    assert a == pytest.approx(gk.revalue(spx) + gk.revalue(xyz, {"XYZ": 0.1}))
    with pytest.raises(ValueError, match="unknown"):
        gk.revalue(b, {"NOPE": 0.1})
    with pytest.raises(ValueError):
        gk.scenario_ladder(b, [-1.0], [0.0])


def test_pnl_explain_adds_up():
    b = book()
    ex = gk.pnl_explain(
        b, {"SPX": 103.0, "XYZ": 48.0}, vol_shift={"SPX": 0.01}, dt=2 / 365
    )
    f = ex.to_frame()["pnl"]
    assert f.drop(["actual"]).sum() == pytest.approx(ex.actual)
    assert abs(ex.unexplained) < 0.05 * abs(ex.actual) + 1.0
    assert ex.by_underlying["actual"].sum() == pytest.approx(ex.actual)
    assert ex.terms["theta"] != 0
    # no move -> nothing to explain
    zero = gk.pnl_explain(b)
    assert zero.actual == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="multi-asset"):
        gk.pnl_explain(b, 101.0)


def test_greeks_profile():
    single = [dict(type="call", strike=100, expiry=0.5, quantity=1, spot=100, vol=0.2)]
    prof = gk.greeks_profile(single, n=41)
    assert prof["delta"].is_monotonic_increasing
    assert prof["gamma"].idxmax() == pytest.approx(100, rel=0.1)
    with pytest.raises(ValueError, match="choose"):
        gk.greeks_profile(book())
    assert len(gk.greeks_profile(book(), "XYZ", n=11)) == 11


def test_plots_run():
    b = book()
    lad = gk.scenario_ladder(b)
    for which in ("full", "taylor", "error"):
        assert gk.ladder_heatmap(lad, which) is not None
    with pytest.raises(ValueError):
        gk.ladder_heatmap(lad, "bogus")
    gk.spot_ladder_plot(gk.spot_ladder(b))
    gk.greeks_profile_plot(gk.greeks_profile(b, "SPX", n=21), title="SPX")
    gk.pnl_explain_plot(gk.pnl_explain(b, {"SPX": 97.0}))
    fig = gk.greeks_dashboard(b, lad)
    assert len(fig.axes) >= 4
