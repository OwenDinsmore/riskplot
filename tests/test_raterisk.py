"""Tests for riskplot.charts.raterisk."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import raterisk as rr  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


CURVE = rr.ZeroCurve(
    [0.25, 1, 2, 5, 10, 30], [0.040, 0.041, 0.039, 0.038, 0.040, 0.043]
)


def book():
    return [
        dict(name="UST2", face=1e6, coupon=0.04, maturity=2.0),
        dict(name="UST10", face=2e6, coupon=0.045, maturity=9.6),
        dict(name="Z30", face=5e5, maturity=30, freq=1),
        dict(name="Deposits", face=-2.5e6, coupon=0.02, maturity=3.3, freq=4),
    ]


# --- curve -----------------------------------------------------------------


def test_curve_interp_flat_ends_and_validation():
    assert CURVE.zero(0.0) == pytest.approx(0.040)
    assert CURVE.zero(50) == pytest.approx(0.043)
    assert CURVE.zero(1.5) == pytest.approx(0.040)
    assert CURVE.discount(2.0) == pytest.approx(np.exp(-0.039 * 2))
    assert CURVE.discount(2.0, shock=100) == pytest.approx(np.exp(-0.049 * 2))
    f = CURVE.forward(1, 2)
    assert f == pytest.approx((0.039 * 2 - 0.041) / 1)
    with pytest.raises(ValueError):
        rr.ZeroCurve([1, 1], [0.01, 0.02])
    with pytest.raises(ValueError):
        rr.ZeroCurve([1, 2], [0.01])
    assert rr.present_value(book(), {1: 0.04}) == pytest.approx(
        rr.present_value(book(), 0.04)
    )


# --- positions / cash flows ------------------------------------------------


def test_cashflow_schedule():
    cf = rr.cashflows([dict(name="b", face=100, coupon=0.06, maturity=1.25)])
    assert np.allclose(cf["time"], [0.25, 0.75, 1.25])
    assert np.allclose(cf["amount"], [3, 3, 103])
    z = rr.cashflows([dict(face=100, maturity=7.0)])
    assert len(z) == 1 and z["amount"].iloc[0] == 100


def test_load_positions_validation():
    with pytest.raises(ValueError, match="maturity"):
        rr.load_positions([dict(face=1)])
    with pytest.raises(ValueError, match="positive"):
        rr.load_positions([dict(face=1, maturity=0)])
    with pytest.raises(ValueError, match="freq"):
        rr.load_positions([dict(face=1, maturity=1, freq=1.5)])
    with pytest.raises(ValueError, match="unique"):
        rr.load_positions([dict(name="a", face=1, maturity=1)] * 2)


def test_flow_table_input_matches_positions():
    cf = rr.cashflows(book())
    assert rr.present_value(cf[["time", "amount", "name"]], CURVE) == pytest.approx(
        rr.present_value(book(), CURVE)
    )
    with pytest.raises(ValueError):
        rr.cashflows(pd.DataFrame({"time": [-1.0], "amount": [1.0]}))


# --- yield analytics -------------------------------------------------------


def test_par_bond_flat_curve():
    # 5% semi-annual bond on a flat curve with the equivalent continuous rate
    y = 0.05
    cont = 2 * np.log1p(y / 2)
    a = rr.bond_analytics([dict(name="p", face=100, coupon=y, maturity=5)], cont)
    row = a.loc["p"]
    assert row["dirty"] == pytest.approx(100, abs=1e-9)
    assert row["ytm"] == pytest.approx(y, abs=1e-10)
    assert row["accrued"] == pytest.approx(0)
    assert row["modified"] == pytest.approx(row["macaulay"] / (1 + y / 2))
    # textbook: 5y 5% par semi-annual modified duration ~4.376
    assert row["modified"] == pytest.approx(4.3760, abs=1e-3)


def test_accrued_and_clean():
    a = rr.bond_analytics(
        [dict(name="b", face=100, coupon=0.06, maturity=1.25)], 0.05
    ).loc["b"]
    # 0.25y to next coupon of a semi-annual bond = half the period accrued
    assert a["accrued"] == pytest.approx(1.5)
    assert a["clean"] == pytest.approx(a["dirty"] - 1.5)


def test_yield_duration_matches_numerical_derivative():
    pos = [dict(name="b", face=100, coupon=0.07, maturity=8.3)]
    a = rr.bond_analytics(pos, 0.05).loc["b"]
    t, amt = rr._bond_flows(rr.load_positions(pos).iloc[0])
    y, h = a["ytm"], 1e-5

    def price(yy):
        return np.sum(amt * (1 + yy / 2) ** (-2 * t))

    p0 = price(y)
    mod = -(price(y + h) - price(y - h)) / (2 * h) / p0
    conv = (price(y + h) + price(y - h) - 2 * p0) / (h * h * p0)
    assert a["modified"] == pytest.approx(mod, rel=1e-6)
    assert a["convexity"] == pytest.approx(conv, rel=1e-4)


# --- sensitivities ---------------------------------------------------------


def test_dv01_matches_bump_and_aggregates():
    s = rr.rate_sensitivities(book(), CURVE)
    pv0 = rr.present_value(book(), CURVE)
    bump = (
        rr.present_value(book(), CURVE, -1) - rr.present_value(book(), CURVE, 1)
    ) / 2
    assert s.loc["total", "pv"] == pytest.approx(pv0)
    assert s.loc["total", "dv01"] == pytest.approx(bump, rel=1e-6)
    assert s.drop(index="total")["dv01"].sum() == pytest.approx(s.loc["total", "dv01"])
    # liabilities have negative DV01
    assert s.loc["Deposits", "dv01"] < 0
    # zero-coupon Fisher-Weil duration equals maturity, convexity maturity^2
    assert s.loc["Z30", "duration"] == pytest.approx(30)
    assert s.loc["Z30", "convexity"] == pytest.approx(900)


def test_hedged_book_has_nan_duration():
    hedged = [
        dict(name="a", face=100, maturity=5),
        dict(name="b", face=-100, maturity=5),
    ]
    s = rr.rate_sensitivities(hedged, 0.03, by_position=False)
    assert np.isnan(s.loc["total", "duration"])
    assert s.loc["total", "dv01"] == pytest.approx(0, abs=1e-12)


def test_key_rate_dv01_sums_to_dv01_and_matches_bump():
    krd = rr.key_rate_dv01(book(), CURVE, by_position=True)
    dv01 = rr.rate_sensitivities(book(), CURVE)["dv01"]
    for name in dv01.index:
        assert krd.loc[name].sum() == pytest.approx(dv01[name], rel=1e-12)
    bumped = rr.key_rate_dv01(book(), CURVE, by_position=True, method="bump")
    np.testing.assert_allclose(bumped.to_numpy(), krd.to_numpy(), rtol=1e-5)
    # a 30y zero has exposure only at the 30y key (beyond last key: flat tent)
    assert krd.loc["Z30"].drop(30.0).abs().max() == pytest.approx(0, abs=1e-9)
    # a 2y bond has no exposure past the 3y key
    assert krd.loc["UST2", [5.0, 7.0, 10.0, 20.0, 30.0]].abs().max() == 0
    with pytest.raises(ValueError):
        rr.key_rate_dv01(book(), CURVE, key_tenors=[1, 1])
    with pytest.raises(ValueError):
        rr.key_rate_dv01(book(), CURVE, method="nope")


def test_tent_partition_of_unity():
    w = rr._tents(np.linspace(0, 40, 200), [0.5, 2, 5, 10, 30])
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    assert (w >= 0).all()


# --- scenarios -------------------------------------------------------------


def test_shock_function_forms():
    t = np.array([0.0, 1.0, 5.0, 40.0])
    np.testing.assert_allclose(rr.shock_function(25)(t), 25)
    np.testing.assert_allclose(rr.shock_function({1: 0, 5: 100})(t), [0, 0, 100, 100])
    np.testing.assert_allclose(rr.shock_function(lambda x: x)(t), t)
    with pytest.raises(TypeError):
        rr.shock_function("up")


def test_irrbb_shapes():
    sc = rr.irrbb_scenarios()
    t = np.array([0.0, 30.0])
    st = rr.shock_function(sc["steepener"])(t)
    fl = rr.shock_function(sc["flattener"])(t)
    assert st[0] == pytest.approx(-0.65 * 300) and st[1] > 0
    assert fl[0] == pytest.approx(0.8 * 300) and fl[1] < 0
    su = rr.shock_function(sc["short_up"])(np.array([0.0, 4.0]))
    assert su[1] == pytest.approx(300 * np.exp(-1))


def test_scenario_pnl_full_and_taylor():
    res = rr.scenario_pnl(book(), CURVE)
    assert len(res) == 6
    assert res["pnl"].is_monotonic_increasing
    assert res.attrs["worst"] == res.index[0]
    pv0 = res.attrs["base_pv"]
    full = rr.present_value(book(), CURVE, rr.irrbb_scenarios()["steepener"]) - pv0
    assert res.loc["steepener", "pnl"] == pytest.approx(full)
    # convexity term always reduces the approximation error
    assert (
        res["second_order_error"].abs() <= res["first_order_error"].abs() + 1e-9
    ).all()
    # first-order parallel P&L = -DV01 * bp
    dv01 = rr.rate_sensitivities(book(), CURVE, by_position=False)["dv01"].iloc[0]
    assert res.loc["parallel_up", "first_order"] == pytest.approx(-200 * dv01)
    with pytest.raises(ValueError):
        rr.scenario_pnl(book(), CURVE, {})


def test_taylor_error_scales_cubically():
    pos = [dict(name="z", face=1e6, maturity=10)]
    small = rr.scenario_pnl(pos, 0.03, {"s": 10})["second_order_error"].iloc[0]
    big = rr.scenario_pnl(pos, 0.03, {"b": 20})["second_order_error"].iloc[0]
    assert big / small == pytest.approx(8, rel=0.02)


def test_price_shift_profile_convex_for_long_book():
    prof = rr.price_shift_profile([dict(face=100, coupon=0.05, maturity=10)], 0.05)
    assert prof.loc[0.0, "pnl"] == pytest.approx(0)
    # long bond: full revaluation above the duration line everywhere
    assert (prof["pnl"] >= prof["first_order"] - 1e-9).all()


# --- PCA / historical VaR --------------------------------------------------


def _history(n=500, seed=0):
    rng = np.random.default_rng(seed)
    tenors = np.array([0.5, 1, 2, 5, 10, 30])
    level = rng.normal(0, 6, n)[:, None] * np.ones(tenors.size)
    slope = rng.normal(0, 3, n)[:, None] * (np.log(tenors) - np.log(tenors).mean())
    noise = rng.normal(0, 0.3, (n, tenors.size))
    dates = pd.bdate_range("2023-01-02", periods=n)
    return pd.DataFrame(level + slope + noise, index=dates, columns=tenors)


def test_curve_pca_recovers_level_and_slope():
    pca = rr.curve_pca(_history())
    assert pca.explained["PC1"] > 0.6
    assert pca.explained.iloc[:2].sum() > 0.98
    lvl = pca.loadings["PC1"]
    assert (lvl > 0).all() and lvl.std() / lvl.mean() < 0.15
    slope = pca.loadings["PC2"]
    assert slope.iloc[-1] > 0 > slope.iloc[0]
    np.testing.assert_allclose((pca.loadings**2).sum(), 1.0)
    assert pca.std["PC1"] == pytest.approx(6 * np.sqrt(6), rel=0.1)
    with pytest.raises(ValueError):
        rr.curve_pca(_history().iloc[:2])


def test_pca_exposure_and_var():
    hist = _history()
    pca = rr.curve_pca(hist)
    exp = rr.pca_exposure(book(), CURVE, pca)
    assert list(exp.index) == ["PC1", "PC2", "PC3"]
    dv01 = rr.rate_sensitivities(book(), CURVE, by_position=False)["dv01"].iloc[0]
    # level move ~ parallel: first order close to -DV01 * sd * mean loading
    approx = -dv01 * pca.std["PC1"] * pca.loadings["PC1"].mean()
    assert exp.loc["PC1", "first_order"] == pytest.approx(approx, rel=0.1)
    hv = rr.historical_var(book(), CURVE, hist, alpha=0.99)
    assert hv["n"] == len(hist)
    assert hv["es"] >= hv["var"] > 0
    assert hv["pnl"].min() == pytest.approx(-hv["pnl"].loc[hv["worst"]] * -1)
    # parallel-only history: P&L equals the parallel revaluation
    flat = pd.DataFrame({1.0: [10.0, -5.0, 3.0], 10.0: [10.0, -5.0, 3.0]})
    hv2 = rr.historical_var(book(), CURVE, flat, alpha=0.5)
    pv0 = rr.present_value(book(), CURVE)
    assert hv2["pnl"].iloc[0] == pytest.approx(
        rr.present_value(book(), CURVE, 10) - pv0
    )
    ten = rr.historical_var(book(), CURVE, flat, horizon_scale=2.0)
    assert ten["pnl"].iloc[1] == pytest.approx(
        rr.present_value(book(), CURVE, -10) - pv0
    )
    with pytest.raises(ValueError):
        rr.historical_var(book(), CURVE, hist, alpha=1.0)


# --- ladder ----------------------------------------------------------------


def test_cashflow_ladder_totals():
    lad = rr.cashflow_ladder(book(), CURVE)
    cf = rr.cashflows(book())
    assert lad["net"].sum() == pytest.approx(cf["amount"].sum())
    assert lad["inflow"].sum() == pytest.approx(cf["amount"].clip(lower=0).sum())
    assert lad["cumulative"].iloc[-1] == pytest.approx(cf["amount"].sum())
    assert lad["pv"].sum() == pytest.approx(rr.present_value(book(), CURVE))
    assert list(lad.index[:3]) == ["0y-3m", "3m-6m", "6m-1y"]
    assert lad.index[-1] == "30y+"
    # the 30y zero sits in the (20, 30] bucket (right-closed)
    assert lad.loc["20y-30y", "inflow"] == pytest.approx(5e5)
    no_pv = rr.cashflow_ladder(book())
    assert "pv" not in no_pv.columns
    with pytest.raises(ValueError):
        rr.cashflow_ladder(book(), buckets=[0, 5])


# --- plots -----------------------------------------------------------------


def test_plots_smoke():
    krd = rr.key_rate_dv01(book(), CURVE, by_position=True)
    fig, ax = rr.krd_plot(krd)
    assert ax.get_xlabel() == "key tenor"
    rr.krd_plot(rr.key_rate_dv01(book(), CURVE))
    rr.scenario_plot(rr.scenario_pnl(book(), CURVE))
    rr.price_shift_plot(rr.price_shift_profile(book(), CURVE))
    rr.cashflow_ladder_plot(rr.cashflow_ladder(book(), CURVE), pv=True)
    rr.pca_loadings_plot(rr.curve_pca(_history()))
    fig = rr.rate_risk_dashboard(book(), CURVE)
    assert len(fig.axes) == 4
