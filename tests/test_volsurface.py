"""Tests for riskplot.charts.volsurface."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import volsurface as vs  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _ssvi_slice(T, rho=-0.6, eta=1.0, gamma=0.5, base=0.04):
    """Raw-SVI form of an arbitrage-free SSVI slice (Gatheral-Jacquier)."""
    theta = base * T + 0.002
    phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
    return vs.SVISlice(
        a=theta / 2 * (1 - rho**2),
        b=theta * phi / 2,
        rho=rho,
        m=-rho / phi,
        sigma=np.sqrt(1 - rho**2) / phi,
        T=T,
    )


def _quotes(expiries=(0.1, 0.25, 0.5, 1.0, 2.0), n=15, noise=0.0, seed=0, F=100.0):
    rng = np.random.default_rng(seed)
    rows = []
    for T in expiries:
        s = _ssvi_slice(T)
        sd = np.sqrt(s.total_variance(0.0))
        k = np.linspace(-2.5 * sd, 1.5 * sd, n)
        iv = s.implied_vol(k) + rng.normal(0, noise, n)
        for kk, v in zip(k, iv):
            rows.append({"T": T, "strike": F * np.exp(kk), "forward": F, "iv": v})
    return pd.DataFrame(rows)


# --- Black / implied vol ---------------------------------------------------


def test_black_matches_bsm_and_put_call_parity():
    S, K, T, r, q, v = 100.0, 95.0, 0.75, 0.03, 0.01, 0.3
    F, df = S * np.exp((r - q) * T), np.exp(-r * T)
    c = vs.black_price(F, K, T, v, df, "call")
    p = vs.black_price(F, K, T, v, df, "put")
    d1 = (np.log(S / K) + (r - q + v * v / 2) * T) / (v * np.sqrt(T))
    d2 = d1 - v * np.sqrt(T)
    bsm = S * np.exp(-q * T) * stats.norm.cdf(d1) - K * df * stats.norm.cdf(d2)
    assert c == pytest.approx(bsm, rel=1e-12)
    assert c - p == pytest.approx(df * (F - K), abs=1e-10)


def test_black_zero_vol_and_expiry_is_intrinsic():
    assert vs.black_price(100, 90, 0.0, 0.2) == pytest.approx(10.0)
    assert vs.black_price(100, 110, 1.0, 0.0, kind="put") == pytest.approx(10.0)


def test_implied_vol_round_trip_vectorised():
    K = np.array([50, 80, 100, 120, 200.0])
    vols = np.array([0.6, 0.3, 0.2, 0.25, 0.9])
    for kind in ("call", "put"):
        px = vs.black_price(100.0, K, 0.5, vols, 0.98, kind)
        iv = vs.implied_vol(px, 100.0, K, 0.5, 0.98, kind)
        np.testing.assert_allclose(iv, vols, atol=1e-8)


def test_implied_vol_mixed_kinds():
    kinds = np.array(["call", "put", "C", "p"])
    px = vs.black_price(100.0, 100.0, 1.0, 0.2, 1.0, kinds)
    np.testing.assert_allclose(
        vs.implied_vol(px, 100.0, 100.0, 1.0, 1.0, kinds), 0.2, atol=1e-8
    )


def test_implied_vol_nan_outside_bounds():
    # below intrinsic, above forward, zero expiry
    iv = vs.implied_vol([9.0, 101.0, 5.0], 100.0, [90.0, 90.0, 100.0], [1, 1, 0])
    assert np.isnan(iv).all()


def test_black_validation():
    with pytest.raises(ValueError):
        vs.black_price(-1, 100, 1, 0.2)
    with pytest.raises(ValueError):
        vs.black_price(100, 100, 1, 0.2, kind="straddle")


# --- SVI slice -------------------------------------------------------------


def test_fit_svi_recovers_exact_parameters():
    true = vs.SVISlice(0.02, 0.15, -0.4, 0.05, 0.2, T=0.5)
    k = np.linspace(-0.6, 0.4, 25)
    fit = vs.fit_svi(k, true.implied_vol(k), 0.5)
    for name, val in true.params.items():
        assert fit.params[name] == pytest.approx(val, abs=1e-5)
    assert fit.rmse_vol < 1e-8
    assert fit.n_quotes == 25


def test_fit_svi_noisy_fit_is_close_and_respects_constraints():
    true = _ssvi_slice(0.5)
    rng = np.random.default_rng(3)
    k = np.linspace(-0.5, 0.3, 30)
    fit = vs.fit_svi(k, true.implied_vol(k) + rng.normal(0, 0.002, 30), 0.5)
    assert fit.rmse_vol < 0.003
    assert np.max(np.abs(fit.implied_vol(k) - true.implied_vol(k))) < 0.003
    assert fit.b >= 0 and abs(fit.rho) <= 1
    assert fit.b * (1 + abs(fit.rho)) <= 4 + 1e-8
    assert fit.min_variance >= -1e-10


def test_fit_svi_constrained_when_data_violates_wings():
    # a V-shape steeper than the wing bound forces the constrained branch
    k = np.linspace(-1, 1, 21)
    w = 0.01 + 6 * np.abs(k)
    fit = vs.fit_svi(k, np.sqrt(w), 1.0)
    assert fit.b * (1 + abs(fit.rho)) <= 4 + 1e-6
    assert fit.b * (1 + abs(fit.rho)) == pytest.approx(4.0, rel=1e-3)  # binding
    assert fit.min_variance >= -1e-8


def test_fit_svi_weights_and_dropping():
    true = vs.SVISlice(0.02, 0.15, -0.4, 0.05, 0.2, T=0.5)
    k = np.linspace(-0.6, 0.4, 20)
    v = true.implied_vol(k)
    v[3] = np.nan
    v[7] = 5.0  # outlier, zero weight
    wts = np.ones(20)
    wts[7] = 0.0
    fit = vs.fit_svi(k, v, 0.5, weights=wts)
    assert fit.n_quotes == 19
    assert fit.a == pytest.approx(0.02, abs=1e-5)


def test_fit_svi_validation():
    with pytest.raises(ValueError):
        vs.fit_svi([0, 0.1, 0.2], [0.2, 0.2, 0.2], 1.0)
    with pytest.raises(ValueError):
        vs.fit_svi(np.arange(6), np.full(6, 0.2), 0.0)
    with pytest.raises(ValueError):
        vs.fit_svi(np.arange(6), np.full(5, 0.2), 1.0)
    with pytest.raises(ValueError):
        vs.SVISlice(0.0, -0.1, 0.0, 0.0, 0.1)


def test_flat_smile_density_is_lognormal():
    w = 0.04
    s = vs.SVISlice(a=w, b=0.0, rho=0.0, m=0.0, sigma=0.1, T=1.0)
    k = np.linspace(-1, 1, 41)
    np.testing.assert_allclose(s.g(k), 1.0)
    expected = stats.norm.pdf(k, loc=-w / 2, scale=np.sqrt(w))
    np.testing.assert_allclose(s.density(k), expected, rtol=1e-12)
    chk = s.butterfly_check()
    assert not chk["arbitrage"]
    assert chk["density_mass"] == pytest.approx(1.0, abs=1e-8)
    assert chk["forward_ratio"] == pytest.approx(1.0, abs=1e-8)


def test_ssvi_slice_is_butterfly_free_and_reprices_forward():
    s = _ssvi_slice(1.0)
    chk = s.butterfly_check()
    assert not chk["arbitrage"] and chk["min_g"] > 0
    assert chk["density_mass"] == pytest.approx(1.0, abs=1e-6)
    assert chk["forward_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_vogt_parameters_have_butterfly_arbitrage():
    # Axel Vogt's classic arbitrageable raw-SVI slice
    s = vs.SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153, T=1.0)
    chk = s.butterfly_check()
    assert chk["arbitrage"] and chk["min_g"] < 0
    lo, hi = chk["violation_ranges"][0]
    assert lo < chk["k_at_min_g"] < hi
    assert 0.5 < lo < hi < 1.5
    assert (s.density(np.linspace(lo, hi, 5)[1:-1]) < 0).all()


def test_g_matches_numerical_derivatives():
    s = vs.SVISlice(0.03, 0.2, -0.3, 0.1, 0.25, T=0.8)
    k = np.linspace(-0.8, 0.8, 9)
    h = 1e-4
    w = s.total_variance(k)
    w1 = (s.total_variance(k + h) - s.total_variance(k - h)) / (2 * h)
    w2 = (s.total_variance(k + h) - 2 * w + s.total_variance(k - h)) / h**2
    g = (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2
    np.testing.assert_allclose(s.g(k), g, rtol=1e-5)


def test_density_matches_call_price_second_derivative():
    # Breeden-Litzenberger: q(K) = d2C/dK2 with F = 1, df = 1
    s = _ssvi_slice(0.5)
    K = np.exp(np.linspace(-0.3, 0.2, 7))
    h = 1e-3

    def call(x):
        kk = np.log(x)
        return vs.black_price(1.0, x, s.T, s.implied_vol(kk))

    d2c = (call(K + h) - 2 * call(K) + call(K - h)) / h**2
    # density of k is density of K times K
    np.testing.assert_allclose(s.density(np.log(K)), d2c * K, rtol=1e-4)


def test_atm_skew_and_wings():
    s = vs.SVISlice(0.02, 0.15, -0.4, 0.05, 0.2, T=0.5)
    h = 1e-5
    num = (s.implied_vol(h) - s.implied_vol(-h)) / (2 * h)
    assert s.atm_skew == pytest.approx(float(num), rel=1e-6)
    lw, rw = s.wing_slopes
    assert lw == pytest.approx(0.15 * 1.4) and rw == pytest.approx(0.15 * 0.6)


# --- surface ---------------------------------------------------------------


def test_fit_surface_recovers_ssvi_and_has_no_arbitrage():
    q = _quotes()
    surf = vs.fit_surface(q)
    assert list(surf.expiries) == [0.1, 0.25, 0.5, 1.0, 2.0]
    for s in surf.slices:
        true = _ssvi_slice(s.T)
        kk = np.linspace(-0.3, 0.2, 11)
        np.testing.assert_allclose(s.implied_vol(kk), true.implied_vol(kk), atol=1e-5)
    summ = surf.summary
    assert not summ["butterfly_arb"].any()
    assert not summ["calendar_arb_next"].any()
    assert (summ["rmse_vol"] < 1e-5).all()
    assert (summ["atm_skew"] < 0).all()
    assert vs.check_quotes(q).empty


def test_surface_interpolation_in_total_variance():
    surf = vs.fit_surface(_quotes())
    k = np.array([-0.1, 0.0, 0.1])
    s1, s2 = surf.slices[2], surf.slices[3]  # T = 0.5, 1.0
    np.testing.assert_allclose(surf.total_variance(k, 0.5), s1.total_variance(k))
    mid = surf.total_variance(k, 0.75)
    np.testing.assert_allclose(mid, 0.5 * (s1.total_variance(k) + s2.total_variance(k)))
    # before first / after last: constant implied vol in T
    first, last = surf.slices[0], surf.slices[-1]
    np.testing.assert_allclose(surf.implied_vol(k, 0.05), first.implied_vol(k))
    np.testing.assert_allclose(surf.implied_vol(k, 3.0), last.implied_vol(k))
    # broadcasting over a grid
    KK, TT = np.meshgrid(k, [0.2, 0.7, 1.5])
    assert surf.implied_vol(KK, TT).shape == (3, 3)
    assert isinstance(surf.implied_vol(0.0, 0.75), float)


def test_surface_single_slice():
    q = _quotes(expiries=(0.5,))
    surf = vs.fit_surface(q)
    s = surf.slices[0]
    assert surf.total_variance(0.1, 1.0) == pytest.approx(2 * s.total_variance(0.1))
    assert surf.calendar_check().empty


def test_calendar_check_flags_crossing_slices():
    long_ = vs.SVISlice(0.02, 0.1, -0.5, 0.0, 0.2, T=1.0)
    short = vs.SVISlice(0.012, 0.25, -0.5, 0.0, 0.2, T=0.5)  # steeper wings
    surf = vs.VolSurface([long_, short])  # sorted by T on construction
    assert surf.expiries.tolist() == [0.5, 1.0]
    cal = surf.calendar_check()
    assert cal["arbitrage"].iloc[0]
    assert cal["min_dw"].iloc[0] < 0
    assert surf.summary["calendar_arb_next"].iloc[0]


def test_fit_surface_from_prices_with_puts_and_discounting():
    q = _quotes(expiries=(0.25, 1.0))
    q["df"] = np.exp(-0.04 * q["T"])
    q["kind"] = np.where(q["strike"] < q["forward"], "put", "call")
    q["price"] = vs.black_price(
        q["forward"], q["strike"], q["T"], q["iv"], q["df"], q["kind"].to_numpy()
    )
    truth = q.pop("iv")
    surf = vs.fit_surface(q)
    np.testing.assert_allclose(surf.quotes["iv"], truth, atol=1e-8)
    assert (surf.summary["rmse_vol"] < 1e-5).all()


def test_fit_surface_skips_thin_expiries_and_validates():
    q = _quotes(expiries=(0.25, 1.0))
    extra = pd.DataFrame({"T": [3.0] * 3, "strike": [90, 100, 110.0]})
    extra["forward"], extra["iv"] = 100.0, 0.2
    surf = vs.fit_surface(pd.concat([q, extra]))
    assert 3.0 in surf.skipped and len(surf.slices) == 2
    with pytest.raises(ValueError):
        vs.fit_surface(q.drop(columns="forward"))
    with pytest.raises(ValueError):
        vs.fit_surface(q.drop(columns="iv"))
    with pytest.raises(ValueError):
        vs.fit_surface(q, weights="vega")
    with pytest.raises(TypeError):
        vs.fit_surface(q.to_numpy())
    with pytest.raises(ValueError):
        vs.VolSurface([])


def test_fit_surface_weight_column():
    q = _quotes(expiries=(0.5,), noise=0.002, seed=2)
    q["vega"] = vs.black_price(
        100.0, q["strike"], 0.5, q["iv"] + 0.01
    ) - vs.black_price(100.0, q["strike"], 0.5, q["iv"])
    surf = vs.fit_surface(q, weights="vega")
    assert surf.slices[0].rmse_vol < 0.005


# --- model-free quote checks -------------------------------------------------


def test_check_quotes_flags_butterfly_and_calendar():
    q = _quotes(expiries=(0.5, 1.0))
    bumped = q.copy()
    # a vol spike at one strike makes prices locally concave (negative fly)
    i = bumped.index[(bumped["T"] == 0.5)][7]
    bumped.loc[i, "iv"] += 0.08
    res = vs.check_quotes(bumped)
    assert "butterfly" in set(res["type"])
    fly = res[res["type"] == "butterfly"]
    assert any(np.isclose(s[1], bumped.loc[i, "strike"]) for s in fly["strikes"])

    cal = q.copy()
    cal.loc[cal["T"] == 1.0, "iv"] *= 0.6  # long-dated variance below short-dated
    res = vs.check_quotes(cal)
    assert (res["type"] == "calendar").sum() > 0
    assert (res["size"] > 0).all()


def test_check_quotes_flags_slope_beyond_minus_one():
    # call prices from inconsistent quotes: a call spread worth more than K2-K1
    q = pd.DataFrame(
        {
            "T": 1.0,
            "strike": [99.0, 100.0],
            "forward": 100.0,
            "price": [5.0, 3.5],
            "kind": "call",
        }
    )
    res = vs.check_quotes(q)
    assert list(res["type"]) == ["monotonic"]
    assert res["size"].iloc[0] == pytest.approx(0.5, rel=1e-6)


# --- plots -------------------------------------------------------------------


def test_plots_smoke():
    surf = vs.fit_surface(_quotes(noise=0.002))
    vs.smile_plot(surf)
    vs.smile_plot(surf, expiries=[0.5, 1.0], title="two")
    vs.total_variance_plot(surf)
    vs.density_plot(surf)
    vs.term_structure_plot(surf)
    vs.surface_heatmap(surf)
    fig, axes = vs.vol_surface_dashboard(surf)
    assert axes.shape == (2, 2)
    assert "expiries" in fig._suptitle.get_text()


def test_plots_mark_arbitrage():
    vogt = vs.SVISlice(-0.0410, 0.1331, 0.3060, 0.3586, 0.4153, T=1.0)
    early = vs.SVISlice(0.01, 0.3, 0.3, 0.3, 0.4, T=0.5)
    surf = vs.VolSurface([early, vogt])
    _, ax = vs.density_plot(surf)
    assert len(ax.collections) >= 1  # shaded negative-density region
    _, ax = vs.total_variance_plot(surf)
    assert len(ax.collections) >= 1  # red crossing markers
    vs.surface_heatmap(vs.VolSurface([vogt]))
