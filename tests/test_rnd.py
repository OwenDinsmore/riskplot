"""Tests for riskplot.charts.rnd (option-implied risk-neutral densities)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import rnd as R  # noqa: E402

S, T, r, q, VOL = 100.0, 0.5, 0.03, 0.01, 0.2
F = S * np.exp((r - q) * T)
D = np.exp(-r * T)
K = np.linspace(60, 150, 46)


@pytest.fixture
def bs_calls():
    return R.black_price(F, K, T, VOL, D)


@pytest.fixture
def mixture_market():
    w, F1, v1, v2 = 0.2, 0.85 * F, 0.45, 0.15
    F2 = (F - w * F1) / (1 - w)
    C = w * R.black_price(F1, K, T, v1, D) + (1 - w) * R.black_price(F2, K, T, v2, D)
    return {"calls": C, "w": w, "F1": F1, "F2": F2, "v1": v1, "v2": v2}


def test_black_price_parity_and_intrinsic():
    c = R.black_price(F, K, T, VOL, D)
    p = R.black_price(F, K, T, VOL, D, call=False)
    np.testing.assert_allclose(c - p, D * (F - K), atol=1e-12)
    np.testing.assert_allclose(
        R.black_price(F, K, T, 0.0, D), D * np.maximum(F - K, 0), atol=1e-14
    )


def test_implied_vol_roundtrip_calls_and_puts(bs_calls):
    np.testing.assert_allclose(R.implied_vol(bs_calls, K, F, T, D), VOL, atol=1e-9)
    puts = R.black_price(F, K, T, VOL, D, call=False)
    np.testing.assert_allclose(
        R.implied_vol(puts, K, F, T, D, call=False), VOL, atol=1e-9
    )
    # below intrinsic -> NaN
    bad = R.implied_vol([D * (F - 80) - 0.5], [80.0], F, T, D)
    assert np.isnan(bad[0])


def test_otm_calls_uses_out_of_the_money_side(bs_calls):
    puts = R.black_price(F, K, T, VOL, D, call=False)
    noisy_calls = bs_calls + np.where(K < F, 5.0, 0.0)  # bad ITM calls ignored
    df = R.otm_calls(K, F, D, calls=noisy_calls, puts=puts)
    np.testing.assert_allclose(df["call"], bs_calls, atol=1e-10)
    assert set(df.loc[df.strike < F, "source"]) == {"put"}
    assert set(df.loc[df.strike >= F, "source"]) == {"call"}
    only_puts = R.otm_calls(K, F, D, puts=puts)
    np.testing.assert_allclose(only_puts["call"], bs_calls, atol=1e-10)


def test_quote_screen_clean_and_flags(bs_calls):
    assert R.quote_screen(K, bs_calls, F, D)["ok"].all()
    bumped = bs_calls.copy()
    bumped[20] += 0.5  # concave kink at K[20]
    scr = R.quote_screen(K, bumped, F, D)
    assert "convexity" in scr.loc[20, "reason"]
    assert scr["ok"].sum() == len(K) - 1
    rising = bs_calls.copy()
    rising[30] = rising[29] + 0.1
    assert R.quote_screen(K, rising, F, D)["monotone"].any()
    above = bs_calls.copy()
    above[0] = D * F + 1
    assert R.quote_screen(K, above, F, D).loc[0, "bounds"]


def test_breeden_litzenberger_matches_lognormal(bs_calls):
    Kd = np.linspace(60, 150, 361)
    Cd = R.black_price(F, Kd, T, VOL, D)
    raw = R.breeden_litzenberger(Kd, Cd, D)
    s = VOL * np.sqrt(T)
    true = stats.lognorm.pdf(raw["strike"], s=s, scale=F * np.exp(-0.5 * s**2))
    np.testing.assert_allclose(raw["density"], true, atol=2e-5)
    assert raw.attrs["negative_points"] == 0
    # survival = -dC/dK / D  matches N(d2) at midpoints
    surv = raw.attrs["survival"]
    d2 = (np.log(F / surv.index.values) - 0.5 * s**2) / s
    np.testing.assert_allclose(surv.values, stats.norm.cdf(d2), atol=1e-4)


def test_breeden_litzenberger_uneven_grid_and_negative_flag():
    Ku = np.sort(np.concatenate([np.linspace(70, 130, 25), [101.3, 97.7, 112.2]]))
    Cu = R.black_price(F, Ku, T, VOL, D)
    raw = R.breeden_litzenberger(Ku, Cu, D)
    s = VOL * np.sqrt(T)
    true = stats.lognorm.pdf(raw["strike"], s=s, scale=F * np.exp(-0.5 * s**2))
    np.testing.assert_allclose(raw["density"], true, atol=1.5e-3)
    Cb = Cu.copy()
    Cb[10] += 0.3
    assert R.breeden_litzenberger(Ku, Cb, D).attrs["negative_points"] >= 1
    with pytest.raises(ValueError):
        R.breeden_litzenberger([90, 100], [12, 5], D)


def test_smoothed_density_recovers_black(bs_calls):
    d = R.smoothed_density(K, bs_calls, S, T, r, q)
    x = d["strike"]
    ln = R.lognormal_density(F, T, VOL, grid=x)
    inside = (x >= K.min()) & (x <= K.max())
    assert np.abs(d["density"] - ln["density"])[inside].max() < 1e-5
    # tail masses are the exact lognormal probabilities beyond the quotes
    s = VOL * np.sqrt(T)
    pl = stats.norm.cdf((np.log(K.min() / F) + s * s / 2) / s)
    pr = stats.norm.sf((np.log(K.max() / F) + s * s / 2) / s)
    assert d["tail_mass"][0] == pytest.approx(pl, abs=1e-7)
    assert d["tail_mass"][1] == pytest.approx(pr, abs=1e-7)
    assert np.abs(d["cdf"] - ln["cdf"]).max() < 1e-4
    assert abs(d["martingale_error"]) < 1e-4
    assert d["negative_mass"] < 1e-10
    assert abs(d["mass_raw"] - 1) < 1e-5
    assert d["atm_vol"] == pytest.approx(VOL, abs=1e-6)
    m = R.density_moments(d)
    assert m["mean"] == pytest.approx(F, rel=1e-4)
    assert m["log_std"] == pytest.approx(VOL * np.sqrt(T), rel=1e-3)
    assert abs(m["log_skew"]) < 0.02 and abs(m["log_excess_kurtosis"]) < 0.05
    assert m["implied_vol_of_density"] == pytest.approx(VOL, rel=1e-3)
    # lognormal price skew = (e^{s2}+2) sqrt(e^{s2}-1)
    s2 = VOL**2 * T
    assert m["skew"] == pytest.approx((np.exp(s2) + 2) * np.sqrt(np.exp(s2) - 1), 0.02)
    assert d["mass_in_range"] == pytest.approx(1 - pl - pr, abs=1e-5)
    np.testing.assert_allclose(d["quotes"]["iv_resid"], 0, atol=1e-6)


def test_tails_are_continuous_power_laws(bs_calls):
    d = R.smoothed_density(K, bs_calls, S, T, r, q)
    x, f = d["strike"], d["density"]
    lam_l, lam_r = d["tail_index"]
    assert lam_l > 1 and lam_r > 1
    for edge in (K.min(), K.max()):
        i = int(np.argmin(np.abs(x - edge)))
        assert abs(f[i + 1] - f[i - 1]) < 0.01 * f.max()
    left = x < K.min()
    slope = np.polyfit(np.log(x[left]), np.log(f[left]), 1)[0]
    assert slope == pytest.approx(lam_l - 1, rel=1e-6)
    right = x > K.max()
    slope = np.polyfit(np.log(x[right]), np.log(f[right]), 1)[0]
    assert slope == pytest.approx(-lam_r - 1, rel=1e-6)
    with pytest.warns(UserWarning, match="floored"):
        fl = R.smoothed_density(K, bs_calls, S, T, r, q, min_tail_index=1e4)
    assert fl["tail_index"][1] == 1e4
    assert fl["tail_mass"] == pytest.approx(d["tail_mass"])


def test_smoothed_density_mixture_shape(mixture_market):
    C = mixture_market["calls"]
    d = R.smoothed_density(K, C, S, T, r, q)
    mix_cdf = np.zeros_like(d["strike"])
    for wi, Fi, vi in (
        (mixture_market["w"], mixture_market["F1"], mixture_market["v1"]),
        (1 - mixture_market["w"], mixture_market["F2"], mixture_market["v2"]),
    ):
        s = vi * np.sqrt(T)
        mix_cdf += wi * stats.lognorm.cdf(
            d["strike"], s=s, scale=Fi * np.exp(-s * s / 2)
        )
    inside = (d["strike"] >= K.min()) & (d["strike"] <= K.max())
    assert np.abs(d["cdf"] - mix_cdf)[inside].max() < 0.01
    exact = R.smoothed_density(K, C, S, T, r, q, smoothing=0.0)
    assert np.abs(exact["cdf"] - mix_cdf)[inside].max() < 1e-3
    assert exact["tail_mass"][0] == pytest.approx(
        np.interp(K.min(), d["strike"], mix_cdf), abs=1e-3
    )
    # 3% of mass sits beyond the lowest strike, so the tail shape moves the mean
    assert abs(d["martingale_error"]) < 5e-3
    assert abs(exact["martingale_error"]) < 1e-3
    assert d["negative_mass"] < 1e-6
    assert R.density_moments(d)["log_skew"] < -1  # crash component


def test_smoothed_density_drops_bad_quotes_with_warning(bs_calls):
    C = bs_calls.copy()
    C[5] = D * F + 10  # above upper bound
    with pytest.warns(UserWarning, match="dropped"):
        d = R.smoothed_density(K, C, S, T, r, q)
    assert len(d["quotes"]) == len(K) - 1
    with pytest.raises(ValueError):
        R.smoothed_density(K[:3], bs_calls[:3], S, T, r, q)
    with pytest.raises(ValueError):
        R.smoothed_density(K, bs_calls, S, -1, r, q)


def test_density_moments_truncation_on_steep_skew():
    k = np.log(K / F)
    iv = 0.18 - 0.25 * k + 0.4 * k**2  # equity-style skew
    C = R.black_price(F, K, T, iv, D)
    assert R.quote_screen(K, C, F, D)["ok"].all()
    d = R.smoothed_density(K, C, S, T, r, q)
    assert d["negative_mass"] < 1e-6
    assert abs(d["mass_raw"] - 1) < 1e-4
    full = R.density_moments(d)
    inner = R.density_moments(d, truncate="quoted")
    assert inner["mass"] == pytest.approx(d["mass_in_range"], abs=1e-6)
    assert full["log_skew"] < 0 and inner["log_skew"] < 0
    assert inner["log_std"] < full["log_std"]
    assert R.density_moments(d, truncate=(80, 120))["mass"] < inner["mass"]
    with pytest.raises(ValueError):
        R.density_moments(R.lognormal_density(F, T, VOL), truncate="quoted")
    with pytest.raises(ValueError):
        R.density_moments(d, truncate=(100.0, 100.001))


def test_smoothing_spline_absorbs_noise(bs_calls):
    rng = np.random.default_rng(3)
    iv = VOL + rng.normal(0, 0.003, len(K))
    C = R.black_price(F, K, T, iv, D)
    rough = R.breeden_litzenberger(K, C, D)
    d = R.smoothed_density(K, C, S, T, r, q, smoothing=len(K) * 0.003**2)
    ln = R.lognormal_density(F, T, VOL, grid=d["strike"])
    assert rough.attrs["negative_points"] > 0 or rough["density"].std() > 0
    assert np.abs(d["cdf"] - ln["cdf"]).max() < 0.02
    assert d["negative_mass"] < 1e-3


def test_lognormal_mixture_recovers_parameters(mixture_market):
    mx = R.lognormal_mixture(K, mixture_market["calls"], S, T, r, q)
    assert mx["weight"] == pytest.approx(mixture_market["w"], abs=1e-4)
    assert mx["means"][0] == pytest.approx(mixture_market["F1"], rel=1e-4)
    assert mx["means"][1] == pytest.approx(mixture_market["F2"], rel=1e-4)
    assert mx["vols"][0] == pytest.approx(mixture_market["v1"], rel=1e-4)
    assert mx["vols"][1] == pytest.approx(mixture_market["v2"], rel=1e-4)
    w, (F1, F2) = mx["weight"], mx["means"]
    assert w * F1 + (1 - w) * F2 == pytest.approx(F, rel=1e-12)
    assert mx["rmse_vol"] < 1e-6
    assert R.density_moments(mx)["mass"] == pytest.approx(1, abs=1e-4)


def test_lognormal_mixture_on_black_collapses(bs_calls):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mx = R.lognormal_mixture(K, bs_calls, S, T, r, q)
    assert mx["rmse_vol"] < 1e-4
    assert R.density_moments(mx)["log_std"] == pytest.approx(VOL * np.sqrt(T), 1e-3)
    with pytest.raises(ValueError):
        R.lognormal_mixture(K[:4], bs_calls[:4], S, T, r, q)


def test_bkm_moments_black_and_skewed(mixture_market):
    Kd = np.linspace(5, 400, 4000)
    Fd = S * np.exp(r * T)  # BKM uses zero dividends
    Cd = R.black_price(Fd, Kd, T, VOL, D)
    m = R.bkm_moments(Kd, S, T, r, calls=Cd)
    assert m["vol"] == pytest.approx(VOL, rel=5e-3)
    assert m["mean"] == pytest.approx((r - VOL**2 / 2) * T, abs=5e-4)
    assert abs(m["skew"]) < 0.01
    assert m["kurtosis"] == pytest.approx(3, abs=0.05)
    puts = R.black_price(Fd, Kd, T, VOL, D, call=False)
    m2 = R.bkm_moments(Kd, S, T, r, calls=Cd, puts=puts)
    assert m2["variance"] == pytest.approx(m["variance"], rel=1e-10)
    # skewed market: BKM skew agrees with the density's log skew
    Kf = np.linspace(10, 300, 3000)
    w, F1, v1, v2 = 0.2, 0.85 * Fd, 0.45, 0.15
    F2 = (Fd - w * F1) / (1 - w)
    Cm = w * R.black_price(F1, Kf, T, v1, D) + (1 - w) * R.black_price(F2, Kf, T, v2, D)
    bkm = R.bkm_moments(Kf, S, T, r, calls=Cm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # far wings price ~0
        d = R.smoothed_density(Kf, Cm, S, T, r, 0.0)
    assert bkm["skew"] == pytest.approx(R.density_moments(d)["log_skew"], abs=0.05)
    with pytest.raises(ValueError):
        R.bkm_moments(Kf, S, T, r)


def test_tail_probabilities_black_and_crash(bs_calls, mixture_market):
    d = R.smoothed_density(K, bs_calls, S, T, r, q)
    tp = R.tail_probabilities(d)
    np.testing.assert_allclose(tp["probability"], tp["lognormal"], atol=1e-4)
    s = VOL * np.sqrt(T)
    z = (np.log(80 / F) + s * s / 2) / s
    row = tp.set_index("return").loc[-0.2]
    assert row["probability"] == pytest.approx(stats.norm.cdf(z), abs=1e-4)
    dm = R.smoothed_density(K, mixture_market["calls"], S, T, r, q)
    crash = R.tail_probabilities(dm).set_index("return")
    assert crash.loc[-0.3, "ratio"] > 2
    assert (crash["probability"].between(0, 1)).all()


def test_density_quantiles_match_lognormal(bs_calls):
    d = R.smoothed_density(K, bs_calls, S, T, r, q)
    qs = R.density_quantiles(d, levels=(0.05, 0.5, 0.95))
    s = VOL * np.sqrt(T)
    true = stats.lognorm.ppf([0.05, 0.5, 0.95], s=s, scale=F * np.exp(-s * s / 2))
    np.testing.assert_allclose(qs["price"], true, rtol=1e-4)
    assert qs["return"].iloc[1] == pytest.approx(true[1] / S - 1, abs=1e-4)


def _lognormal_dens(fwd, vol, T_):
    d = R.lognormal_density(fwd, T_, vol)
    d.update({"T": T_, "atm_vol": vol, "spot": fwd})
    return d


def test_pit_evaluation_calibrated_vs_overpriced_vol():
    rng = np.random.default_rng(7)
    n, T_ = 300, 1 / 12
    true_vol = 0.15
    fwds = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    s = true_vol * np.sqrt(T_)
    real = fwds * np.exp(-0.5 * s * s + s * rng.standard_normal(n))
    good = R.pit_evaluation([_lognormal_dens(f, true_vol, T_) for f in fwds], real)
    assert good["berkowitz_pvalue"] > 0.01 and good["ks_pvalue"] > 0.01
    assert good["tail_ci"][0] < 0.05 < good["tail_ci"][1]
    # risk-neutral vol with a 40% variance premium: too few tail hits
    rich = R.pit_evaluation([_lognormal_dens(f, 0.21, T_) for f in fwds], real)
    assert rich["berkowitz_pvalue"] < 1e-3
    assert rich["z_std"] < 0.85
    assert rich["tail_share"] < 0.05
    iid = R.pit_evaluation(
        [_lognormal_dens(f, true_vol, T_) for f in fwds], real, ar=False
    )
    assert iid["z_rho"] == 0.0
    with pytest.raises(ValueError):
        R.pit_evaluation([_lognormal_dens(100, 0.2, T_)] * 3, [100, 101, 99])
    with pytest.raises(ValueError):
        R.pit_evaluation([_lognormal_dens(100, 0.2, T_)] * 6, [100] * 5)


def test_pit_berkowitz_size_is_roughly_nominal():
    rng = np.random.default_rng(11)
    T_, vol = 0.25, 0.2
    dens = [_lognormal_dens(100.0, vol, T_)] * 120
    s = vol * np.sqrt(T_)
    rej = 0
    reps = 60
    for _ in range(reps):
        real = 100 * np.exp(-0.5 * s * s + s * rng.standard_normal(120))
        rej += R.pit_evaluation(dens, real)["berkowitz_pvalue"] < 0.05
    assert rej / reps < 0.15


def test_plots_and_dashboard(bs_calls, mixture_market):
    C = mixture_market["calls"]
    d = R.smoothed_density(K, C, S, T, r, q)
    mx = R.lognormal_mixture(K, C, S, T, r, q)
    raw = R.breeden_litzenberger(K, C, D)
    for ax in (
        R.smile_plot(d),
        R.density_plot(d, mx, raw),
        R.tail_plot(d),
    ):
        assert ax.has_data()
    rng = np.random.default_rng(0)
    real = 100 * np.exp(0.1 * rng.standard_normal(30))
    pit = R.pit_evaluation([_lognormal_dens(100, 0.2, 0.25)] * 30, real)
    assert R.pit_plot(pit).patches
    fig = R.rnd_dashboard(K, C, S, T, r, q)
    assert len(fig.axes) == 4
    fig2 = R.rnd_dashboard(K, C, S, T, r, q, mixture=False, pit=pit)
    assert len(fig2.axes) == 4
    plt.close("all")
