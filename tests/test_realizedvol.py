"""Tests for riskplot.charts.realizedvol (realized measures, jump tests, HAR)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import realizedvol as RV  # noqa: E402


@pytest.fixture(scope="module")
def clean():
    return RV.simulate_intraday(n_days=600, seed=1)


@pytest.fixture(scope="module")
def jumpy():
    return RV.simulate_intraday(n_days=600, seed=2, jump_rate=0.3, jump_size=0.01)


@pytest.fixture(scope="module")
def clean_measures(clean):
    return RV.daily_measures(RV.intraday_returns(clean["prices"]))


@pytest.fixture(scope="module")
def jumpy_measures(jumpy):
    return RV.daily_measures(RV.intraday_returns(jumpy["prices"]))


def _day(returns, day="2024-03-04"):
    idx = pd.Timestamp(day) + pd.to_timedelta(np.arange(len(returns)) * 5, "min")
    return pd.Series(returns, index=idx)


def test_intraday_returns_drop_overnight():
    idx = pd.DatetimeIndex(
        ["2024-01-02 09:30", "2024-01-02 09:35", "2024-01-03 09:30", "2024-01-03 09:35"]
    )
    p = pd.Series([100.0, 101.0, 200.0, 202.0], index=idx)
    r = RV.intraday_returns(p)
    assert len(r) == 2
    np.testing.assert_allclose(r.to_numpy(), np.log([1.01, 1.01]))
    with pytest.raises(ValueError):
        RV.intraday_returns(pd.Series([1.0, -1.0], index=idx[:2]))
    with pytest.raises(TypeError):
        RV.intraday_returns(pd.Series([1.0, 2.0]))


def test_measures_exact_on_hand_example():
    r = np.array([0.01, -0.02, 0.01, 0.03, -0.01] * 3)
    m = RV.daily_measures(_day(r), min_obs=5).iloc[0]
    n = len(r)
    a = np.abs(r)
    assert m["rv"] == pytest.approx(np.sum(r**2))
    assert m["bv"] == pytest.approx(np.pi / 2 * n / (n - 1) * np.sum(a[1:] * a[:-1]))
    assert m["rq"] == pytest.approx(n / 3 * np.sum(r**4))
    assert m["rs_pos"] + m["rs_neg"] == pytest.approx(m["rv"])
    assert m["signed_jump"] == pytest.approx(m["rs_pos"] - m["rs_neg"])
    assert m["c"] + m["j"] == pytest.approx(m["rv"])


def test_min_obs_drops_short_days():
    r = pd.concat([_day(np.full(20, 0.001)), _day(np.full(5, 0.001), "2024-03-05")])
    m = RV.daily_measures(r, min_obs=10)
    assert len(m) == 1


def test_estimators_unbiased_for_integrated_variance(clean, clean_measures):
    m, iv = clean_measures, clean["iv"].to_numpy()
    for col in ("rv", "bv", "medrv"):
        assert np.mean(m[col] / iv) == pytest.approx(1.0, abs=0.03)
    # quarticities estimate integrated quarticity = iv^2 with constant intraday vol
    assert np.mean(m["tq"] / iv**2) == pytest.approx(1.0, abs=0.06)
    assert np.mean(m["rq"] / iv**2) == pytest.approx(1.0, abs=0.06)


def test_bns_statistic_is_standard_normal_without_jumps(clean_measures):
    z = clean_measures["z"]
    assert abs(z.mean()) < 0.15
    assert 0.85 < z.std() < 1.15
    # size at 5%: within a wide binomial band
    assert (clean_measures["p_value"] < 0.05).mean() < 0.09
    assert clean_measures["j"].sum() <= clean_measures["rv"].sum() * 0.01


def test_bv_is_robust_rv_is_not(jumpy, jumpy_measures):
    m, iv, jv = jumpy_measures, jumpy["iv"].to_numpy(), jumpy["jv"].to_numpy()
    # RV ~ IV + sum of squared jumps, BV ~ IV
    assert np.mean(m["rv"] - iv - jv) / iv.mean() == pytest.approx(0.0, abs=0.04)
    assert np.mean(m["bv"]) / iv.mean() == pytest.approx(1.0, abs=0.08)
    assert np.mean(m["medrv"]) / iv.mean() == pytest.approx(1.0, abs=0.08)


def test_jump_test_power_and_size(jumpy, jumpy_measures):
    truth = jumpy["jv"].to_numpy() > 0
    big = jumpy["jv"].to_numpy() > 4 * jumpy["iv"].to_numpy()
    flags = jumpy_measures["jump"].to_numpy()
    assert flags[big].mean() > 0.9
    assert flags[~truth].mean() < 0.01
    s = RV.jump_summary(jumpy_measures)
    lo, hi = s["jump_day_share_ci"]
    assert lo < s["jump_day_share"] < hi
    assert 0.05 < s["jump_variance_share"] < 0.6
    assert s["ann_vol_bv"] < s["ann_vol_rv"]


def test_jump_summary_needs_days():
    with pytest.raises(ValueError):
        RV.jump_summary(pd.DataFrame(columns=["jump", "j", "rv"]))


def test_lee_mykland_finds_large_jumps_only(jumpy, clean):
    lm = RV.intraday_jumps(RV.intraday_returns(jumpy["prices"]))
    true = set(pd.DatetimeIndex(jumpy["jumps"]["time"]))
    flagged = lm.index[lm["jump"]]
    assert len(flagged) > 50
    assert np.mean([t in true for t in flagged]) > 0.97
    lm0 = RV.intraday_jumps(RV.intraday_returns(clean["prices"]), alpha=0.05)
    assert lm0["jump"].sum() <= 3
    with pytest.raises(ValueError):
        RV.intraday_jumps(_day(np.full(20, 0.001)), window=50)


def test_signature_flat_without_noise_and_rising_with_noise():
    s0 = RV.signature(RV.simulate_intraday(n_days=150, seed=3)["prices"])
    vol0 = s0["ann_vol"]
    assert vol0.max() / vol0.min() < 1.12
    noisy = RV.simulate_intraday(n_days=150, seed=3, noise_std=0.001)
    s1 = RV.signature(noisy["prices"], steps=(1, 2, 6, 12))
    iv = noisy["iv"].mean()
    # i.i.d. noise bias at the finest step is ~2 * 78 * w^2 per day
    bias = s1.loc[1, "mean_rv"] - iv
    assert bias == pytest.approx(2 * 78 * 0.001**2, rel=0.35)
    assert s1.loc[1, "mean_rv"] > s1.loc[12, "mean_rv"]


def test_har_recovers_coefficients():
    beta = (2e-6, 0.35, 0.35, 0.2)
    h = RV.simulate_har(4000, beta=beta, seed=4)
    fit = RV.fit_har(h, "har")
    est = fit["params"][["d", "w", "m"]].to_numpy()
    se = fit["se"][["d", "w", "m"]].to_numpy()
    assert np.all(np.abs(est - np.array(beta[1:])) < 3.5 * se)
    assert fit["n"] == 4000 - 22
    assert 0 < fit["r2"] < 1


def test_har_design_alignment():
    h = RV.simulate_har(300, seed=5)
    X, y = RV.har_design(h, "har", horizon=3)
    t = 40
    assert X["w"].iloc[t] == pytest.approx(h["rv"].iloc[t - 4 : t + 1].mean())
    assert X["m"].iloc[t] == pytest.approx(h["rv"].iloc[t - 21 : t + 1].mean())
    assert y.iloc[t] == pytest.approx(h["rv"].iloc[t + 1 : t + 4].mean())
    assert y.iloc[-3:].isna().all()
    for mod in RV.MODELS:
        X, _ = RV.har_design(h, mod)
        assert X.columns[0] == "const"
    Xl, yl = RV.har_design(h, "har_cj", log=True)
    assert yl.iloc[30] == pytest.approx(np.log(h["rv"].iloc[31]))
    with pytest.raises(ValueError):
        RV.har_design(h, "nope")
    with pytest.raises(ValueError):
        RV.har_design(h, "harq", log=True)
    with pytest.raises(ValueError):
        RV.har_design(h, "har", horizon=0)
    with pytest.raises(ValueError):
        RV.simulate_har(100, beta=(1e-6, 0.5, 0.4, 0.2))


def test_backtest_is_point_in_time():
    h = RV.simulate_har(700, seed=6)
    fc = RV.forecast_backtest(h, models=("har",), horizon=5, min_train=200)
    t0 = fc.index[0]
    # changing the future never changes earlier forecasts
    h2 = h.copy()
    cut = h.index.get_loc(t0) + 50
    h2.iloc[cut:, h2.columns.get_loc("rv")] *= 10
    fc2 = RV.forecast_backtest(h2, models=("har",), horizon=5, min_train=200)
    origin_ok = fc.index[fc.index < h.index[cut]]
    np.testing.assert_allclose(fc.loc[origin_ok, "har"], fc2.loc[origin_ok, "har"])
    # first forecast needs min_train targets known at the origin
    assert h.index.get_loc(t0) >= 21 + 200 + 5 - 1


def test_backtest_matches_manual_refit():
    h = RV.simulate_har(500, seed=7)
    fc = RV.forecast_backtest(h, models=("har",), horizon=1, min_train=150)
    X, y = RV.har_design(h, "har", 1)
    t = h.index.get_loc(fc.index[30])
    d = pd.concat([X.iloc[:t], y.iloc[:t]], axis=1).dropna()
    b, *_ = np.linalg.lstsq(d[X.columns].to_numpy(), d["y"].to_numpy(), rcond=None)
    manual = float(X.iloc[t].to_numpy() @ b)
    lo, hi = d["y"].min(), d["y"].max()
    manual = min(max(manual, lo), hi)
    assert fc["har"].iloc[30] == pytest.approx(manual)
    assert fc["realized"].iloc[30] == pytest.approx(h["rv"].iloc[t + 1])


def test_rolling_window_and_refit_every():
    h = RV.simulate_har(600, seed=8)
    a = RV.forecast_backtest(h, models=("har",), min_train=150, window=200)
    b = RV.forecast_backtest(h, models=("har",), min_train=150, refit_every=20)
    assert len(a) and len(b)
    assert not np.allclose(a["har"].to_numpy(), b["har"].to_numpy())
    c = RV.forecast_backtest(h, models=("har",), min_train=150, insanity="mean")
    assert len(c) == len(RV.forecast_backtest(h, models=("har",), min_train=150))
    with pytest.raises(ValueError):
        RV.forecast_backtest(h, insanity="bogus")


def test_log_har_level_forecasts_are_positive(clean_measures):
    fc = RV.forecast_backtest(clean_measures, models=("har", "har_cj"), log=True)
    assert (fc[["har", "har_cj"]] > 0).all().all()


def test_evaluate_forecasts_dm_and_mz():
    rng = np.random.default_rng(9)
    y = np.exp(rng.normal(-9, 0.5, 800))
    idx = pd.bdate_range("2020-01-01", periods=800)
    good = y * np.exp(rng.normal(0, 0.2, 800))
    bad = y * np.exp(rng.normal(0.4, 0.6, 800))
    fc = pd.DataFrame({"good": good, "bad": bad, "realized": y}, index=idx)
    t = RV.evaluate_forecasts(fc, benchmark="good")
    assert t.loc["bad", "dm_qlike"] > 3 and t.loc["bad", "p_qlike"] < 0.01
    assert t.loc["bad", "mse_ratio"] > 1
    assert np.isnan(t.loc["good", "dm_mse"])
    # perfect forecast: MZ a=0 b=1, qlike 0
    fc2 = pd.DataFrame({"perfect": y, "realized": y}, index=idx)
    t2 = RV.evaluate_forecasts(fc2)
    assert t2.loc["perfect", "qlike"] == pytest.approx(0.0, abs=1e-12)
    assert t2.loc["perfect", "mz_b"] == pytest.approx(1.0)


def test_har_beats_naive_when_rv_is_noisy():
    # 13 bars/day: RV carries real measurement error, which HAR averages out
    # (with near-exact 78-bar RV of an AR(1) log-vol, yesterday's RV is hard
    # to beat in levels)
    s = RV.simulate_intraday(n_days=600, bars=13, seed=1)
    m = RV.daily_measures(RV.intraday_returns(s["prices"]), min_obs=5)
    fc = RV.forecast_backtest(m, models=("har",), min_train=200)
    fc["naive"] = m["rv"].reindex(fc.index)  # today's RV for tomorrow
    t = RV.evaluate_forecasts(fc[["naive", "har", "realized"]], benchmark="naive")
    assert t.loc["har", "qlike"] < t.loc["naive", "qlike"]
    assert t.loc["har", "mse_ratio"] < 1
    assert t.loc["har", "dm_qlike"] < 0


def test_plots_and_dashboard(jumpy, jumpy_measures):
    ax = RV.measures_plot(jumpy_measures)
    assert len(ax.lines) == 2
    RV.signature_plot(RV.signature(jumpy["prices"], steps=(1, 3, 6)))
    fc = RV.forecast_backtest(jumpy_measures, min_train=200)
    RV.forecast_plot(fc)
    RV.loss_plot(RV.evaluate_forecasts(fc))
    fig = RV.realizedvol_dashboard(jumpy["prices"], min_train=200)
    assert len(fig.axes) == 6
    plt.close("all")
