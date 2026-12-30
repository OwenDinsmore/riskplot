"""Tests for riskplot.charts.shortrate (Vasicek / CIR / Hull-White)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts import shortrate as sr
from riskplot.charts.shortrate import HullWhite, ShortRateFit

DT = 1 / 12


def _true(model, r0, **params):
    return ShortRateFit(model, params, {}, 0.0, 1, DT, r0)


VAS = dict(kappa=0.5, theta=0.04, sigma=0.01)
CIR = dict(kappa=0.5, theta=0.04, sigma=0.05)


def _path(model, params, n=1200, r0=0.03, seed=0, dt=DT):
    f = _true(model, r0, **params)
    _, p = sr.simulate_paths(f, n * dt, n, 1, seed=seed)
    return p[0]


@pytest.fixture(scope="module")
def vas_series():
    x = _path("vasicek", VAS, seed=1)
    idx = pd.date_range("1920-01-31", periods=len(x), freq="ME")
    return pd.Series(x, index=idx)


@pytest.fixture(scope="module")
def cir_path():
    return _path("cir", CIR, seed=2)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


class TestFitting:
    def test_vasicek_recovers_parameters(self, vas_series):
        fit = sr.fit_vasicek(vas_series)
        assert fit.dt == pytest.approx(DT, rel=2e-3)  # inferred from month ends
        for k, v in VAS.items():
            assert abs(fit.params[k] - v) < 3.5 * fit.se[k], k
            lo, hi = fit.ci[k]
            assert lo < fit.params[k] < hi
        assert fit.half_life == pytest.approx(math.log(2) / fit.params["kappa"])
        assert fit.feller is None

    def test_vasicek_kappa_ci_coverage(self):
        # Wald CIs from the delta method should cover roughly 95% of the time.
        hits = {k: 0 for k in VAS}
        reps = 150
        for s in range(reps):
            fit = sr.fit_vasicek(_path("vasicek", VAS, n=1200, seed=100 + s), DT)
            for k in VAS:
                lo, hi = fit.ci[k]
                hits[k] += lo <= VAS[k] <= hi
        for k in ("theta", "sigma"):
            assert 0.88 <= hits[k] / reps <= 0.99, (k, hits[k])
        # kappa is biased upward in finite samples; coverage a bit lower.
        assert 0.80 <= hits["kappa"] / reps <= 0.99

    def test_vasicek_matches_ar1_loglik(self, vas_series):
        x = vas_series.to_numpy()
        fit = sr.fit_vasicek(x, DT)
        k, th, sg = (fit.params[n] for n in ("kappa", "theta", "sigma"))
        e = math.exp(-k * DT)
        sd = sg * math.sqrt((1 - e * e) / (2 * k))
        mean = th + (x[:-1] - th) * e
        from scipy import stats

        ll = stats.norm.logpdf(x[1:], mean, sd).sum()
        assert fit.loglik == pytest.approx(ll, rel=1e-9)

    def test_vasicek_no_mean_reversion_raises(self):
        rw = np.cumsum(np.random.default_rng(3).normal(0, 0.001, 400)) + 0.03
        rw = rw + np.linspace(0, 0.05, 400)  # explosive trend -> b >= 1
        with pytest.raises(ValueError, match="mean reversion"):
            sr.fit_vasicek(rw, DT)

    def test_cir_recovers_parameters_and_feller(self, cir_path):
        fit = sr.fit_cir(cir_path, DT)
        for k, v in CIR.items():
            assert abs(fit.params[k] - v) < 3.5 * fit.se[k], k
        assert fit.feller is True
        assert fit.feller_ratio == pytest.approx(
            2 * fit.params["kappa"] * fit.params["theta"] / fit.params["sigma"] ** 2
        )

    def test_cir_feller_violation_detected(self):
        params = dict(kappa=0.3, theta=0.02, sigma=0.15)  # ratio 0.53
        x = np.maximum(_path("cir", params, n=2400, r0=0.02, seed=4), 1e-8)
        fit = sr.fit_cir(x, DT)
        assert fit.feller is False
        assert fit.feller_ratio < 1

    def test_cir_requires_positive_rates(self, vas_series):
        x = vas_series.to_numpy().copy()
        x[5] = -0.001
        with pytest.raises(ValueError, match="positive"):
            sr.fit_cir(x, DT)
        fit = sr.fit_cir(x, DT, floor=1e-4)
        assert fit.n == len(x) - 1

    def test_random_walk(self):
        rng = np.random.default_rng(5)
        x = 0.03 + np.cumsum(rng.normal(0.0001, 0.002, 2000))
        fit = sr.fit_random_walk(x, DT)
        assert fit.params["sigma"] == pytest.approx(0.002 / math.sqrt(DT), rel=0.05)
        assert fit.half_life == math.inf
        assert fit.k == 2

    def test_compare_models_picks_truth(self, vas_series, cir_path):
        t_cir = sr.compare_models(cir_path, DT)
        assert t_cir.index[0] == "cir"
        assert t_cir["aic_weight"].sum() == pytest.approx(1.0)
        # Gaussian data with rates crossing zero: CIR can't be fitted.
        x = _path("vasicek", dict(kappa=1.0, theta=0.0, sigma=0.01), seed=6)
        t = sr.compare_models(x, DT)
        assert t.index[0] == "vasicek"
        assert "positive" in t.loc["cir", "error"]
        assert np.isnan(t.loc["cir", "aic"])

    def test_input_validation(self):
        with pytest.raises(ValueError, match="dt is required"):
            sr.fit_vasicek(np.linspace(0.01, 0.02, 50))
        with pytest.raises(ValueError, match="at least 10"):
            sr.fit_vasicek(pd.Series([0.01, 0.02]), DT)


class TestPricing:
    def test_vasicek_price_matches_monte_carlo(self):
        f = _true("vasicek", 0.02, **VAS)
        T, steps = 5.0, 500
        t, paths = sr.simulate_paths(f, T, steps, 20000, seed=7)
        integral = (
            np.trapezoid(paths, t, axis=1)
            if hasattr(np, "trapezoid")
            else (np.trapz(paths, t, axis=1))
        )
        mc = np.exp(-integral)
        price = sr.zero_coupon_price(f, T)[0]
        assert price == pytest.approx(mc.mean(), abs=4 * mc.std() / math.sqrt(len(mc)))

    def test_cir_price_matches_monte_carlo(self):
        f = _true("cir", 0.03, **CIR)
        T, steps = 5.0, 500
        t, paths = sr.simulate_paths(f, T, steps, 20000, seed=8)
        dtm = np.diff(t)
        integral = ((paths[:, 1:] + paths[:, :-1]) / 2 * dtm).sum(axis=1)
        mc = np.exp(-integral)
        price = sr.zero_coupon_price(f, T)[0]
        assert price == pytest.approx(mc.mean(), abs=4 * mc.std() / math.sqrt(len(mc)))

    @pytest.mark.parametrize("model,params", [("vasicek", VAS), ("cir", CIR)])
    def test_curve_limits(self, model, params):
        f = _true(model, 0.02, **params)
        y = sr.yield_curve(f, [1e-6, 1.0, 200.0])
        assert y.iloc[0] == pytest.approx(0.02, abs=1e-6)  # y(0) = r0
        assert sr.zero_coupon_price(f, 0.0)[0] == pytest.approx(1.0)
        k, th, sg = params["kappa"], params["theta"], params["sigma"]
        if model == "vasicek":
            y_inf = th - sg**2 / (2 * k**2)
        else:
            h = math.sqrt(k * k + 2 * sg * sg)
            y_inf = 2 * k * th / (k + h)
        assert y.iloc[-1] == pytest.approx(y_inf, abs=2e-4)

    def test_market_price_of_risk_shifts_curve(self):
        f = _true("vasicek", 0.02, **VAS)
        base = sr.yield_curve(f, [10.0]).iloc[0]
        # lam < 0 slows reversion and lowers theta*: here it raises 10y yields
        # because r0 < theta and theta* = kappa theta / (kappa + lam) rises.
        shifted = sr.yield_curve(f, [10.0], lam=-0.1).iloc[0]
        assert shifted > base
        with pytest.raises(ValueError):
            sr.yield_curve(f, [10.0], lam=-1.0)

    def test_prob_negative_vasicek_vs_simulation(self):
        f = _true("vasicek", 0.005, kappa=0.3, theta=0.01, sigma=0.015)
        exact = sr.prob_negative(f, [1.0, 3.0])
        _, paths = sr.simulate_paths(f, 3.0, 36, 40000, seed=9)
        sim = [(paths[:, 12] < 0).mean(), (paths[:, 36] < 0).mean()]
        assert exact.to_numpy() == pytest.approx(sim, abs=0.01)
        cir = _true("cir", 0.01, **CIR)
        assert sr.prob_negative(cir, [1.0, 5.0]).eq(0).all()
        below = sr.prob_negative(cir, [1.0], level=0.01).iloc[0]
        _, cp = sr.simulate_paths(cir, 1.0, 12, 40000, seed=10)
        assert below == pytest.approx((cp[:, -1] < 0.01).mean(), abs=0.01)

    def test_conditional_moments_match_simulation(self):
        f = _true("cir", 0.01, **CIR)
        m = sr.conditional_moments(f, None, [2.0])
        _, paths = sr.simulate_paths(f, 2.0, 24, 40000, seed=11)
        assert m["mean"].iloc[0] == pytest.approx(paths[:, -1].mean(), rel=0.01)
        assert m["sd"].iloc[0] == pytest.approx(paths[:, -1].std(), rel=0.03)
        assert paths.min() >= 0


class TestHullWhite:
    @pytest.fixture
    def hw(self):
        T = np.array([0.5, 1, 2, 3, 5, 7, 10, 20, 30])
        y = 0.035 + 0.01 * (1 - np.exp(-T / 3)) - 0.004 * T * np.exp(-T / 2)
        return HullWhite(0.1, 0.01, T, y), T, y

    def test_reproduces_initial_curve(self, hw):
        model, T, y = hw
        P = model.zero_price(0.0, T, model.r0)
        assert P == pytest.approx(np.exp(-y * T), rel=1e-12)

    def test_monte_carlo_discount_matches_curve(self, hw):
        model, T, y = hw
        t, paths = model.simulate(5.0, 1000, 20000, seed=12)
        dtm = np.diff(t)
        mc = np.exp(-((paths[:, 1:] + paths[:, :-1]) / 2 * dtm).sum(axis=1))
        target = math.exp(-np.interp(5.0, T, y * T))
        assert mc.mean() == pytest.approx(target, abs=4 * mc.std() / math.sqrt(20000))

    def test_forward_bond_martingale(self, hw):
        # E[D(0,2) P(2,7)] = P(0,7): the t=2 bond formula is consistent.
        model, T, y = hw
        t, paths = model.simulate(2.0, 400, 20000, seed=13)
        dtm = np.diff(t)
        D = np.exp(-((paths[:, 1:] + paths[:, :-1]) / 2 * dtm).sum(axis=1))
        val = D * model.zero_price(2.0, 7.0, paths[:, -1])
        target = model.initial_price(7.0)
        assert val.mean() == pytest.approx(target, abs=4 * val.std() / math.sqrt(20000))

    def test_from_fit_and_validation(self, vas_series):
        fit = sr.fit_vasicek(vas_series)
        hw = HullWhite.from_fit(fit, [1, 5], [0.03, 0.035])
        assert hw.kappa == fit.params["kappa"]
        with pytest.raises(ValueError):
            HullWhite(-0.1, 0.01, [1], [0.03])
        with pytest.raises(ValueError):
            HullWhite.from_fit(sr.fit_random_walk(vas_series), [1], [0.03])


class TestBacktest:
    def test_mean_reversion_beats_random_walk(self):
        x = _path("vasicek", dict(kappa=2.0, theta=0.04, sigma=0.01), n=1500, seed=14)
        bt = sr.forecast_backtest(x, DT, horizon=12, min_train=120, refit_every=3)
        row = bt["table"].loc["vasicek"]
        assert row.rmse_ratio < 0.9
        assert row.dm_t < -2
        assert len(bt["forecasts"]) == 1500 + 1 - 120 - 12 + 1

    def test_point_in_time(self, vas_series):
        x = vas_series.to_numpy()
        a = sr.forecast_backtest(x, DT, horizon=6, min_train=200)["forecasts"]
        y = x.copy()
        y[700:] += 0.05  # change the future only
        b = sr.forecast_backtest(y, DT, horizon=6, min_train=200)["forecasts"]
        k = 700 - 200  # origins 199..699 only see data <= 699
        assert np.allclose(
            a["vasicek_forecast"].to_numpy()[: k + 1],
            b["vasicek_forecast"].to_numpy()[: k + 1],
        )

    def test_random_walk_data_no_false_skill(self):
        rng = np.random.default_rng(15)
        x = 0.03 + np.cumsum(rng.normal(0, 0.002, 600))
        bt = sr.forecast_backtest(x, DT, horizon=6, min_train=120, refit_every=6)
        row = bt["table"].loc["vasicek"]
        assert row.n_fallback >= 0
        assert row.rmse_ratio > 0.9

    def test_cir_model_and_validation(self, cir_path):
        bt = sr.forecast_backtest(
            cir_path[:400],
            DT,
            horizon=3,
            min_train=200,
            refit_every=50,
            models=("vasicek", "cir"),
        )
        assert set(bt["table"].index) == {"vasicek", "cir"}
        with pytest.raises(ValueError):
            sr.forecast_backtest(cir_path[:100], DT, horizon=12, min_train=95)
        with pytest.raises(ValueError):
            sr.forecast_backtest(cir_path, DT, models=("hw",))


class TestFanAndPlots:
    def test_rate_fan(self, vas_series):
        fit = sr.fit_vasicek(vas_series)
        fan = sr.rate_fan(fit, 5.0, 60, 4000, seed=16)
        assert fan.index[0] == 0 and fan.index[-1] == pytest.approx(5.0)
        assert (fan["q0.05"] <= fan["q0.5"]).all() and (
            fan["q0.5"] <= fan["q0.95"]
        ).all()
        assert fan["mean_sim"].iloc[-1] == pytest.approx(
            fan["mean_exact"].iloc[-1], abs=0.001
        )
        assert fan["prob_negative"].iloc[-1] == pytest.approx(
            fan["share_negative_sim"].iloc[-1], abs=0.02
        )

    def test_plots_and_dashboard(self, vas_series):
        fit = sr.fit_vasicek(vas_series)
        fig, ax = sr.rate_fan_plot(vas_series, fit, n_paths=300)
        assert ax.get_title().startswith("vasicek fan")
        fig, ax = sr.model_curve_plot(
            [fit, sr.fit_random_walk(vas_series)],
            market=pd.Series([0.03, 0.035], index=[1.0, 10.0]),
        )
        assert len(ax.lines) == 2  # random walk has no curve
        bt = sr.forecast_backtest(vas_series, horizon=6, min_train=600, refit_every=12)
        fig, ax = sr.forecast_backtest_plot(bt)
        assert len(ax.lines) == 2
        fig = sr.shortrate_dashboard(
            vas_series.clip(lower=1e-4), horizon=6, min_train=900, refit_every=60
        )
        assert len(fig.axes) == 4
