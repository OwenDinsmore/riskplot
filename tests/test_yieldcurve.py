"""Tests for riskplot.charts.yieldcurve."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts.yieldcurve import (  # noqa: E402
    DIEBOLD_LI_TAU,
    bond_cashflows,
    classify_curve_shape,
    curve_factors,
    curve_history_plot,
    curve_residual_plot,
    factor_history_plot,
    fit_bond_prices,
    fit_yield_curve,
    key_rate_duration_plot,
    key_rate_durations,
    nelson_siegel_forward,
    nelson_siegel_yield,
    parse_tenor,
    svensson_forward,
    svensson_yield,
    yield_curve_plot,
)

T = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30.0])
NS = dict(beta0=0.045, beta1=-0.02, beta2=0.015, tau=2.0)
SV = dict(beta0=0.05, beta1=-0.02, beta2=0.03, beta3=-0.025, tau1=1.2, tau2=8.0)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _ns_fit():
    return fit_yield_curve(T, nelson_siegel_yield(T, **NS))


def _sv_fit():
    return fit_yield_curve(T, svensson_yield(T, **SV), model="svensson")


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------


class TestClosedForms:
    def test_ns_limits(self):
        y = nelson_siegel_yield([1e-12, 1e6], **NS)
        assert y[0] == pytest.approx(NS["beta0"] + NS["beta1"], abs=1e-10)
        assert y[1] == pytest.approx(NS["beta0"], abs=1e-6)

    def test_forward_is_derivative_of_yield_times_t(self):
        t = np.linspace(0.1, 30, 200)
        h = 1e-5
        for yfn, ffn, p in (
            (nelson_siegel_yield, nelson_siegel_forward, NS),
            (svensson_yield, svensson_forward, SV),
        ):
            num = (yfn(t + h, **p) * (t + h) - yfn(t - h, **p) * (t - h)) / (2 * h)
            np.testing.assert_allclose(ffn(t, **p), num, atol=1e-9)

    def test_svensson_reduces_to_ns(self):
        y = svensson_yield(T, 0.045, -0.02, 0.015, 0.0, 2.0, 9.0)
        np.testing.assert_allclose(y, nelson_siegel_yield(T, **NS))

    def test_bad_tau(self):
        with pytest.raises(ValueError):
            nelson_siegel_yield(T, 0.04, 0, 0, 0.0)


class TestParseTenor:
    @pytest.mark.parametrize(
        "label,years",
        [
            ("3M", 0.25),
            ("10Y", 10.0),
            ("18m", 1.5),
            ("2w", 14 / 365),
            (5, 5.0),
            ("0.5", 0.5),
        ],
    )
    def test_parse(self, label, years):
        assert parse_tenor(label) == pytest.approx(years)

    @pytest.mark.parametrize("bad", ["abc", "-1Y", 0, True])
    def test_bad(self, bad):
        with pytest.raises((ValueError, TypeError)):
            parse_tenor(bad)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


class TestZeroFit:
    def test_recovers_ns_parameters(self):
        fit = _ns_fit()
        p = fit.params
        assert p["beta0"] == pytest.approx(NS["beta0"], abs=1e-7)
        assert p["beta1"] == pytest.approx(NS["beta1"], abs=1e-7)
        assert p["beta2"] == pytest.approx(NS["beta2"], abs=1e-7)
        assert p["tau1"] == pytest.approx(NS["tau"], rel=1e-5)
        assert fit.rmse_bp < 1e-4
        assert fit.success

    def test_recovers_svensson_parameters(self):
        fit = _sv_fit()
        for k, v in SV.items():
            assert fit.params[k] == pytest.approx(v, rel=1e-5, abs=1e-7), k
        assert fit.params["tau1"] < fit.params["tau2"]

    def test_noisy_fit_residual_scale(self):
        rng = np.random.default_rng(0)
        t = np.linspace(0.25, 30, 40)
        y = nelson_siegel_yield(t, **NS) + rng.normal(0, 5e-4, t.size)  # 5bp
        fit = fit_yield_curve(t, y)
        assert 3 < fit.rmse_bp < 6
        np.testing.assert_allclose(fit.residuals_bp.to_numpy(), (y - fit.fitted) * 1e4)
        assert fit.params["beta0"] == pytest.approx(NS["beta0"], abs=2e-3)

    def test_periodic_compounding_roundtrip(self):
        yc = nelson_siegel_yield(T, **NS)
        y_semi = 2 * np.expm1(yc / 2)
        fit = fit_yield_curve(T, y_semi, compounding="semiannual")
        assert fit.params["tau1"] == pytest.approx(2.0, rel=1e-5)
        np.testing.assert_allclose(fit.fitted, y_semi, atol=1e-10)
        np.testing.assert_allclose(fit.zero_rate(T, compounding=2), y_semi, atol=1e-10)

    def test_series_with_tenor_labels_and_nan(self):
        labels = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
        y = pd.Series(nelson_siegel_yield(T, **NS), index=labels)
        y["15Y"] = np.nan
        fit = fit_yield_curve(yields=y)
        assert len(fit.maturities) == 10
        assert "15Y" not in fit.labels
        assert fit.to_frame().index.tolist() == fit.labels

    def test_unsorted_input_sorted(self):
        idx = np.random.default_rng(1).permutation(T.size)
        fit = fit_yield_curve(T[idx], nelson_siegel_yield(T, **NS)[idx])
        assert np.all(np.diff(fit.maturities) > 0)
        assert fit.rmse_bp < 1e-4

    def test_fixed_tau_is_linear_ls(self):
        y = nelson_siegel_yield(T, **NS)
        fit = fit_yield_curve(T, y, tau=DIEBOLD_LI_TAU)
        assert fit.params["tau1"] == DIEBOLD_LI_TAU
        X = np.column_stack(
            [
                np.ones_like(T),
                nelson_siegel_yield(T, 0, 1, 0, DIEBOLD_LI_TAU),
                nelson_siegel_yield(T, 0, 0, 1, DIEBOLD_LI_TAU),
            ]
        )
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        np.testing.assert_allclose(fit.betas, beta, atol=1e-12)

    def test_weights_pull_fit(self):
        y = nelson_siegel_yield(T, **NS).copy()
        y[-1] += 0.003  # 30bp outlier at 30y
        w = np.ones_like(y)
        w[-1] = 0.0
        fit = fit_yield_curve(T, y, weights=w, tau=2.0)
        assert abs(fit.residuals_bp.iloc[-1]) == pytest.approx(30, abs=0.01)
        assert np.max(np.abs(fit.residuals_bp.iloc[:-1])) < 1e-6

    def test_discount_and_forwards_consistent(self):
        fit = _sv_fit()
        t = np.array([1.0, 2.0, 5.0])
        np.testing.assert_allclose(fit.discount(t), np.exp(-fit.zero_rate(t) * t))
        f12 = fit.forward_rate(1.0, 2.0)[0]
        assert np.exp(-f12) == pytest.approx(
            fit.discount(2.0)[0] / fit.discount(1.0)[0]
        )
        with pytest.raises(ValueError):
            fit.forward_rate(2.0, 1.0)

    def test_factors(self):
        f = _ns_fit().factors()
        assert f["level"] == pytest.approx(0.045, abs=1e-7)
        assert f["slope"] == pytest.approx(0.02, abs=1e-7)
        assert f["short_rate"] == pytest.approx(0.025, abs=1e-7)

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(model="cubic"),
            dict(kind="price"),
            dict(tau_bounds=(1.0, 0.5)),
            dict(tau=(1.0, 2.0)),
        ],
    )
    def test_bad_args(self, kwargs):
        with pytest.raises(ValueError):
            fit_yield_curve(T, nelson_siegel_yield(T, **NS), **kwargs)

    def test_too_few_points(self):
        with pytest.raises(ValueError, match="at least"):
            fit_yield_curve([1, 2, 5], [0.03, 0.035, 0.04])
        with pytest.raises(ValueError):
            fit_yield_curve(T[:4], np.full(4, 0.03), weights=[1, 1, -1, 1])
        with pytest.raises(ValueError):
            fit_yield_curve(T, np.full(T.size - 1, 0.03))


class TestParAndPriceFits:
    def test_par_fit_recovers_ns(self):
        par = _ns_fit().par_yield(T)
        fit = fit_yield_curve(T, par, kind="par")
        assert fit.params["tau1"] == pytest.approx(2.0, rel=1e-5)
        assert fit.params["beta0"] == pytest.approx(0.045, abs=1e-7)
        assert fit.rmse_bp < 1e-4

    def test_par_fit_recovers_svensson(self):
        par = _sv_fit().par_yield(T)
        fit = fit_yield_curve(T, par, kind="par", model="svensson")
        for k, v in SV.items():
            assert fit.params[k] == pytest.approx(v, rel=1e-4, abs=1e-6), k

    def test_par_yield_prices_at_par(self):
        fit = _sv_fit()
        for mat in (1.0, 2.5, 10.0, 30.0):
            c = fit.par_yield(mat, frequency=2)[0]
            times, amounts = bond_cashflows(mat, c, frequency=2)
            assert np.sum(amounts * fit.discount(times)) == pytest.approx(100.0)

    def test_price_fit_recovers_curve(self):
        truth = _sv_fit()
        specs = [
            (0.5, 0.0),
            (1, 0.03),
            (2, 0.035),
            (3, 0.04),
            (5, 0.04),
            (7, 0.045),
            (10, 0.045),
            (15, 0.05),
            (20, 0.05),
            (30, 0.05),
        ]
        bonds = [bond_cashflows(m, c) for m, c in specs]
        prices = [np.sum(a * truth.discount(t)) for t, a in bonds]
        fit = fit_bond_prices(
            bonds, prices, model="svensson", labels=[f"B{i}" for i in range(10)]
        )
        assert fit.kind == "price"
        assert fit.rmse_bp < 1e-4
        np.testing.assert_allclose(fit.zero_rate(T), truth.zero_rate(T), atol=1e-8)
        np.testing.assert_allclose(fit.fitted, fit.observed, rtol=1e-9)

    def test_price_residuals_are_ytm_bp(self):
        truth = _ns_fit()
        bonds = [bond_cashflows(m, 0.04) for m in (1, 2, 3, 5, 7, 10, 20, 30)]
        prices = np.array([np.sum(a * truth.discount(t)) for t, a in bonds])
        times, amounts = bonds[3]
        dur = np.sum(times * amounts * truth.discount(times)) / prices[3]
        prices[3] *= 1 - dur * 1e-3  # ~ +10bp on the 5y yield
        fit = fit_bond_prices(bonds, prices, tau=2.0)
        r = fit.residuals_bp
        assert r.idxmax() == 5.0
        assert 5 < r.loc[5.0] < 11

    def test_price_input_validation(self):
        bonds = [bond_cashflows(m, 0.04) for m in (1, 2, 5, 10, 30)]
        with pytest.raises(ValueError):
            fit_bond_prices(bonds, [100, 100, 100])
        with pytest.raises(ValueError):
            fit_bond_prices(bonds, [100, 100, -1, 100, 100])
        with pytest.raises(ValueError):
            fit_bond_prices([([0, 1], [1, 101])] * 5, [100] * 5)


# ---------------------------------------------------------------------------
# Shape and factors
# ---------------------------------------------------------------------------


class TestShape:
    t = np.linspace(0.25, 30, 100)

    def test_normal_inverted_flat(self):
        assert (
            classify_curve_shape(
                self.t, nelson_siegel_yield(self.t, 0.05, -0.02, 0, 2)
            )["shape"]
            == "normal"
        )
        assert (
            classify_curve_shape(self.t, nelson_siegel_yield(self.t, 0.03, 0.02, 0, 2))[
                "shape"
            ]
            == "inverted"
        )
        assert (
            classify_curve_shape(self.t, np.full(self.t.size, 0.04) + 1e-5 * self.t)[
                "shape"
            ]
            == "flat"
        )

    def test_humped_and_trough(self):
        hump = classify_curve_shape(
            self.t, nelson_siegel_yield(self.t, 0.04, -0.005, 0.05, 1.5)
        )
        assert hump["shape"] == "humped"
        assert 0.25 < hump["peak_maturity"] < 30
        trough = classify_curve_shape(
            self.t, nelson_siegel_yield(self.t, 0.04, 0.005, -0.05, 1.5)
        )
        assert trough["shape"] == "trough"

    def test_tolerance(self):
        y = nelson_siegel_yield(self.t, 0.04, -0.001, 0.0, 2)  # ~10bp total rise
        assert classify_curve_shape(self.t, y, tolerance_bp=20)["shape"] == "flat"
        assert classify_curve_shape(self.t, y, tolerance_bp=1)["shape"] == "normal"

    def test_fit_shape(self):
        assert _ns_fit().shape()["shape"] == "normal"
        assert _ns_fit().summary()["shape"] == "normal"

    def test_needs_two_points(self):
        with pytest.raises(ValueError):
            classify_curve_shape([1.0], [0.03])


def _panel(n=24, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-31", periods=n, freq="ME")
    level = 0.03 + np.cumsum(rng.normal(0, 0.001, n))
    slope = np.linspace(0.02, -0.01, n)  # curve inverts over time
    curv = 0.005 + rng.normal(0, 0.002, n)
    cols = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
    t = np.array([parse_tenor(c) for c in cols])
    rows = [
        nelson_siegel_yield(t, b0, -s, c, DIEBOLD_LI_TAU)
        for b0, s, c in zip(level, slope, curv)
    ]
    return pd.DataFrame(rows, index=dates, columns=cols), level, slope, curv


class TestCurveFactors:
    def test_recovers_dl_factors(self):
        panel, level, slope, curv = _panel()
        f = curve_factors(panel)
        np.testing.assert_allclose(f["level"], level, atol=1e-10)
        np.testing.assert_allclose(f["slope"], slope, atol=1e-10)
        np.testing.assert_allclose(f["curvature"], curv, atol=1e-10)
        assert (f["rmse_bp"] < 1e-6).all()
        assert f["shape"].iloc[0] == "normal"
        assert f["shape"].iloc[-1] in ("inverted", "trough")

    def test_empirical_factors(self):
        panel, *_ = _panel()
        f = curve_factors(panel)
        np.testing.assert_allclose(f["level_emp"], panel["10Y"])
        np.testing.assert_allclose(f["slope_emp"], panel["10Y"] - panel["3M"])
        np.testing.assert_allclose(
            f["curvature_emp"], 2 * panel["2Y"] - panel["3M"] - panel["10Y"]
        )
        # empirical slope tracks the model slope
        assert np.corrcoef(f["slope_emp"], f["slope"])[0, 1] > 0.99

    def test_missing_rows_and_free_tau(self):
        panel, *_ = _panel(6)
        panel.iloc[2, 1:] = np.nan
        panel.iloc[3, 0] = np.nan  # no 3M: empirical slope NaN
        f = curve_factors(panel, tau=None)
        assert f.iloc[2][["beta0", "level"]].isna().all()
        assert np.isnan(f["slope_emp"].iloc[3])
        assert np.isfinite(f["level"].iloc[3])
        assert f["tau1"].iloc[0] == pytest.approx(DIEBOLD_LI_TAU, rel=1e-4)

    def test_svensson_panel(self):
        panel, *_ = _panel(4)
        f = curve_factors(panel, model="svensson", tau=(1.0, 8.0))
        assert {"beta3", "tau2"} <= set(f.columns)
        with pytest.raises(ValueError):
            curve_factors(panel, model="svensson", tau=1.0)

    def test_bad_panel(self):
        with pytest.raises(TypeError):
            curve_factors(np.zeros((3, 3)))


# ---------------------------------------------------------------------------
# Bonds and key-rate durations
# ---------------------------------------------------------------------------


class TestKeyRates:
    def test_cashflows(self):
        t, a = bond_cashflows(2, 0.05, frequency=2)
        np.testing.assert_allclose(t, [0.5, 1, 1.5, 2])
        np.testing.assert_allclose(a, [2.5, 2.5, 2.5, 102.5])
        t, a = bond_cashflows(1.25, 0.04, frequency=2)  # short first period
        np.testing.assert_allclose(t, [0.25, 0.75, 1.25])
        t, a = bond_cashflows("10Y", 0.0)
        assert t.tolist() == pytest.approx(list(np.arange(1, 21) / 2))

    def test_krd_sum_equals_effective_duration(self):
        fit = _sv_fit()
        for mat, c in ((2, 0.03), (10, 0.045), (30, 0.05), (12.5, 0.02)):
            krd = key_rate_durations(fit, bond_cashflows(mat, c))
            body = krd.drop(index="total")
            assert body["krd"].sum() == pytest.approx(krd.loc["total", "krd"], rel=1e-6)
            assert body["share"].sum() == pytest.approx(1.0)
            assert body["dv01"].sum() == pytest.approx(
                krd.loc["total", "dv01"], rel=1e-6
            )

    def test_effective_duration_matches_analytic(self):
        fit = _ns_fit()
        t, a = bond_cashflows(10, 0.045)
        krd = key_rate_durations(fit, t, a)
        d = fit.discount(t)
        p = np.sum(a * d)
        assert krd.attrs["price"] == pytest.approx(p)
        assert krd.attrs["effective_duration"] == pytest.approx(
            np.sum(t * a * d) / p, rel=1e-6
        )
        assert krd.attrs["convexity"] == pytest.approx(
            np.sum(t**2 * a * d) / p, rel=1e-4
        )
        assert krd.loc["total", "dv01"] == pytest.approx(
            krd.attrs["effective_duration"] * p * 1e-4, rel=1e-6
        )

    def test_zero_coupon_on_key(self):
        fit = _ns_fit()
        krd = key_rate_durations(fit, [5.0], [100.0])
        assert krd.loc[5.0, "krd"] == pytest.approx(5.0, rel=1e-7)
        assert krd.drop(index=[5.0, "total"])["krd"].abs().max() == 0

    def test_zero_between_keys_splits_linearly(self):
        fit = _ns_fit()
        krd = key_rate_durations(fit, [6.0], [100.0], keys=(5, 7))
        assert krd.loc[5, "krd"] == pytest.approx(3.0, rel=1e-6)
        assert krd.loc[7, "krd"] == pytest.approx(3.0, rel=1e-6)

    def test_bad_keys(self):
        fit = _ns_fit()
        with pytest.raises(ValueError):
            key_rate_durations(fit, [5.0], [100.0], keys=(5, 2))
        with pytest.raises(ValueError):
            key_rate_durations(fit, [5.0], [100.0], bump_bp=0)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


class TestPlots:
    def test_yield_curve_plot_variants(self):
        fig, ax = yield_curve_plot(_sv_fit())
        assert len(ax.lines) == 2 and "svensson" in ax.get_title().lower()
        par_fit = fit_yield_curve(T, _ns_fit().par_yield(T), kind="par")
        _, ax = yield_curve_plot(par_fit, show_forward=False)
        assert any(line.get_label() == "par (fit)" for line in ax.lines)
        bonds = [bond_cashflows(m, 0.04) for m in (1, 2, 5, 10, 30)]
        prices = [np.sum(a * _ns_fit().discount(t)) for t, a in bonds]
        yield_curve_plot(fit_bond_prices(bonds, prices, tau=2.0))

    def test_residual_plot(self):
        y = nelson_siegel_yield(T, **NS).copy()
        y[4] += 0.002
        fit = fit_yield_curve(T, y)
        fig, ax = curve_residual_plot(fit)
        assert len(ax.patches) == T.size
        colors = [p.get_facecolor() for p in ax.patches]
        assert len({tuple(c) for c in colors}) == 2  # outlier highlighted

    def test_factor_and_history_plots(self):
        panel, *_ = _panel()
        f = curve_factors(panel)
        fig, axes = factor_history_plot(f)
        assert len(axes) == 3
        fig, ax = curve_history_plot(panel)
        assert ax.get_ylabel() == "maturity"
        fig, ax = curve_history_plot(panel, kind="surface")
        assert ax.name == "3d"
        with pytest.raises(ValueError):
            curve_history_plot(panel, kind="pie")

    def test_krd_plot(self):
        krd = key_rate_durations(_ns_fit(), bond_cashflows(10, 0.04))
        fig, ax = key_rate_duration_plot(krd)
        assert len(ax.patches) == len(krd) - 1
        key_rate_duration_plot(krd, value="dv01")


def test_random_ns_curves_recovered():
    rng = np.random.default_rng(42)
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30.0])
    for _ in range(25):
        p = dict(
            beta0=rng.uniform(0.01, 0.07),
            beta1=rng.uniform(-0.04, 0.03),
            beta2=rng.uniform(-0.05, 0.05),
            tau=float(np.exp(rng.uniform(np.log(0.3), np.log(10)))),
        )
        fit = fit_yield_curve(t, nelson_siegel_yield(t, **p))
        assert fit.rmse_bp < 1e-3, p
