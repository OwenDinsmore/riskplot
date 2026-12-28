"""Tests for riskplot.charts.hedging."""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import hedging as hg  # noqa: E402


def _pair(n=500, h=0.8, sd_f=1.0, sd_e=0.4, seed=0, index=None):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, sd_f, n)
    s = 0.01 + h * f + rng.normal(0, sd_e, n)
    idx = index if index is not None else pd.RangeIndex(n)
    return pd.Series(s, index=idx), pd.Series(f, index=idx)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


# --- closed forms ---------------------------------------------------------


def test_hull_jet_fuel_example():
    # Hull, Options Futures and Other Derivatives, Example 3.3
    h = hg.hedge_ratio_from_moments(0.928, 0.0263, 0.0313)
    assert h == pytest.approx(0.928 * 0.0263 / 0.0313)
    assert h == pytest.approx(0.7798, abs=1e-4)
    n = hg.optimal_contracts(h, 2_000_000, 42_000, round_to=None)
    assert n == pytest.approx(h * 2_000_000 / 42_000)
    assert hg.optimal_contracts(h, 2_000_000, 42_000) == 37
    tail = hg.optimal_contracts(
        h,
        2_000_000,
        42_000,
        spot_price=1.94,
        futures_price=1.99,
        tailing=True,
        round_to=None,
    )
    assert tail == pytest.approx(h * 1.94 * 2_000_000 / (1.99 * 42_000))
    assert (
        hg.optimal_contracts(
            h, 2_000_000, 42_000, spot_price=1.94, futures_price=1.99, tailing=True
        )
        == 36
    )
    assert hg.optimal_contracts(0.5, 10, 3, round_to="floor") == 1
    assert hg.optimal_contracts(0.5, 10, 3, round_to="ceil") == 2


def test_moments_validation():
    with pytest.raises(ValueError):
        hg.hedge_ratio_from_moments(1.2, 1, 1)
    with pytest.raises(ValueError):
        hg.hedge_ratio_from_moments(0.5, 1, 0)
    with pytest.raises(ValueError):
        hg.optimal_contracts(1, 1, 1, tailing=True)
    with pytest.raises(ValueError):
        hg.optimal_contracts(1, 1, 1, round_to="up")


# --- hedge ratio -----------------------------------------------------------


def test_hedge_ratio_matches_closed_form_and_polyfit():
    s, f = _pair()
    r = hg.hedge_ratio(s, f)
    slope, intercept = np.polyfit(f, s, 1)
    assert r.h == pytest.approx(slope)
    assert r.intercept == pytest.approx(intercept)
    assert r.h == pytest.approx(
        hg.hedge_ratio_from_moments(r.rho, r.sigma_spot, r.sigma_hedge)
    )
    assert r.effectiveness == pytest.approx(hg.hedge_effectiveness(s, f, r.h))
    assert r.ci[0] < 0.8 < r.ci[1]
    assert r.p_naive < 1e-6  # h = 0.8 is far from 1 with n = 500
    assert r.n == 500
    s2 = r.summary()
    assert s2["hedge_ratio"] == r.h
    assert "hedge ratio" in r.to_markdown()


def test_ols_se_matches_scipy():
    from scipy import stats

    s, f = _pair(n=80, seed=3)
    r = hg.hedge_ratio(s, f)
    ref = stats.linregress(f, s)
    assert r.se == pytest.approx(ref.stderr)


def test_hac_zero_lags_is_white_and_overlap_inflates_se():
    s, f = _pair(n=1000, seed=4)
    # zero-lag HAC = HC with small-sample factor; close to OLS under homoskedasticity
    r0 = hg.hedge_ratio(s, f, hac_lags=0)
    r_ols = hg.hedge_ratio(s, f)
    assert r0.se == pytest.approx(r_ols.se, rel=0.15)
    # overlapping 10-period changes: autocorrelated, HAC SE should exceed OLS SE
    ps, pf = s.cumsum(), f.cumsum()
    ds = hg.price_changes(ps, horizon=10, overlapping=True)
    df = hg.price_changes(pf, horizon=10, overlapping=True)
    ols = hg.hedge_ratio(ds, df)
    hac = hg.hedge_ratio(ds, df, hac_lags=9)
    assert hac.se > 1.5 * ols.se
    assert hac.h == ols.h
    auto = hg.hedge_ratio(ds, df, hac_lags="auto")
    assert auto.hac_lags >= 1


def test_hac_coverage_monte_carlo():
    # with overlapping changes, HAC CIs should cover the true h far better than OLS
    cover_ols = cover_hac = 0
    reps = 150
    for i in range(reps):
        s, f = _pair(n=600, h=0.7, seed=100 + i)
        ds = hg.price_changes(s.cumsum(), horizon=8, overlapping=True)
        df = hg.price_changes(f.cumsum(), horizon=8, overlapping=True)
        a, b = hg.hedge_ratio(ds, df).ci
        cover_ols += a <= 0.7 <= b
        a, b = hg.hedge_ratio(ds, df, hac_lags=7).ci
        cover_hac += a <= 0.7 <= b
    assert cover_hac / reps > 0.85
    assert cover_ols / reps < cover_hac / reps - 0.15


def test_price_changes_kinds():
    p = pd.Series([100.0, 110.0, 99.0, 121.0])
    assert list(hg.price_changes(p)) == [10.0, -11.0, 22.0]
    assert hg.price_changes(p, "pct").iloc[0] == pytest.approx(0.1)
    assert hg.price_changes(p, "log").iloc[0] == pytest.approx(math.log(1.1))
    assert list(hg.price_changes(p, horizon=2)) == [-1.0]
    assert list(hg.price_changes(p, horizon=2, overlapping=True)) == [-1.0, 11.0]
    with pytest.raises(ValueError):
        hg.price_changes(-p, "log")
    with pytest.raises(ValueError):
        hg.price_changes(p, "abs")
    with pytest.raises(ValueError):
        hg.price_changes(p, horizon=0)


def test_alignment_and_validation():
    s, f = _pair(n=50)
    f2 = f.iloc[5:]
    f2.iloc[0] = np.nan
    r = hg.hedge_ratio(s, f2)
    assert r.n == 44
    r_arr = hg.hedge_ratio(s.to_numpy(), f.to_numpy())
    assert r_arr.h == pytest.approx(hg.hedge_ratio(s, f).h)
    with pytest.raises(ValueError):
        hg.hedge_ratio([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        hg.hedge_ratio([1, 2, 3, 4], [1, 1, 1, 1])
    with pytest.raises(ValueError):
        hg.hedge_ratio([1, 2], [1, 2])
    with pytest.raises(ValueError):
        hg.hedge_ratio([1, 2, np.inf], [1, 2, 3])


def test_multi_hedge():
    rng = np.random.default_rng(1)
    n = 800
    f1 = rng.normal(size=n)
    f2 = 0.5 * f1 + rng.normal(size=n)
    s = 0.6 * f1 + 0.3 * f2 + rng.normal(0, 0.2, n)
    X = pd.DataFrame({"heating_oil": f1, "crude": f2})
    m = hg.multi_hedge_ratio(s, X)
    ref = np.linalg.lstsq(np.column_stack([np.ones(n), f1, f2]), s, rcond=None)[0]
    assert m.ratios.to_numpy() == pytest.approx(ref[1:])
    assert m.effectiveness > m.single_effectiveness.max()
    assert set(m.summary().columns) >= {"hedge_ratio", "se", "t"}
    # one instrument reduces to hedge_ratio
    one = hg.multi_hedge_ratio(s, X[["heating_oil"]])
    assert one.ratios.iloc[0] == pytest.approx(hg.hedge_ratio(s, f1).h)
    with pytest.raises(ValueError):
        hg.multi_hedge_ratio(s, pd.DataFrame({"a": f1, "b": 2 * f1}))


# --- variance decomposition ------------------------------------------------


@pytest.mark.parametrize("h", [0.0, 0.5, 1.0, 1.7])
def test_variance_decomposition_exact(h):
    s, f = _pair(seed=7)
    d = hg.variance_decomposition(s, f, h)
    direct = float(np.var(s - h * f, ddof=1))
    assert d["hedged_variance"] == pytest.approx(direct)
    assert d["basis_risk_variance"] + d["mismatch_variance"] == pytest.approx(direct)
    assert d["max_effectiveness"] == pytest.approx(hg.hedge_ratio(s, f).effectiveness)
    assert hg.hedged_variance(s, f, h) == pytest.approx(direct)


def test_minimum_at_h_star():
    s, f = _pair(seed=8)
    r = hg.hedge_ratio(s, f)
    grid = np.linspace(0, 2, 401)
    v = hg.hedged_variance(s, f, grid)
    assert grid[np.argmin(v)] == pytest.approx(r.h, abs=0.005)
    d = hg.variance_decomposition(s, f, r.h)
    assert d["mismatch_variance"] == pytest.approx(0, abs=1e-12)
    assert d["effectiveness"] == pytest.approx(r.effectiveness)
    assert hg.variance_decomposition(s, f)["h"] == 1.0


# --- rolling / point in time ----------------------------------------------


def test_rolling_matches_manual_ols_and_no_lookahead():
    s, f = _pair(n=200, seed=9)
    r = hg.rolling_hedge_ratio(s, f, window=40)
    t = 120
    manual = hg.hedge_ratio(s.iloc[t - 39 : t + 1], f.iloc[t - 39 : t + 1])
    assert r.ratios["h"].iloc[t] == pytest.approx(manual.h)
    assert r.ratios["se"].iloc[t] == pytest.approx(manual.se)
    # hedged change at t uses the ratio from t-1
    assert r.hedged.loc[t + 1] == pytest.approx(s[t + 1] - manual.h * f[t + 1])
    # perturbing a future observation leaves earlier ratios unchanged
    s2 = s.copy()
    s2.iloc[150] += 100
    r2 = hg.rolling_hedge_ratio(s2, f, window=40)
    pd.testing.assert_series_equal(r.ratios["h"].iloc[:150], r2.ratios["h"].iloc[:150])
    assert r.hedged.index[0] == 40


def test_expanding_and_ewma():
    s, f = _pair(n=300, seed=10)
    e = hg.rolling_hedge_ratio(s, f, window=30, method="expanding")
    assert e.ratios["h"].iloc[-1] == pytest.approx(hg.hedge_ratio(s, f).h)
    w = hg.rolling_hedge_ratio(s, f, window=30, method="ewma", lam=0.97)
    assert w.ratios["se"].isna().all()
    assert w.ratios["h"].dropna().between(0.4, 1.2).all()
    assert 0.6 < w.oos_effectiveness < 0.95
    with pytest.raises(ValueError):
        hg.rolling_hedge_ratio(s, f, method="kalman")
    with pytest.raises(ValueError):
        hg.rolling_hedge_ratio(s, f, method="ewma", lam=1.0)
    with pytest.raises(ValueError):
        hg.rolling_hedge_ratio(s.iloc[:20], f.iloc[:20], window=30)


def test_rolling_tracks_regime_change():
    rng = np.random.default_rng(11)
    n = 600
    f = rng.normal(size=n)
    h_true = np.where(np.arange(n) < 300, 0.5, 1.2)
    s = pd.Series(h_true * f + rng.normal(0, 0.2, n))
    f = pd.Series(f)
    comp = hg.compare_hedges(s, f, window=60)
    assert (
        comp.loc["rolling (point-in-time)", "variance_reduction"]
        > comp.loc["static in-sample h*", "variance_reduction"]
    )
    assert comp.loc["unhedged", "variance_reduction"] == pytest.approx(0)
    assert comp.attrs["n_periods"] == n - 60


# --- accounting tests -------------------------------------------------------


def test_dollar_offset_known_values():
    item = pd.Series([-100.0, -50.0, 30.0, -5.0])
    hedge = pd.Series([90.0, 70.0, -20.0, 2.0])
    r = hg.dollar_offset_test(item, hedge)
    t = r.table
    assert t["period_ratio"].tolist() == pytest.approx([0.9, 1.4, 20 / 30, 0.4])
    assert t["period_pass"].tolist() == [True, False, False, False]
    # cumulative: -(90, 160, 140, 142) / (-100, -150, -120, -125)
    assert t["cumulative_ratio"].tolist() == pytest.approx(
        [0.9, 160 / 150, 140 / 120, 142 / 125]
    )
    assert t["cumulative_pass"].all()
    assert r.passed and not r.immaterial
    assert r.cumulative_ratio == pytest.approx(142 / 125)
    assert "PASS" in r.to_markdown()


def test_dollar_offset_fail_and_materiality():
    r = hg.dollar_offset_test([-100.0], [60.0])
    assert not r.passed and r.cumulative_ratio == pytest.approx(0.6)
    small = hg.dollar_offset_test([-10.0], [15.0], materiality=50)
    assert small.immaterial and small.passed
    assert np.isnan(small.cumulative_ratio)
    assert "IMMATERIAL" in small.to_markdown()
    with pytest.raises(ValueError):
        hg.dollar_offset_test([1.0], [1.0], lower=1.1)


def test_regression_test_pass_and_fail():
    rng = np.random.default_rng(12)
    d = rng.normal(0, 100, 40)
    item = -0.98 * d + rng.normal(0, 10, 40)
    good = hg.regression_effectiveness_test(item, d)
    assert good.passed and good.slope_ok and good.r2_ok and good.significant
    from scipy import stats

    ref = stats.linregress(d, item)
    assert good.slope == pytest.approx(ref.slope)
    assert good.r2 == pytest.approx(ref.rvalue**2)
    assert good.p_value == pytest.approx(ref.pvalue, rel=1e-6)
    assert "PASS" in good.to_markdown()
    # over-hedged: slope -0.6 fails the slope criterion
    bad = hg.regression_effectiveness_test(-0.6 * d + rng.normal(0, 5, 40), d)
    assert not bad.slope_ok and not bad.passed
    # noisy: R² fails
    noisy = hg.regression_effectiveness_test(-1.0 * d + rng.normal(0, 150, 40), d)
    assert not noisy.r2_ok
    assert bool(noisy.summary()["passed"]) is False
    # slope range given in either order
    flip = hg.regression_effectiveness_test(item, d, slope_range=(-0.8, -1.25))
    assert flip.slope_range == (-1.25, -0.8)


def test_basis_summary():
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    s = pd.Series([100.0, 101, 103, 102, 104], index=idx)
    f = pd.Series([101.0, 101.5, 103.5, 102.0, 105], index=idx)
    b = hg.basis_summary(s, f)
    assert b["mean_basis"] == pytest.approx(np.mean(s - f))
    assert b["last_basis"] == pytest.approx(-1.0)
    assert b["share_contango"] == pytest.approx(0.8)
    assert b["naive_hedge_risk_ratio"] == pytest.approx(
        (s - f).diff().std() / s.diff().std()
    )


# --- plots -----------------------------------------------------------------


def test_plots_render():
    idx = pd.date_range("2020-01-01", periods=300, freq="B")
    s, f = _pair(n=300, seed=13, index=idx)
    fig, ax = hg.hedge_scatter_plot(s, f)
    assert len(ax.lines) == 2
    fig, ax = hg.variance_curve_plot(s, f)
    assert ax.get_xlabel() == "hedge ratio h"
    roll = hg.rolling_hedge_ratio(s, f, window=50)
    fig, ax = hg.rolling_hedge_ratio_plot(roll, static_h=0.8)
    assert "OOS" in ax.get_title()
    do = hg.dollar_offset_test(s.iloc[:30], -f.iloc[:30])
    fig, ax = hg.dollar_offset_plot(do)
    fig, ax = hg.effectiveness_plot(hg.compare_hedges(s, f, window=50))
    assert len(ax.patches) == 6
    fig, axes = hg.hedging_dashboard(s, f, window=50)
    assert axes.shape == (2, 2)
