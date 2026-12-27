"""Tests for riskplot.charts.varbacktest."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import varbacktest as vb  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _normal_case(n=1000, seed=0, alpha=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    r = pd.Series(rng.standard_normal(n) * 0.01, index=idx)
    v = pd.Series(-stats.norm.ppf(alpha) * 0.01, index=idx)
    return r, v


def _garch_case(n=2000, seed=4, alpha=0.01):
    """GARCH(1,1) returns against a constant (unconditional) VaR: clustered breaches."""
    rng = np.random.default_rng(seed)
    omega, a, b = 0.05, 0.15, 0.83
    s2 = omega / (1 - a - b)
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = omega + a * r[t] ** 2 + b * s2
    r = r / 100
    idx = pd.bdate_range("2019-01-01", periods=n)
    uncond = np.sqrt(omega / (1 - a - b)) / 100
    return pd.Series(r, index=idx), pd.Series(
        -stats.norm.ppf(alpha) * uncond, index=idx
    )


# --- Kupiec --------------------------------------------------------------


def test_kupiec_hand_computed():
    n, x, a = 250, 8, 0.01
    p = x / n
    lr = -2 * (
        (n - x) * np.log(1 - a)
        + x * np.log(a)
        - (n - x) * np.log(1 - p)
        - x * np.log(p)
    )
    res = vb.kupiec_pof(n, x, a)
    assert res["stat"] == pytest.approx(lr)
    assert res["pvalue"] == pytest.approx(stats.chi2.sf(lr, 1))
    assert res["direction"] == "too many"


def test_kupiec_zero_and_all_exceptions():
    zero = vb.kupiec_pof(250, 0, 0.01)
    assert zero["stat"] == pytest.approx(-2 * 250 * np.log(0.99))
    assert zero["direction"] == "too few"
    allx = vb.kupiec_pof(10, 10, 0.01)
    assert np.isfinite(allx["stat"]) and allx["pvalue"] < 1e-10


def test_kupiec_validation():
    with pytest.raises(ValueError):
        vb.kupiec_pof(10, 11, 0.01)
    with pytest.raises(ValueError):
        vb.kupiec_pof(10, 1, 1.5)


# --- Christoffersen ------------------------------------------------------


def test_independence_hand_computed():
    h = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0], dtype=bool)
    res = vb.christoffersen_independence(h)
    assert (res["n00"], res["n01"], res["n10"], res["n11"]) == (3, 3, 3, 2)
    pi0, pi1, pi = 3 / 6, 2 / 5, 5 / 11
    l1 = 3 * np.log(1 - pi0) + 3 * np.log(pi0) + 3 * np.log(1 - pi1) + 2 * np.log(pi1)
    l0 = 6 * np.log(1 - pi) + 5 * np.log(pi)
    assert res["stat"] == pytest.approx(2 * (l1 - l0))
    assert res["pi_11"] == pytest.approx(0.4)


def test_independence_no_breach_after_breach_is_finite():
    h = np.zeros(100, dtype=bool)
    h[[10, 50]] = True
    res = vb.christoffersen_independence(h)
    assert res["n11"] == 0 and np.isfinite(res["stat"])


def test_cc_equals_pof_plus_ind_on_transitions():
    h = np.zeros(300, dtype=bool)
    h[[5, 6, 7, 100, 200]] = True
    cc = vb.conditional_coverage(h, 0.01)
    ind = vb.christoffersen_independence(h)
    x_trans = int(h[1:].sum())
    pof = vb.kupiec_pof(299, x_trans, 0.01)
    assert cc["stat"] == pytest.approx(pof["stat"] + ind["stat"])
    assert cc["pvalue"] == pytest.approx(stats.chi2.sf(cc["stat"], 2))


# --- durations -----------------------------------------------------------


def test_hit_durations_censoring():
    h = np.array([0, 0, 1, 0, 1, 0, 0, 0], dtype=bool)
    d, c = vb.hit_durations(h)
    np.testing.assert_array_equal(d, [3, 2, 3])
    np.testing.assert_array_equal(c, [True, False, True])
    d2, c2 = vb.hit_durations(np.array([1, 0, 0, 1], dtype=bool))
    np.testing.assert_array_equal(d2, [3])
    assert not c2.any()
    d3, c3 = vb.hit_durations(np.zeros(5, dtype=bool))
    assert d3.size == 0 and c3.size == 0


def test_duration_test_exponential_profile_matches_closed_form():
    # with b = 1 and no censoring the MLE of a is n / sum(d)
    d = np.array([3.0, 7.0, 1.0, 12.0])
    cens = np.zeros(4, dtype=bool)
    a = 4 / d.sum()
    ll = np.sum(np.log(a) - a * d)
    assert vb._weibull_profile_ll(1.0, d, cens) == pytest.approx(ll)


def test_duration_detects_clustering():
    r, v = _garch_case()
    res = vb.duration_test(r < -v)
    assert res["shape"] < 1
    assert res["pvalue"] < 0.05


def test_duration_too_few_hits_is_nan():
    h = np.zeros(50, dtype=bool)
    res = vb.duration_test(h)
    assert np.isnan(res["stat"]) and np.isnan(res["pvalue"])


# --- DQ ------------------------------------------------------------------


def test_dq_matches_explicit_regression():
    rng = np.random.default_rng(1)
    n, a, lags = 400, 0.05, 2
    v = 0.02 + 0.01 * rng.random(n)
    h = rng.random(n) < a
    hit = h - a
    x = np.column_stack([np.ones(n - lags), hit[1 : n - 1], hit[0 : n - 2], v[lags:]])
    beta = np.linalg.solve(x.T @ x, x.T @ hit[lags:])
    dq = beta @ x.T @ x @ beta / (a * (1 - a))
    res = vb.dynamic_quantile_test(h, v, a, lags=lags)
    assert res["stat"] == pytest.approx(dq)
    assert res["df"] == 4
    assert list(res["coef"]) == ["const", "hit_lag1", "hit_lag2", "var"]


def test_dq_constant_var_reduces_df():
    h = np.zeros(200, dtype=bool)
    h[::40] = True
    res = vb.dynamic_quantile_test(h, 0.02, 0.025, lags=3)
    assert res["df"] == 4
    assert np.isfinite(res["stat"])


def test_dq_detects_var_dependent_breaches():
    # breaches happen only when VaR is low: the VaR regressor is predictive
    rng = np.random.default_rng(5)
    n = 1000
    v = np.where(rng.random(n) < 0.5, 0.01, 0.03)
    h = (v == 0.01) & (rng.random(n) < 0.04)
    res = vb.dynamic_quantile_test(h, v, 0.02, lags=1)
    assert res["pvalue"] < 0.01


# --- traffic light -------------------------------------------------------


@pytest.mark.parametrize(
    "x, zone, plus",
    [
        (0, "green", 0.0),
        (4, "green", 0.0),
        (5, "yellow", 0.40),
        (7, "yellow", 0.65),
        (9, "yellow", 0.85),
        (10, "red", 1.0),
        (30, "red", 1.0),
    ],
)
def test_basel_zones_match_1996_table(x, zone, plus):
    res = vb.basel_traffic_light(x, 250, 0.01)
    assert res["zone"] == zone
    assert res["plus_factor"] == pytest.approx(plus)
    assert (res["yellow_from"], res["red_from"]) == (5, 10)


def test_basel_non_standard_has_no_plus_factor():
    res = vb.basel_traffic_light(3, 500, 0.01)
    assert np.isnan(res["plus_factor"])
    assert res["zone"] == "green"


# --- tick loss -----------------------------------------------------------


def test_tick_loss_values_and_minimiser():
    r = pd.Series([-0.03, 0.01, -0.005])
    loss = vb.tick_loss(r, 0.02, 0.05)
    # q = -0.02: first is a breach, (0.05 - 1)(-0.03 + 0.02) = 0.0095
    np.testing.assert_allclose(loss, [0.0095, 0.05 * 0.03, 0.05 * 0.015])
    rng = np.random.default_rng(0)
    big = pd.Series(rng.standard_normal(200_000))
    true_v = -stats.norm.ppf(0.05)
    losses = {s: vb.tick_loss(big, true_v * s, 0.05).mean() for s in (0.8, 1.0, 1.2)}
    assert min(losses, key=losses.get) == 1.0


# --- full backtest -------------------------------------------------------


def test_var_backtest_correct_model_not_rejected():
    r, v = _normal_case(n=1000, seed=0)
    bt = vb.var_backtest(r, v, 0.01, n_sim=499, seed=1)
    assert set(bt.tests.index) == {
        "pof",
        "independence",
        "conditional_coverage",
        "duration",
        "dq",
    }
    assert bt.tests["pvalue_mc"].notna().all()
    assert ((bt.tests["pvalue_mc"] > 0) & (bt.tests["pvalue_mc"] <= 1)).all()
    s = bt.summary()
    assert s["verdict"] == "not rejected"
    assert s["exceptions"] == int((r < -v).sum())
    assert bt.hits.dtype == bool
    md = bt.to_markdown()
    assert "| pof |" in md and "Monte Carlo" in md


def test_var_backtest_too_tight_rejects_pof_and_red():
    r, v = _normal_case(n=250, seed=2)
    bt = vb.var_backtest(r, v * 0.6, 0.01)
    assert bt.tests.loc["pof", "pvalue"] < 0.01
    assert bt.traffic_light["zone"] == "red"
    assert "pof" in bt.summary()["rejected"]


def test_var_backtest_clustered_rejects_dependence():
    r, v = _garch_case()
    bt = vb.var_backtest(r, v, 0.01, n_sim=199, seed=0)
    rejected = bt.summary()["rejected"]
    assert "duration" in rejected or "independence" in rejected or "dq" in rejected


def test_mc_pvalue_size_is_roughly_nominal():
    # under the null the Monte Carlo POF p-value should reject ~5% of the time
    rejections = 0
    trials = 120
    for s in range(trials):
        r, v = _normal_case(n=250, seed=100 + s)
        bt = vb.var_backtest(r, v, 0.01, n_sim=199, seed=s, dq_lags=1)
        rejections += bt.tests.loc["pof", "pvalue_mc"] < 0.05
    assert rejections / trials < 0.12


def test_alignment_scalar_array_and_nan():
    r, v = _normal_case(n=50)
    r.iloc[3] = np.nan
    bt = vb.var_backtest(r, 0.02, 0.05)
    assert bt.n == 49
    bt2 = vb.var_backtest(r.to_numpy(), np.full(50, 0.02), 0.05)
    assert bt2.n == 49
    with pytest.raises(ValueError):
        vb.var_backtest(r, -v, 0.01)
    with pytest.raises(ValueError):
        vb.align_inputs(r, np.ones(3))
    with pytest.raises(TypeError):
        vb.align_inputs(1.0, 1.0)


def test_rolling_backtest_zones():
    r, v = _normal_case(n=600, seed=4)
    v2 = v.copy()
    v2.iloc[300:] *= 0.5  # model breaks halfway through
    roll = vb.rolling_var_backtest(r, v2, 0.01, window=250)
    assert len(roll) == 600 - 249
    assert roll["exceptions"].iloc[0] == int((r.iloc[:250] < -v2.iloc[:250]).sum())
    assert roll["zone"].iloc[-1] == "red"
    assert roll.attrs["yellow_from"] == 5 and roll.attrs["red_from"] == 10
    with pytest.raises(ValueError):
        vb.rolling_var_backtest(r, v, 0.01, window=1000)


def test_compare_models_ranks_true_model_first():
    rng = np.random.default_rng(7)
    n = 3000
    idx = pd.bdate_range("2014-01-01", periods=n)
    sig = np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.2) * 0.01
    r = pd.Series(sig * rng.standard_normal(n), index=idx)
    z = -stats.norm.ppf(0.01)
    models = pd.DataFrame(
        {
            "constant": z * float(np.sqrt(np.mean(sig**2))),
            "true": z * sig,
            "too_tight": 0.7 * z * sig,
        },
        index=idx,
    )
    table = vb.compare_var_models(r, models, 0.01, benchmark="constant")
    assert table.index[0] == "true"
    assert np.isnan(table.loc["constant", "dm_stat"])
    assert table.loc["true", "dm_stat"] < 0
    assert table.loc["too_tight", "zone"] == "red"
    assert table.attrs["benchmark"] == "constant"
    with pytest.raises(KeyError):
        vb.compare_var_models(r, models, 0.01, benchmark="nope")


# --- plots ---------------------------------------------------------------


def test_plots_smoke():
    r, v = _garch_case(n=600)
    bt = vb.var_backtest(r, v, 0.01, n_sim=99, seed=0)
    fig, ax = vb.var_exceedance_plot(bt)
    assert ax.get_title().startswith("VaR exceptions")
    vb.traffic_light_plot(vb.rolling_var_backtest(r, v, 0.01))
    vb.duration_plot(bt)
    vb.backtest_pvalue_plot(bt)
    table = vb.compare_var_models(r, {"a": v, "b": v * 1.3}, 0.01)
    vb.model_comparison_plot(table)
    fig, axes = vb.var_backtest_dashboard(bt)
    assert axes.shape == (2, 2)


def test_duration_plot_without_hits():
    r, v = _normal_case(n=100)
    bt = vb.var_backtest(r, v * 10, 0.01)
    fig, ax = vb.duration_plot(bt)
    assert "Durations" in ax.get_title()
    vb.var_backtest_dashboard(bt)
