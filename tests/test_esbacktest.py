"""Tests for riskplot.charts.esbacktest."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate, stats  # noqa: E402

from riskplot.charts import esbacktest as eb  # noqa: E402

ALPHA = 0.025
Q = -stats.norm.ppf(ALPHA)


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _normal_model(t=1000, seed=1, truth="normal", var_mult=1.0):
    rng = np.random.default_rng(seed)
    sig = 0.01 * np.exp(0.3 * np.sin(np.arange(t) / 50))
    if truth == "normal":
        z = rng.standard_normal(t)
    else:  # unit-variance t(3): same VaR scale order, much fatter tail
        z = rng.standard_t(3, t) / np.sqrt(3)
    idx = pd.bdate_range("2022-01-03", periods=t)
    r = pd.Series(sig * z, index=idx)
    var = pd.Series(sig * Q * var_mult, index=idx)
    return r, var, eb.implied_es(var, ALPHA)


# ---------------------------------------------------------------- statistics


def test_z1_z2_hand_computed():
    r = np.array([0.0, -0.03, 0.01, -0.05, -0.015])
    var, es = 0.02, 0.025
    # breaches: -0.03 and -0.05 -> r/es = -1.2, -2.0
    assert eb.acerbi_szekely_z1(r, var, es) == pytest.approx((-1.2 - 2.0) / 2 + 1)
    assert eb.acerbi_szekely_z2(r, var, es, 0.1) == pytest.approx(
        (-3.2) / (5 * 0.1) + 1
    )


def test_no_breaches():
    r = np.full(50, 0.001)
    assert np.isnan(eb.acerbi_szekely_z1(r, 0.02, 0.03))
    assert eb.acerbi_szekely_z2(r, 0.02, 0.03, ALPHA) == pytest.approx(1.0)


def test_implied_es_normal_and_t():
    assert eb.implied_es(1.0, ALPHA) == pytest.approx(stats.norm.pdf(-Q) / ALPHA / Q)
    assert eb.implied_es(Q, ALPHA) == pytest.approx(2.3378, abs=1e-4)
    # t(4): ES by integrating the tail quantile function
    df = 4
    q = -stats.t.ppf(ALPHA, df)
    es_num = -integrate.quad(lambda p: stats.t.ppf(p, df), 0, ALPHA)[0] / ALPHA
    assert eb.implied_es(q, ALPHA, "t", df) == pytest.approx(es_num, rel=1e-6)
    s = eb.implied_es(pd.Series([1.0, 2.0]), ALPHA)
    assert isinstance(s, pd.Series) and s.iloc[1] == pytest.approx(2 * s.iloc[0])


def test_implied_es_bad_family():
    with pytest.raises(ValueError):
        eb.implied_es(1.0, ALPHA, "t", 1)
    with pytest.raises(ValueError):
        eb.implied_es(1.0, ALPHA, "laplace")


def test_z3_expectation_matches_monte_carlo():
    t, k = 200, 5
    exact = eb._z3_expected(t, k, "normal", None)
    rng = np.random.default_rng(0)
    y = np.sort(rng.standard_normal((20000, t)), axis=1)
    mc = -y[:, :k].mean(axis=1).mean()
    assert exact == pytest.approx(mc, rel=5e-3)


def test_du_escanciano_moments_under_null():
    u = np.random.default_rng(3).uniform(size=400_000)
    h = eb._de_h(u, ALPHA)
    assert h.mean() == pytest.approx(ALPHA / 2, rel=0.02)
    assert h.var() == pytest.approx(ALPHA * (1 / 3 - ALPHA / 4), rel=0.03)


# ---------------------------------------------------------------- backtest


def test_calibrated_model_passes():
    r, var, es = _normal_model()
    bt = eb.es_backtest(r, var, es, n_sim=1000)
    for name in ("Z1", "Z2", "Z3", "DE unconditional"):
        assert bt.tests.loc[name, "p_sim"] > 0.05, name
    assert bt.traffic_light == "green"
    s = bt.summary()
    assert s["es_consistency"] == pytest.approx(1.0)
    assert "warning" not in s
    assert s["z2_fixed_zone"] == "green"
    assert bt.breaches == int((r < -var).sum())


def test_size_of_z2_test_is_near_nominal():
    rejections = 0
    reps = 80
    for seed in range(reps):
        r, var, es = _normal_model(t=400, seed=100 + seed)
        bt = eb.es_backtest(r, var, es, n_sim=300, seed=seed, lags=3)
        rejections += bt.tests.loc["Z2", "p_sim"] < 0.05
    assert rejections / reps < 0.14


def test_fat_tails_caught_by_severity_tests():
    r, var, es = _normal_model(t=1500, seed=4, truth="t3")
    bt = eb.es_backtest(r, var, es, n_sim=1000)
    assert bt.tests.loc["Z1", "statistic"] < -0.2
    assert bt.tests.loc["Z1", "p_sim"] < 0.01
    assert bt.tests.loc["Z3", "p_sim"] < 0.01
    assert bt.tests.loc["severity mean", "p_value"] < 0.05


def test_understated_var_caught_by_z2_and_de():
    r, var, es = _normal_model(t=1000, seed=5, var_mult=0.7)
    bt = eb.es_backtest(r, var, es, n_sim=2000)
    assert bt.tests.loc["Z2", "p_sim"] < 0.01
    assert bt.tests.loc["DE unconditional", "p_value"] < 0.01
    assert bt.traffic_light in ("yellow", "red")
    assert eb.z2_traffic_light(bt.tests.loc["Z2", "statistic"]) in ("yellow", "red")


def test_clustered_violations_caught_by_conditional_test():
    rng = np.random.default_rng(9)
    t = 1500
    regime = (np.arange(t) // 60) % 5 == 0  # one calm-model stretch in five is a crisis
    sig_true = np.where(regime, 0.025, 0.008)
    r = sig_true * rng.standard_normal(t)
    sig_model = np.full(t, np.sqrt(np.mean(sig_true**2)))  # unconditional vol model
    var = sig_model * Q
    bt = eb.es_backtest(r, var, eb.implied_es(var, ALPHA), n_sim=500)
    assert bt.tests.loc["DE conditional C(5)", "p_value"] < 0.01


def test_user_pit_and_validation():
    r, var, es = _normal_model(t=300)
    u = stats.norm.cdf(r / (var / Q))
    bt = eb.es_backtest(r, var, es, pit=u, n_sim=200)
    bt_family = eb.es_backtest(r, var, es, n_sim=200)
    assert bt.pit_source == "user"
    assert bt.tests.loc["Z3", "statistic"] == pytest.approx(
        bt_family.tests.loc["Z3", "statistic"]
    )
    with pytest.raises(ValueError):
        eb.es_backtest(r, var, es, pit=np.full(len(r), 1.5))
    with pytest.raises(ValueError):
        eb.es_backtest(r, var, es, pit=np.ones(10))


def test_input_validation():
    r = np.random.default_rng(0).standard_normal(100) * 0.01
    with pytest.raises(ValueError, match="positive"):
        eb.es_backtest(r, -0.02, 0.03)
    with pytest.raises(ValueError, match=">= var"):
        eb.es_backtest(r, 0.02, 0.01)
    with pytest.raises(ValueError):
        eb.es_backtest(r, 0.02, 0.03, alpha=0.7)
    with pytest.raises(ValueError):
        eb.es_backtest(r, np.full(50, 0.02), 0.03)
    with pytest.raises(ValueError):
        eb.es_backtest(pd.DataFrame({"a": r, "b": r}), 0.02, 0.03)


def test_series_alignment_drops_missing_forecasts():
    r, var, es = _normal_model(t=300)
    var = var.copy()
    var.iloc[:20] = np.nan
    bt = eb.es_backtest(r, var, es, n_sim=0)
    assert bt.n == 280
    assert np.isnan(bt.tests.loc["Z2", "p_sim"])
    assert bt.traffic_light == "n/a"


def test_es_consistency_warning():
    r, var, es = _normal_model(t=300)
    bt = eb.es_backtest(r, var, es * 1.3, n_sim=100)
    assert bt.es_consistency == pytest.approx(1.3)
    assert "warning" in bt.summary()


def test_rolling_z2_matches_full_window():
    r, var, es = _normal_model(t=400)
    bt = eb.es_backtest(r, var, es, n_sim=0)
    roll = bt.rolling_z2(100)
    assert roll.iloc[:99].isna().all()
    tail = slice(-100, None)
    assert roll.iloc[-1] == pytest.approx(
        eb.acerbi_szekely_z2(r.iloc[tail], var.iloc[tail], es.iloc[tail], ALPHA)
    )
    with pytest.raises(ValueError):
        bt.rolling_z2(1000)


def test_du_escanciano_function_matches_backtest():
    r, var, es = _normal_model(t=500)
    de = eb.du_escanciano_tests(r, var, ALPHA, lags=4)
    bt = eb.es_backtest(r, var, es, n_sim=0, lags=4)
    assert de.loc["DE unconditional", "statistic"] == pytest.approx(
        bt.tests.loc["DE unconditional", "statistic"]
    )
    assert de.loc["DE conditional C(4)", "p_value"] == pytest.approx(
        bt.tests.loc["DE conditional C(4)", "p_value"]
    )
    assert eb.acerbi_szekely_z3(r, var, ALPHA) == pytest.approx(
        bt.tests.loc["Z3", "statistic"]
    )


def test_fixed_traffic_light():
    assert eb.z2_traffic_light(-0.5) == "green"
    assert eb.z2_traffic_light(-1.0) == "yellow"
    assert eb.z2_traffic_light(-2.0) == "red"
    assert eb.z2_traffic_light(np.nan) == "n/a"
    with pytest.raises(ValueError):
        eb.z2_traffic_light(-1.0, alpha=0.01)


def test_t_null_family():
    rng = np.random.default_rng(2)
    df = 4
    t = 800
    r = rng.standard_t(df, t) * 0.01
    var = np.full(t, -stats.t.ppf(ALPHA, df) * 0.01)
    es = eb.implied_es(var, ALPHA, "t", df)
    bt = eb.es_backtest(r, var, es, dist="t", df=df, n_sim=500)
    assert bt.es_consistency == pytest.approx(1.0)
    assert bt.tests.loc["Z2", "p_sim"] > 0.05
    assert bt.summary()["null"] == "t(4)"


# ---------------------------------------------------------------- comparative


def test_fz0_prefers_true_model():
    r, var, es = _normal_model(t=3000, seed=11, truth="t3")
    df = 3
    sig = var / Q
    # true quantile/ES of unit-variance t(3) scaled by sig
    v_true = sig * -stats.t.ppf(ALPHA, df) / np.sqrt(3)
    e_true = eb.implied_es(v_true, ALPHA, "t", df)
    true_loss = eb.fz0_loss(r, v_true, e_true).mean()
    wrong_loss = eb.fz0_loss(r, var, es).mean()
    assert true_loss < wrong_loss
    table = eb.compare_es_models(
        r, {"normal": (var, es), "t3": (v_true, e_true)}, n_sim=200
    )
    assert table.attrs["benchmark"] == "normal"
    assert table.loc["t3", "rank"] == 1
    assert table.loc["t3", "dm_stat"] < 0
    assert np.isnan(table.loc["normal", "dm_stat"])
    own = eb.compare_es_models(
        r, {"normal": (var, es), "t3": (v_true, e_true, "t", df)}, n_sim=200
    )
    assert own.loc["t3", "null"] == "t(3)"
    assert own.loc["t3", "fz0_mean"] == pytest.approx(table.loc["t3", "fz0_mean"])
    with pytest.raises(ValueError):
        eb.compare_es_models(r, {"bad": (var, es, "t")})
    with pytest.raises(KeyError):
        eb.compare_es_models(r, {"a": (var, es)}, benchmark="b")
    with pytest.raises(ValueError):
        eb.compare_es_models(r, {})


def test_fz0_hand_value():
    # r = -0.03, VaR 0.02, ES 0.025, alpha 0.1: v=-0.02, e=-0.025
    loss = eb.fz0_loss([-0.03], 0.02, 0.025, alpha=0.1).iloc[0]
    expected = -(-0.02 + 0.03) / (0.1 * -0.025) + (-0.02 / -0.025) + np.log(0.025) - 1
    assert loss == pytest.approx(expected)


# ---------------------------------------------------------------- plots


def test_plots_and_dashboard():
    r, var, es = _normal_model(t=600, seed=5, var_mult=0.8)
    bt = eb.es_backtest(r, var, es, n_sim=300)
    for fn in (eb.es_backtest_plot, eb.cumulative_violation_plot):
        fig, ax = fn(bt)
        assert ax.has_data()
    fig, ax = eb.rolling_z2_plot(bt, window=250)
    assert ax.lines
    for stat in ("Z1", "Z2", "Z3"):
        fig, ax = eb.null_distribution_plot(bt, stat)
        assert ax.patches
    with pytest.raises(ValueError):
        eb.null_distribution_plot(bt, "Z9")
    fig, bt2 = eb.es_backtest_dashboard(r, var, es, n_sim=200)
    assert len(fig.axes) == 4
    assert isinstance(bt2, eb.ESBacktest)


def test_dashboard_without_simulation_or_window():
    r, var, es = _normal_model(t=120)
    fig, bt = eb.es_backtest_dashboard(r, var, es, n_sim=0, window=250)
    assert len(fig.axes) == 4
    with pytest.raises(ValueError):
        eb.null_distribution_plot(bt, "Z2")
