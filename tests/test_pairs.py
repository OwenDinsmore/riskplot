"""Tests for riskplot.charts.pairs."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import pairs as pr  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def make_pair(n=1200, phi=0.95, beta=0.8, seed=0, spread_sd=0.01):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    lx = np.log(50) + np.cumsum(rng.normal(0, 0.01, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, spread_sd)
    ly = 0.2 + beta * lx + s
    return (
        pd.Series(np.exp(ly), idx, name="A"),
        pd.Series(np.exp(lx), idx, name="B"),
        s,
    )


def random_walk(n, seed, start=50.0):
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0, 0.01, n)))


# -- critical values / null -------------------------------------------------


def test_mackinnon_matches_simulated_null():
    null = pr.eg_null_distribution(400, n_sim=6000, seed=1)
    cv = pr.mackinnon_critical_values(400)
    for lvl in (0.05, 0.10):
        assert abs(np.quantile(null, lvl) - cv[lvl]) < 0.12
    assert cv[0.01] < cv[0.05] < cv[0.10]


def test_both_directions_null_is_more_negative():
    one = pr.eg_null_distribution(300, n_sim=3000, seed=2)
    both = pr.eg_null_distribution(300, n_sim=3000, both_directions=True, seed=2)
    assert np.quantile(both, 0.05) < np.quantile(one, 0.05)
    assert np.all(np.diff(both) >= 0)


def test_mackinnon_rejects_tiny_samples():
    with pytest.raises(ValueError):
        pr.mackinnon_critical_values(5)


# -- ADF ----------------------------------------------------------------------


def test_adf_white_noise_vs_random_walk():
    rng = np.random.default_rng(3)
    wn = rng.standard_normal(500)
    rw = np.cumsum(rng.standard_normal(500))
    assert pr.adf_test(wn).stat < -10
    assert pr.adf_test(rw).stat > -2.5


def test_adf_fixed_lags_and_autolag_choice():
    rng = np.random.default_rng(4)
    e = rng.standard_normal(600)
    # AR(2) in differences: needs augmentation
    d = np.zeros(600)
    for t in range(2, 600):
        d[t] = 0.6 * d[t - 1] - 0.3 * d[t - 2] + e[t]
    s = np.zeros(600)
    for t in range(1, 600):
        s[t] = 0.9 * s[t - 1] + d[t]
    assert pr.adf_test(s, lags=3).lags == 3
    assert pr.adf_test(s, autolag="aic").lags >= 1
    assert pr.adf_test(s, autolag="bic").lags >= 1
    with pytest.raises(ValueError):
        pr.adf_test(s, autolag="hqic")
    with pytest.raises(ValueError):
        pr.adf_test(s, lags=-1)


# -- half-life ----------------------------------------------------------------


def test_half_life_recovers_ar1():
    rng = np.random.default_rng(5)
    s = np.zeros(5000)
    for t in range(1, 5000):
        s[t] = 0.95 * s[t - 1] + rng.normal(0, 1)
    hl = pr.half_life(s)
    true = np.log(0.5) / np.log(0.95)
    lo, hi = hl.half_life_ci
    assert lo < true < hi
    assert abs(hl.phi - 0.95) < 0.01
    assert hl.mean_reverting
    assert abs(hl.sigma_eq - 1 / np.sqrt(1 - 0.95**2)) < 0.3
    assert hl.kappa == pytest.approx(-np.log(hl.phi))


def test_half_life_explosive_is_infinite():
    s = 1.01 ** np.arange(200)
    hl = pr.half_life(s)
    assert hl.half_life == np.inf
    assert not hl.mean_reverting
    assert hl.sigma_eq == np.inf


# -- Engle-Granger ------------------------------------------------------------


def test_engle_granger_detects_cointegration():
    y, x, _ = make_pair()
    eg = pr.engle_granger(y, x, log=True, n_sim=999, seed=1)
    assert eg.cointegrated
    assert eg.pvalue < 0.01
    assert abs(eg.hedge_ratio - 0.8) < 0.1
    assert eg.stat < eg.critical_values[0.01]
    assert 8 < eg.half_life.half_life < 25
    s = eg.summary()
    assert s["y"] == "A" and s["x"] == "B" and bool(s["cointegrated"])
    assert eg.zscore.std() == pytest.approx(1.0)


def test_engle_granger_independent_walks_mostly_not_cointegrated():
    null = pr.eg_null_distribution(500, n_sim=999, seed=0)
    rejects = 0
    for k in range(20):
        a, b = random_walk(500, 100 + k), random_walk(500, 200 + k)
        eg = pr.engle_granger(a, b, log=True, null=null)
        rejects += eg.cointegrated
        assert 0 < eg.pvalue <= 1
    assert rejects <= 4


def test_engle_granger_without_simulation_uses_critical_value():
    y, x, _ = make_pair()
    eg = pr.engle_granger(y, x, log=True)
    assert np.isnan(eg.pvalue)
    assert eg.cointegrated == (eg.stat < eg.critical_values[0.05])


def test_inputs_arrays_alignment_and_validation():
    y, x, _ = make_pair(n=300)
    eg = pr.engle_granger(y.to_numpy(), x.to_numpy(), log=True)
    assert eg.nobs == 300
    # index alignment: drop a few rows of x
    eg2 = pr.engle_granger(y, x.iloc[10:], log=True)
    assert eg2.nobs == 290
    with pytest.raises(ValueError):
        pr.engle_granger(y.to_numpy(), x.to_numpy()[:-1])
    with pytest.raises(ValueError):
        pr.engle_granger(y - 1000, x, log=True)
    with pytest.raises(ValueError):
        pr.engle_granger(y.iloc[:10], x.iloc[:10])


# -- hedge ratios ------------------------------------------------------------


def test_rolling_hedge_ratio_matches_polyfit():
    y, x, _ = make_pair(n=300)
    r = pr.rolling_hedge_ratio(y, x, window=60, log=True)
    ly, lx = np.log(y), np.log(x)
    b, a = np.polyfit(lx.iloc[140:200], ly.iloc[140:200], 1)
    assert r["beta"].iloc[199] == pytest.approx(b, rel=1e-6)
    assert r["alpha"].iloc[199] == pytest.approx(a, rel=1e-6)
    assert r["beta"].iloc[:59].isna().all()


def test_kalman_is_point_in_time_and_tracks_beta():
    y, x, _ = make_pair(n=1000)
    full = pr.kalman_hedge_ratio(y, x, log=True, burn_in=100)
    cut = pr.kalman_hedge_ratio(y.iloc[:600], x.iloc[:600], log=True, burn_in=100)
    pd.testing.assert_frame_equal(full.iloc[:600], cut)
    assert full["zscore"].iloc[:100].isna().all()
    assert abs(full["beta"].iloc[-1] - 0.8) < 0.15
    # the prior used for bar t is the posterior of t-1
    np.testing.assert_allclose(
        full["beta_prior"].iloc[1:].to_numpy(), full["beta"].iloc[:-1].to_numpy()
    )
    with pytest.raises(ValueError):
        pr.kalman_hedge_ratio(y, x, delta=1.5)


def test_kalman_large_delta_absorbs_spread():
    y, x, s = make_pair(n=1000)
    tight = pr.kalman_hedge_ratio(y, x, log=True, burn_in=200, delta=1e-8)
    loose = pr.kalman_hedge_ratio(y, x, log=True, burn_in=200, delta=1e-4)
    c_tight = np.corrcoef(tight["error"].iloc[200:], s[200:])[0, 1]
    c_loose = np.corrcoef(loose["error"].iloc[200:], s[200:])[0, 1]
    assert c_tight > 0.8 > c_loose


# -- stability / screening ----------------------------------------------------


def test_cointegration_stability():
    y, x, _ = make_pair(n=1000, phi=0.9)
    st = pr.cointegration_stability(y, x, window=250, step=50, log=True)
    assert list(st.columns) == [
        "stat",
        "cv_5pct",
        "cointegrated",
        "hedge_ratio",
        "half_life",
        "r_squared",
    ]
    assert st.index[-1] == y.index[-1]
    assert st.attrs["share_cointegrated"] > 0.5
    assert st["cv_5pct"].nunique() == 1
    with pytest.raises(ValueError):
        pr.cointegration_stability(y, x, window=10)


def test_screen_pairs_finds_planted_pair_with_bh():
    y, x, _ = make_pair(n=800)
    prices = pd.DataFrame(
        {
            "C": random_walk(800, 11),
            "A": y.to_numpy(),
            "D": random_walk(800, 12),
            "B": x.to_numpy(),
            "E": random_walk(800, 13),
        },
        index=y.index,
    )
    sc = pr.screen_pairs(prices, n_sim=999, seed=0)
    assert len(sc) == 10 and sc.attrs["n_tests"] == 10
    top = sc.iloc[0]
    assert {top["y"], top["x"]} == {"A", "B"}
    assert top["significant"]
    assert (sc["qvalue"] >= sc["pvalue"] - 1e-12).all()
    assert sc["significant"].sum() <= 2
    assert (sc["stat"] <= sc["stat_reverse"]).all()


def test_screen_pairs_without_simulation_and_validation():
    y, x, _ = make_pair(n=300)
    sc = pr.screen_pairs(pd.DataFrame({"A": y, "B": x}), n_sim=0)
    assert sc["qvalue"].isna().all() and bool(sc["significant"].iloc[0])
    assert pr.screen_pairs(pd.DataFrame({"A": y, "B": x}), min_obs=1000).empty
    with pytest.raises(ValueError):
        pr.screen_pairs(pd.DataFrame({"A": y}))


# -- band rule ----------------------------------------------------------------


def test_zscore_positions_state_machine():
    z = [0, 2.1, 1.5, 0.4, -2.5, -1.0, 0.6, 0, 2.2, 4.5, 3.0, 1.9, 2.3, -0.2]
    pos = pr.zscore_positions(z, entry=2, exit=0.5, stop=4).tolist()
    assert pos == [0, -1, -1, 0, 1, 1, 0, 0, -1, 0, 0, 0, -1, 0]


def test_zscore_positions_no_entry_beyond_stop_and_nan_hold():
    pos = pr.zscore_positions([5, 3, np.nan, 0.1], entry=2, exit=0.5, stop=4)
    # 5: beyond stop -> flat; 3: entry short; NaN holds; 0.1 exits
    assert pos.tolist() == [0, -1, -1, 0]
    with pytest.raises(ValueError):
        pr.zscore_positions([0], entry=1, exit=1)
    with pytest.raises(ValueError):
        pr.zscore_positions([0], entry=2, stop=1.5)


# -- backtest -----------------------------------------------------------------


def test_backtest_profitable_on_cointegrated_pair_and_accounting():
    y, x, _ = make_pair(n=1500)
    bt = pr.backtest_pairs(y, x, lookback=250, cost_bps=5)
    s = bt.summary
    assert s["n_trades"] >= 5
    assert s["total_pnl"] > 0
    # trade P&L (net of entry/exit costs) adds up to the daily P&L
    assert bt.trades["pnl"].sum() == pytest.approx(s["total_pnl"], abs=1e-12)
    assert bt.daily["cost"].sum() == pytest.approx(s["total_cost"])
    expected_cost = (5e-4 * 2 * (1 + bt.trades["hedge_ratio"].abs())).sum()
    assert s["total_cost"] == pytest.approx(expected_cost)
    assert (bt.trades["mae"] <= 0).all()
    assert (bt.trades["holding"] >= 1).all()
    assert bt.daily["position"].iloc[:250].eq(0).all()
    assert bt.daily["zscore"].iloc[:250].isna().all()
    assert bt.daily["drawdown"].max() <= 0


def test_backtest_pnl_uses_lagged_position_and_frozen_beta():
    y, x, _ = make_pair(n=900)
    bt = pr.backtest_pairs(y, x, lookback=200)
    d = bt.daily
    ry, rx = y.pct_change(), x.pct_change()
    held = d["position"].shift(1)
    beta = d["trade_hedge_ratio"].shift(1)
    expect = (held * (ry - beta * rx)).where(held != 0, 0.0).fillna(0.0)
    np.testing.assert_allclose(d["gross_pnl"].to_numpy(), expect.to_numpy())
    for _, tr in bt.trades.iterrows():
        betas = d.loc[tr["entry_date"] : tr["exit_date"], "trade_hedge_ratio"]
        assert betas.iloc[:-1].nunique() == 1


def test_backtest_has_no_lookahead():
    y, x, _ = make_pair(n=1000)
    base = pr.backtest_pairs(y, x, lookback=250)
    y2 = y.copy()
    y2.iloc[700:] *= 1.5  # future shock
    shocked = pr.backtest_pairs(y2, x, lookback=250)
    cols = ["zscore", "hedge_ratio", "position", "gross_pnl"]
    pd.testing.assert_frame_equal(
        base.daily[cols].iloc[:700], shocked.daily[cols].iloc[:700]
    )


def test_backtest_price_mode_kalman_time_stop_and_stop_loss():
    y, x, _ = make_pair(n=1200)
    bp = pr.backtest_pairs(y, x, lookback=250, log=False, cost_bps=1)
    assert bp.params["log"] is False and bp.summary["n_trades"] > 0
    bk = pr.backtest_pairs(y, x, lookback=250, hedge="kalman")
    assert bk.summary["n_trades"] > 0
    bt = pr.backtest_pairs(y, x, lookback=250, max_holding=3)
    assert (bt.trades["holding"] <= 3).all()
    assert (bt.trades["reason"] == "time").any()
    # spread that breaks: after bar 800 y drifts away -> stop-loss fires
    y3 = y.copy()
    y3.iloc[800:] *= np.exp(np.linspace(0, 0.6, len(y3) - 800))
    b3 = pr.backtest_pairs(y3, x, lookback=250, stop=3.0)
    assert (b3.trades["reason"] == "stop").any()


def test_backtest_validation():
    y, x, _ = make_pair(n=300)
    with pytest.raises(ValueError):
        pr.backtest_pairs(y, x, hedge="ewma")
    with pytest.raises(ValueError):
        pr.backtest_pairs(y, x, lookback=10)
    with pytest.raises(ValueError):
        pr.backtest_pairs(y, x, lookback=299)
    with pytest.raises(ValueError):
        pr.backtest_pairs(y, x, lookback=100, entry=1, exit=2)
    with pytest.raises(ValueError):
        pr.backtest_pairs(y, x, lookback=100, stop=1.0)


def test_backtest_no_trades_summary():
    y, x, _ = make_pair(n=500)
    bt = pr.backtest_pairs(y, x, lookback=200, entry=50, exit=0.5, stop=None)
    assert bt.summary["n_trades"] == 0
    assert np.isnan(bt.summary["hit_rate"])
    assert bt.summary["total_pnl"] == 0
    fig, ax = pr.trade_distribution_plot(bt)
    assert ax is not None


# -- plots ----------------------------------------------------------------------


def test_plots_render():
    y, x, _ = make_pair(n=900)
    bt = pr.backtest_pairs(y, x, lookback=250, max_holding=40)
    st = pr.cointegration_stability(y, x, window=250, step=50, log=True)
    fig, ax = pr.spread_plot(bt)
    assert ax.get_ylabel().startswith("spread")
    fig, ax = pr.hedge_ratio_plot(y, x, window=120)
    assert len(ax.lines) == 3
    fig, ax = pr.stability_plot(st)
    assert "windows reject" in ax.get_title()
    fig, ax = pr.pairs_pnl_plot(bt)
    assert "trades" in ax.get_title()
    fig, ax = pr.trade_distribution_plot(bt)
    assert ax.get_xlabel().startswith("holding")
    fig = pr.pairs_dashboard(bt, st)
    assert len(fig.axes) == 4
    fig = pr.pairs_dashboard(bt)
    assert len(fig.axes) == 4
