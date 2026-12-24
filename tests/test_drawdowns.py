"""Tests for riskplot.charts.drawdowns."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import drawdowns as dd  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _prices_to_returns(prices):
    p = np.asarray(prices, dtype=float)
    return np.r_[p[0] - 1.0, p[1:] / p[:-1] - 1.0]


# wealth path 1 -> 1.1 -> 0.99 -> 0.88 -> 1.1 -> 1.21 -> 0.968 -> 1.089
WEALTH = [1.1, 0.99, 0.88, 1.1, 1.21, 0.968, 1.089]
RET = _prices_to_returns(WEALTH)


@pytest.fixture
def daily():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=1500)
    return pd.Series(rng.normal(0.0005, 0.01, 1500), index=idx, name="fund")


# ---------------------------------------------------------------------------
# drawdown_series / episodes
# ---------------------------------------------------------------------------


def test_drawdown_series_hand_example():
    ds = dd.drawdown_series(RET)
    np.testing.assert_allclose(ds["wealth"], WEALTH)
    np.testing.assert_allclose(ds["peak"], [1.1, 1.1, 1.1, 1.1, 1.21, 1.21, 1.21])
    np.testing.assert_allclose(
        ds["drawdown"], [0, 0.1, 0.2, 0, 0, 0.2, 0.1], atol=1e-12
    )
    assert ds["underwater"].tolist() == [0, 1, 2, 0, 0, 1, 2]


def test_first_period_loss_is_a_drawdown():
    ds = dd.drawdown_series([-0.1, 0.05])
    assert ds["drawdown"].iloc[0] == pytest.approx(0.1)
    assert ds["peak"].iloc[0] == 1.0
    ep = dd.drawdown_episodes([-0.1, 0.2])
    assert ep.loc[0, "peak"] is None
    assert ep.loc[0, "to_trough"] == 1
    assert ep.loc[0, "to_recovery"] == 2
    assert bool(ep.loc[0, "recovered"])


def test_episodes_hand_example():
    ep = dd.drawdown_episodes(RET)
    assert len(ep) == 2
    # equal depths: stable order keeps chronological order
    first, second = ep.iloc[0], ep.iloc[1]
    assert first["depth"] == pytest.approx(0.2)
    assert (first["peak"], first["trough"], first["recovery"]) == (0, 2, 3)
    assert first["to_trough"] == 2 and first["to_recovery"] == 3
    assert first["recovery_time"] == 1 and first["recovered"]
    assert second["depth"] == pytest.approx(0.2)
    assert (second["peak"], second["trough"]) == (4, 5)
    assert second["recovery"] is None and not second["recovered"]
    assert np.isnan(second["to_recovery"])


def test_episodes_datetime_index_and_filters(daily):
    ep = dd.drawdown_episodes(daily)
    assert ep["depth"].is_monotonic_decreasing
    assert pd.api.types.is_datetime64_any_dtype(ep["trough"])
    assert (ep["trough"] >= ep["peak"].fillna(daily.index[0])).all()
    rec = ep[ep["recovered"]]
    assert (rec["recovery"] > rec["trough"]).all()
    assert len(dd.drawdown_episodes(daily, top_n=3)) == 3
    deep = dd.drawdown_episodes(daily, min_depth=0.05)
    assert (deep["depth"] >= 0.05).all()
    # max episode depth equals the max drawdown
    assert ep["depth"].max() == pytest.approx(
        dd.drawdown_series(daily)["drawdown"].max()
    )


def test_monotone_up_has_no_episodes():
    ep = dd.drawdown_episodes(np.full(20, 0.01))
    assert ep.empty
    st = dd.drawdown_stats(np.full(20, 0.01))
    assert st.loc["max_drawdown", "series"] == 0
    assert st.loc["longest_drawdown", "series"] == 0
    assert st.loc["n_episodes", "series"] == 0


def test_prices_kind_matches_returns():
    prices = pd.Series([100, 110, 99, 88, 110, 121, 96.8, 108.9])
    a = dd.drawdown_series(prices, kind="prices")
    np.testing.assert_allclose(
        a["drawdown"].iloc[1:], dd.drawdown_series(RET)["drawdown"]
    )
    assert a["drawdown"].iloc[0] == 0
    ep = dd.drawdown_episodes(prices, kind="prices")
    assert ep.iloc[0]["peak"] == 1  # the 110 print, by label


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------


def test_stats_hand_example():
    st = dd.drawdown_stats(RET, alpha=0.8)["series"]
    d = np.array([0, 0.1, 0.2, 0, 0, 0.2, 0.1])
    assert st["max_drawdown"] == pytest.approx(0.2)
    assert st["ulcer_index"] == pytest.approx(np.sqrt(np.mean(d**2)))
    assert st["pain_index"] == pytest.approx(d.mean())
    assert st["time_underwater"] == pytest.approx(4 / 7)
    assert st["n_episodes"] == 2
    assert st["avg_episode_depth"] == pytest.approx(0.2)
    assert st["longest_drawdown"] == 3  # recovered episode 3 > open episode 2
    assert st["longest_recovery"] == 1
    assert st["current_drawdown"] == pytest.approx(0.1)
    assert st["current_underwater"] == 2
    # worst 20% of 7 points = 1.4 points: (0.2 + 0.4 * 0.2) / 1.4 = 0.2
    assert st["cdar_0.8"] == pytest.approx(0.2)
    assert st["dar_0.8"] == pytest.approx(0.2)


def test_cdar_interpolates_between_order_statistics():
    x = np.arange(10, dtype=float)  # worst 25% = 9, 8 and half of 7
    assert dd._tail_mean(x, 0.75) == pytest.approx((9 + 8 + 0.5 * 7) / 2.5)
    assert dd._tail_mean(x, 0.9) == pytest.approx(9)
    # tail mean is >= quantile and <= max
    rng = np.random.default_rng(0)
    y = rng.random(101)
    for a in (0.5, 0.9, 0.99):
        assert np.quantile(y, a) - 1e-12 <= dd._tail_mean(y, a) <= y.max()


def test_open_episode_longest(daily):
    r = pd.concat(
        [daily, pd.Series(-0.001, index=pd.bdate_range("2021-01-01", periods=400))]
    )
    st = dd.drawdown_stats(r).iloc[:, 0]
    ds = dd.drawdown_series(r)
    assert st["current_underwater"] == ds["underwater"].iloc[-1] >= 400
    assert st["longest_drawdown"] >= st["current_underwater"]


def test_stats_frame_multiple_columns(daily):
    frame = pd.DataFrame({"a": daily, "b": daily * 2})
    st = dd.drawdown_stats(frame)
    assert list(st.columns) == ["a", "b"]
    assert st.loc["max_drawdown", "b"] > st.loc["max_drawdown", "a"]
    assert "cdar_0.95" in st.index
    # 2-D arrays work too
    st2 = dd.drawdown_stats(frame.to_numpy())
    np.testing.assert_allclose(
        st2.loc["max_drawdown"].to_numpy(dtype=float),
        st.loc["max_drawdown"].to_numpy(dtype=float),
    )


@pytest.mark.parametrize(
    "bad, kw",
    [
        ([0.1, -1.0], {}),
        ([100, 0, 10], {"kind": "prices"}),
        ([0.1], {"kind": "levels"}),
        (np.zeros((3, 3, 1)), {}),
    ],
)
def test_input_validation(bad, kw):
    with pytest.raises(ValueError):
        dd.drawdown_series(bad, **kw)


def test_stats_bad_alpha():
    with pytest.raises(ValueError):
        dd.drawdown_stats(RET, alpha=1.0)


def test_nans_dropped():
    r = np.r_[RET[:3], np.nan, RET[3:]]
    np.testing.assert_allclose(
        dd.drawdown_series(r)["drawdown"].to_numpy(),
        dd.drawdown_series(RET)["drawdown"].to_numpy(),
    )


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------


def test_stationary_bootstrap_indices():
    rng = np.random.default_rng(1)
    idx = dd._stationary_bootstrap_idx(50, 2000, 20, block=10, rng=rng)
    assert idx.shape == (20, 2000)
    assert idx.min() >= 0 and idx.max() < 50
    cont = np.mean(np.diff(idx, axis=1) % 50 == 1)
    assert cont == pytest.approx(0.9, abs=0.02)  # P(continue block) = 1 - 1/block


def test_path_drawdowns_matches_series():
    d, since = dd._path_drawdowns(np.vstack([RET, RET * 0.5]))
    np.testing.assert_allclose(d[0], dd.drawdown_series(RET)["drawdown"])
    assert since[0].tolist() == [0, 1, 2, 0, 0, 1, 2]


def test_simulation_shapes_and_reproducible(daily):
    a = dd.simulate_drawdowns(daily, horizon=252, n_sims=500, seed=3)
    b = dd.simulate_drawdowns(daily, horizon=252, n_sims=500, seed=3)
    np.testing.assert_array_equal(a.max_drawdown, b.max_drawdown)
    assert a.n_sims == 500 and a.horizon == 252
    assert a.block == pytest.approx(1500 ** (1 / 3))
    assert (a.max_drawdown >= a.final_drawdown).all()
    assert (a.longest_underwater <= 252).all()
    assert 0 <= a.observed_percentile <= 1
    lo, hi = a.prob_exceeds_ci(0.1)
    assert lo <= a.prob_exceeds(0.1) <= hi
    assert a.limit_for_probability(0.05) == pytest.approx(a.quantile(0.95))
    s = a.summary(limits=(0.05,))
    assert "prob_mdd_gt_0.05" in s.index


def test_longer_horizon_deeper_drawdowns(daily):
    short = dd.simulate_drawdowns(daily, horizon=63, n_sims=1000, method="iid", seed=0)
    long = dd.simulate_drawdowns(daily, horizon=756, n_sims=1000, method="iid", seed=0)
    assert np.median(long.max_drawdown) > np.median(short.max_drawdown)
    assert long.prob_exceeds(0.1) > short.prob_exceeds(0.1)


def test_normal_matches_brownian_expected_mdd():
    # zero-drift log-normal: E[MDD in log terms] ~ sqrt(pi/2) sigma sqrt(T)
    # minus the discrete-monitoring correction 0.5826 sigma (Broadie et al.)
    sigma, T = 0.01, 400
    rng = np.random.default_rng(11)
    lr = rng.normal(0, sigma, 4000)
    r = np.expm1(lr - lr.mean())  # zero log drift sample
    sim = dd.simulate_drawdowns(r, horizon=T, n_sims=4000, method="normal", seed=5)
    s = np.log1p(r).std(ddof=1)
    mdd_log = -np.log1p(-sim.max_drawdown)
    expected = np.sqrt(np.pi / 2) * s * np.sqrt(T) - 0.5826 * s
    # simple-return mean matching adds a small log drift; allow 5%
    assert mdd_log.mean() == pytest.approx(expected, rel=0.05)


def test_block_bootstrap_flags_clustered_drawdown():
    # a calm history with one sustained crash: iid resampling breaks up the
    # crash, so the realised MDD sits in the far right tail; the block
    # bootstrap keeps runs together and finds it less extreme.
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.005, 1000)
    r[500:560] = -0.006 + rng.normal(0, 0.002, 60)
    iid = dd.simulate_drawdowns(r, n_sims=1000, method="iid", seed=1)
    blk = dd.simulate_drawdowns(r, n_sims=1000, method="block", block=60, seed=1)
    assert iid.observed_percentile > 0.95
    assert blk.observed_percentile < iid.observed_percentile
    assert np.median(blk.max_drawdown) > np.median(iid.max_drawdown)


def test_compare_history_separate_run(daily):
    sim = dd.simulate_drawdowns(daily, horizon=100, n_sims=200, seed=0)
    assert np.isfinite(sim.observed_percentile)
    sim2 = dd.simulate_drawdowns(
        daily, horizon=100, n_sims=200, seed=0, compare_history=False
    )
    assert np.isnan(sim2.observed_percentile)


def test_simulation_prices_kind():
    prices = 100 * np.cumprod(1 + np.random.default_rng(4).normal(0, 0.01, 300))
    sim = dd.simulate_drawdowns(prices, kind="prices", n_sims=200, seed=0)
    assert sim.n_obs == 299 and sim.horizon == 299


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "garch"},
        {"n_sims": 10},
        {"horizon": 0},
        {"block": 0.5},
    ],
)
def test_simulation_validation(daily, kw):
    with pytest.raises(ValueError):
        dd.simulate_drawdowns(daily, **kw)


def test_simulation_needs_history():
    with pytest.raises(ValueError):
        dd.simulate_drawdowns(np.zeros(5))


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def test_underwater_plot(daily):
    fig, (ax_w, ax_d) = dd.underwater_plot(daily, top_n=3)
    assert ax_d.get_ylim()[0] < 0
    assert len(ax_d.texts) == 3
    fig2, ax = plt.subplots()
    f, a = dd.underwater_plot(RET, ax=ax, top_n=0)
    assert a is ax and f is fig2


def test_episodes_plot(daily):
    fig, ax = dd.drawdown_episodes_plot(daily, top_n=5)
    assert len(ax.patches) == 5
    _, ax2 = dd.drawdown_episodes_plot(np.full(10, 0.01))
    assert ax2.texts[0].get_text() == "no drawdowns"
    _, ax3 = dd.drawdown_episodes_plot(RET)  # includes an open (hatched) episode
    assert any(p.get_hatch() == "//" for p in ax3.patches)


def test_distribution_plot_and_dashboard(daily):
    sim = dd.simulate_drawdowns(daily, n_sims=300, seed=0)
    fig, ax = dd.max_drawdown_distribution_plot(sim, limit=0.15)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any(t.startswith("limit 15%") for t in labels)
    assert any(t.startswith("realised") for t in labels)
    fig, sim2 = dd.drawdown_dashboard(daily, limit=0.2, n_sims=300, seed=0)
    assert len(fig.axes) == 3
    assert isinstance(sim2, dd.DrawdownSimulation)
