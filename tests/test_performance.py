"""Tests for riskplot.charts.performance."""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts.performance import (  # noqa: E402
    DeflatedSharpe,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    infer_periods_per_year,
    min_track_record_length,
    performance_metrics,
    performance_scorecard_plot,
    probabilistic_sharpe_ratio,
    rolling_ratio_plot,
    rolling_ratios,
    sharpe_confidence_plot,
    sharpe_ratio,
    sharpe_standard_error,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _daily(values, start="2020-01-01", name=None):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, name=name)


def _monthly(values, name=None):
    idx = pd.date_range("2010-01-31", periods=len(values), freq="ME")
    return pd.Series(values, index=idx, name=name)


# ---------------------------------------------------------------------------
# Frequency inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "freq,expected",
    [("B", 252), ("D", 252), ("W-FRI", 52), ("ME", 12), ("QE", 4), ("YE", 1)],
)
def test_infer_periods_per_year(freq, expected):
    idx = pd.date_range("2015-01-01", periods=40, freq=freq)
    assert infer_periods_per_year(idx) == expected


def test_infer_periods_per_year_rejects_non_dates():
    with pytest.raises(ValueError, match="periods_per_year"):
        sharpe_ratio(pd.Series([0.01, -0.02, 0.03], index=["a", "b", "c"]))
    with pytest.raises(ValueError, match="two timestamps"):
        infer_periods_per_year(pd.DatetimeIndex(["2020-01-01"]))


def test_explicit_periods_per_year_works_without_dates():
    x = np.array([0.01, -0.005, 0.02, 0.0, 0.004])
    expected = x.mean() / x.std(ddof=1) * math.sqrt(12)
    assert sharpe_ratio(x, periods_per_year=12) == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Sharpe, SE, PSR, MinTRL
# ---------------------------------------------------------------------------


def test_sharpe_matches_hand_computation_with_risk_free():
    rng = np.random.default_rng(0)
    r = _monthly(rng.normal(0.01, 0.04, 120))
    rf_annual = 0.03
    rf_m = 1.03 ** (1 / 12) - 1
    ex = r - rf_m
    expected = ex.mean() / ex.std(ddof=1) * math.sqrt(12)
    assert sharpe_ratio(r, risk_free=rf_annual) == pytest.approx(expected)
    # per-period Series risk-free
    rf_series = pd.Series(rf_m, index=r.index)
    assert sharpe_ratio(r, risk_free=rf_series) == pytest.approx(expected)
    # not annualised
    assert sharpe_ratio(r, risk_free=rf_annual, annualize=False) == pytest.approx(
        expected / math.sqrt(12)
    )


def test_dataframe_returns_series_by_strategy():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        rng.normal(0.0005, 0.01, (300, 3)),
        index=pd.bdate_range("2021-01-01", periods=300),
        columns=["a", "b", "c"],
    )
    out = sharpe_ratio(df)
    assert list(out.index) == ["a", "b", "c"]
    assert out["b"] == pytest.approx(sharpe_ratio(df["b"]))


def test_constant_returns_give_nan_not_inf():
    r = _monthly([0.01] * 24)
    assert np.isnan(sharpe_ratio(r))
    assert np.isnan(probabilistic_sharpe_ratio(r))
    assert np.isnan(sharpe_standard_error(r))


def test_rejects_percent_inputs_and_duplicate_columns():
    with pytest.raises(ValueError, match="-100%"):
        sharpe_ratio(_monthly([5.0, -150.0, 3.0]))
    df = pd.DataFrame([[0.1, 0.2], [0.0, 0.1], [0.05, -0.1]], columns=["a", "a"])
    with pytest.raises(ValueError, match="unique"):
        sharpe_ratio(df, periods_per_year=12)


def test_psr_normal_case_matches_closed_form():
    rng = np.random.default_rng(2)
    x = rng.normal(0.001, 0.01, 1000)
    r = _daily(x)
    sr = x.mean() / x.std(ddof=1)
    g3 = stats.skew(x)
    g4 = stats.kurtosis(x, fisher=False)
    z = sr * math.sqrt(999) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    assert probabilistic_sharpe_ratio(r) == pytest.approx(stats.norm.cdf(z))
    # higher benchmark -> lower probability
    assert probabilistic_sharpe_ratio(r, sr_benchmark=1.0) < probabilistic_sharpe_ratio(
        r
    )


def test_psr_is_calibrated_under_the_null():
    # True Sharpe = 0 with fat-tailed (t5) returns: PSR > 95% should occur ~5%.
    rng = np.random.default_rng(3)
    n_sims, n = 2000, 250
    hits = 0
    for _ in range(n_sims):
        x = rng.standard_t(5, n) * 0.01
        psr = probabilistic_sharpe_ratio(x, periods_per_year=252)
        hits += psr > 0.95
    rate = hits / n_sims
    assert 0.03 < rate < 0.075


def test_sharpe_se_matches_simulated_dispersion_for_skewed_returns():
    # Skewed, fat-tailed returns: the non-normal SE should match the spread of
    # Sharpe estimates across samples much better than the iid-normal one.
    rng = np.random.default_rng(4)
    n = 500

    def draw():
        return 0.004 + 0.02 * (rng.lognormal(0, 0.8, n) - math.exp(0.32))

    srs, ses = [], []
    for _ in range(1500):
        x = draw()
        srs.append(sharpe_ratio(x, periods_per_year=1))
        ses.append(sharpe_standard_error(x, periods_per_year=1))
    empirical = np.std(srs)
    assert np.median(ses) == pytest.approx(empirical, rel=0.15)


def test_min_track_record_length_round_trip():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0008, 0.01, 2000)
    r = _daily(x)
    mtrl = min_track_record_length(r, confidence=0.95)
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    var_term = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    # PSR at exactly MinTRL observations (same moments) equals the confidence.
    z = sr * math.sqrt(mtrl - 1) / math.sqrt(var_term)
    assert stats.norm.cdf(z) == pytest.approx(0.95)
    # negative Sharpe can never beat 0
    assert min_track_record_length(-r) == math.inf
    with pytest.raises(ValueError):
        min_track_record_length(r, confidence=1.0)


# ---------------------------------------------------------------------------
# Deflated Sharpe
# ---------------------------------------------------------------------------


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(6)
    n_trials, sd = 100, 0.3
    sims = rng.normal(0, sd, (20000, n_trials)).max(axis=1)
    assert expected_max_sharpe(n_trials, sd**2) == pytest.approx(sims.mean(), rel=0.02)
    assert expected_max_sharpe(1, 0.5) == 0.0
    assert expected_max_sharpe(10, 0.0, sr_mean=0.2) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        expected_max_sharpe(0, 1.0)


def test_deflated_sharpe_rejects_best_of_noise():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        rng.normal(0, 0.01, (504, 200)),
        index=pd.bdate_range("2020-01-01", periods=504),
        columns=[f"v{i}" for i in range(200)],
    )
    res = deflated_sharpe_ratio(df)
    assert isinstance(res, DeflatedSharpe)
    assert res.n_trials == 200
    assert res.psr > 0.95  # naive test says "skill"
    assert res.dsr < 0.95  # deflated test does not
    assert not res.passed()
    assert res.hurdle > 1.0
    assert res.sharpe == pytest.approx(res.sharpe_by_trial.max())
    assert "Best of 200" in res.summary()


def test_deflated_sharpe_false_positive_rate_is_controlled():
    rng = np.random.default_rng(8)
    passes = 0
    reps = 150
    for _ in range(reps):
        df = pd.DataFrame(rng.normal(0, 0.01, (252, 30)))
        passes += deflated_sharpe_ratio(df, periods_per_year=252).passed(0.95)
    assert passes / reps <= 0.08


def test_deflated_sharpe_keeps_a_real_edge():
    rng = np.random.default_rng(9)
    noise = rng.normal(0, 0.01, (1260, 20))
    noise[:, 0] += 0.0015  # ~2.4 annual Sharpe over 5 years
    res = deflated_sharpe_ratio(pd.DataFrame(noise), periods_per_year=252)
    assert res.strategy == "0"
    assert res.passed()


def test_deflated_sharpe_single_series_needs_sr_std():
    r = _daily(np.random.default_rng(10).normal(0.0005, 0.01, 500))
    with pytest.raises(ValueError, match="sr_std"):
        deflated_sharpe_ratio(r, n_trials=50)
    res = deflated_sharpe_ratio(r, n_trials=50, sr_std=0.7)
    assert res.hurdle == pytest.approx(expected_max_sharpe(50, 0.49), rel=1e-9)
    assert res.dsr < res.psr
    # a single trial: deflated == plain PSR
    one = deflated_sharpe_ratio(r, n_trials=1)
    assert one.dsr == pytest.approx(one.psr)


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def test_performance_metrics_hand_checked_values():
    x = np.array([0.10, -0.20, 0.05, 0.10, -0.05, 0.15])
    r = _monthly(x, name="s")
    m = performance_metrics(r)
    row = m.loc["s"]
    growth = np.prod(1 + x)
    assert row["total_return"] == pytest.approx(growth - 1)
    assert row["cagr"] == pytest.approx(growth ** (12 / 6) - 1)
    wealth = np.cumprod(1 + x)
    peak = np.maximum.accumulate(np.r_[1, wealth])[1:]
    assert row["max_drawdown"] == pytest.approx((wealth / peak - 1).min())
    assert row["calmar"] == pytest.approx(row["cagr"] / abs(row["max_drawdown"]))
    dd = math.sqrt(np.mean(np.minimum(x, 0) ** 2))
    assert row["sortino"] == pytest.approx(x.mean() / dd * math.sqrt(12))
    assert row["omega"] == pytest.approx(x[x > 0].sum() / -x[x < 0].sum())
    assert row["hit_rate"] == pytest.approx(4 / 6)
    assert row["worst_period"] == pytest.approx(-0.20)
    assert row["sharpe_lo"] < row["sharpe"] < row["sharpe_hi"]
    assert m.attrs["periods_per_year"] == 12


def test_performance_metrics_drawdown_counts_first_period_loss():
    # Loss in the very first period is a drawdown from the starting capital.
    m = performance_metrics(_monthly([-0.10, 0.05, 0.02], name="s"))
    assert m.loc["s", "max_drawdown"] == pytest.approx(-0.10)


def test_performance_metrics_benchmark_regression():
    rng = np.random.default_rng(11)
    b = _daily(rng.normal(0.0004, 0.01, 750), name="bench")
    a = 0.0002 + 1.3 * b + rng.normal(0, 0.004, 750)
    a.name = "fund"
    m = performance_metrics(a, benchmark=b)
    row = m.loc["fund"]
    assert row["beta"] == pytest.approx(1.3, abs=0.05)
    assert row["alpha"] == pytest.approx(0.0002 * 252, abs=0.04)
    active = a - b
    assert row["tracking_error"] == pytest.approx(active.std() * math.sqrt(252))
    assert row["information_ratio"] == pytest.approx(
        active.mean() / active.std() * math.sqrt(252)
    )
    assert 0.9 < row["correlation"] < 1


def test_performance_metrics_handles_ragged_histories():
    rng = np.random.default_rng(12)
    idx = pd.bdate_range("2020-01-01", periods=400)
    df = pd.DataFrame(rng.normal(0.0003, 0.01, (400, 2)), index=idx, columns=["x", "y"])
    df.loc[idx[:150], "y"] = np.nan
    df.iloc[5, 0] = np.inf
    m = performance_metrics(df)
    assert m.loc["x", "n_periods"] == 399
    assert m.loc["y", "n_periods"] == 250
    assert m.loc["y", "start"] == idx[150]
    short = performance_metrics(
        pd.DataFrame({"z": [0.01, np.nan, np.nan]}, index=idx[:3])
    )
    assert short.loc["z", "n_periods"] == 1
    assert np.isnan(short.loc["z", "sharpe"])


# ---------------------------------------------------------------------------
# Rolling
# ---------------------------------------------------------------------------


def test_rolling_ratios_last_window_matches_full_sample():
    rng = np.random.default_rng(13)
    r = _daily(rng.normal(0.0005, 0.01, 300))
    rr = rolling_ratios(r, window=126)
    tail = r.iloc[-126:]
    assert rr["sharpe"].iloc[-1] == pytest.approx(sharpe_ratio(tail))
    assert rr["volatility"].iloc[-1] == pytest.approx(tail.std() * math.sqrt(252))
    m = performance_metrics(tail.rename("t"))
    assert rr["sortino"].iloc[-1] == pytest.approx(m.loc["t", "sortino"])
    assert rr["sharpe"].iloc[:125].isna().all()
    assert (rr["sharpe_se"].dropna() > 0).all()


def test_rolling_ratios_validation():
    r = _daily(np.zeros(10) + 0.001)
    with pytest.raises(ValueError):
        rolling_ratios(r, window=2)
    with pytest.raises(ValueError):
        rolling_ratios(r, window=5, min_periods=8)
    with pytest.raises(ValueError, match="single"):
        rolling_ratios(pd.DataFrame({"a": r, "b": r}), window=5)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


@pytest.fixture
def strategies():
    rng = np.random.default_rng(14)
    idx = pd.bdate_range("2019-01-01", periods=756)
    df = pd.DataFrame(rng.normal(0, 0.01, (756, 6)), index=idx)
    df.columns = [f"variant_{i}" for i in range(6)]
    df["variant_0"] += 0.001
    return df


def test_sharpe_confidence_plot(strategies):
    fig, ax = sharpe_confidence_plot(strategies, deflate=True)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert sorted(labels) == sorted(strategies.columns)
    # sorted by Sharpe ascending: best is on top
    assert labels[-1] == sharpe_ratio(strategies).idxmax()
    texts = [t.get_text() for t in ax.texts]
    assert sum(t.startswith("PSR") for t in texts) == 6
    assert any(t.startswith("deflated") for t in texts)
    assert ax.get_legend() is not None


def test_sharpe_confidence_plot_from_metrics(strategies):
    m = performance_metrics(strategies)
    fig, ax = plt.subplots()
    out_fig, out_ax = sharpe_confidence_plot(metrics=m, ax=ax, sort=False)
    assert out_ax is ax
    assert [t.get_text() for t in ax.get_yticklabels()] == list(strategies.columns)
    with pytest.raises(ValueError, match="deflate"):
        sharpe_confidence_plot(metrics=m, deflate=True)
    with pytest.raises(ValueError):
        sharpe_confidence_plot()


def test_rolling_ratio_plot(strategies):
    fig, ax = rolling_ratio_plot(strategies["variant_0"], window=126)
    assert len(ax.lines) >= 1
    assert len(ax.collections) == 1  # confidence band
    fig, ax = rolling_ratio_plot(strategies.iloc[:, :3], window=63, metric="sortino")
    assert len(ax.collections) == 0
    assert len(ax.get_legend().get_texts()) == 3
    with pytest.raises(ValueError):
        rolling_ratio_plot(strategies, window=63, metric="beta")


def test_performance_scorecard_plot(strategies):
    m = performance_metrics(strategies, benchmark=strategies["variant_5"])
    fig, ax = performance_scorecard_plot(m)
    headers = [t.get_text() for t in ax.get_xticklabels()]
    assert "Sharpe" in headers and "IR" in headers
    assert len(ax.texts) == len(m) * len(headers)
    fig, ax = performance_scorecard_plot(
        performance_metrics(strategies), columns=["sharpe", "max_drawdown"]
    )
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Sharpe", "Max DD"]
    with pytest.raises(ValueError, match="unknown"):
        performance_scorecard_plot(m, columns=["nope"])
