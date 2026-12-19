"""Tests for riskplot.charts.fan (fan charts of simulated paths)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import riskplot  # noqa: E402
from riskplot.charts.fan import (  # noqa: E402
    breach_probability,
    fan_chart,
    path_quantiles,
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _gbm(n_paths=2000, n_steps=50, seed=1):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.02, size=(n_paths, n_steps))
    return 100 * np.exp(np.cumsum(r, axis=1))


def test_exported_top_level():
    assert riskplot.fan_chart is fan_chart
    assert "path_quantiles" in riskplot.charts.__all__


def test_path_quantiles_matches_numpy():
    p = _gbm()
    q = path_quantiles(p, (0.95, 0.05, 0.5, 0.5))
    assert list(q.columns) == [0.05, 0.5, 0.95, "n_paths"]
    np.testing.assert_allclose(q[0.05].to_numpy(), np.quantile(p, 0.05, axis=0))
    np.testing.assert_allclose(q[0.95].to_numpy(), np.quantile(p, 0.95, axis=0))
    assert (q["n_paths"] == 2000).all()
    assert (q[0.05] <= q[0.5]).all() and (q[0.5] <= q[0.95]).all()


def test_dataframe_layout_is_time_by_paths():
    p = _gbm(n_paths=30, n_steps=10)
    idx = pd.date_range("2027-01-01", periods=10, freq="MS")
    df = pd.DataFrame(p.T, index=idx)
    q = path_quantiles(df, (0.5,))
    assert q.index.equals(idx)
    np.testing.assert_allclose(q[0.5].to_numpy(), np.median(p, axis=0))


def test_nan_and_inf_ignored_per_step():
    p = np.array([[1.0, 2.0, np.nan], [3.0, np.inf, np.nan], [5.0, 6.0, 7.0]])
    q = path_quantiles(p, (0.5,))
    assert q[0.5].tolist() == [3.0, 4.0, 7.0]
    assert q["n_paths"].tolist() == [3, 2, 1]


def test_all_nan_step_gives_nan_without_warning():
    p = np.array([[1.0, np.nan], [2.0, np.nan]])
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("error")
        q = path_quantiles(p, (0.5,))
    assert np.isnan(q[0.5].iloc[1]) and q["n_paths"].iloc[1] == 0


@pytest.mark.parametrize(
    "bad,match",
    [
        (np.ones(5), "2-D"),
        (np.ones((0, 3)), "empty"),
        (pd.Series([1.0, 2.0]), "2-D"),
    ],
)
def test_bad_paths(bad, match):
    with pytest.raises(ValueError, match=match):
        path_quantiles(bad)


def test_bad_quantiles_and_index():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        path_quantiles(_gbm(10, 5), (1.5,))
    with pytest.raises(ValueError, match="index has 3"):
        path_quantiles(_gbm(10, 5), index=[1, 2, 3])


def test_breach_cumulative_vs_marginal():
    p = np.array(
        [
            [10.0, 8.0, 12.0],  # dips below 9 then recovers
            [10.0, 10.0, 10.0],  # never
            [10.0, 9.5, 8.0],  # breaches at the end
            [10.0, 7.0, np.nan],  # breaches then path ends
        ]
    )
    cum = breach_probability(p, 9.0, direction="below")
    marg = breach_probability(p, 9.0, direction="below", cumulative=False)
    assert cum.tolist() == [0.0, 0.5, 0.75]
    # step 2: only 3 finite values, 1 below
    np.testing.assert_allclose(marg.to_numpy(), [0.0, 0.5, 1 / 3])
    assert (cum.to_numpy() >= marg.to_numpy() - 1e-12).all()
    assert np.all(np.diff(cum.to_numpy()) >= 0)


def test_breach_inclusive_and_above():
    p = np.array([[1.0, 2.0], [1.0, 3.0]])
    assert breach_probability(p, 2.0, direction="above").tolist() == [0.0, 1.0]
    assert breach_probability(p, 2.0, direction="above", inclusive=False).tolist() == [
        0.0,
        0.5,
    ]
    with pytest.raises(ValueError, match="direction"):
        breach_probability(p, 2.0, direction="sideways")
    with pytest.raises(ValueError, match="finite"):
        breach_probability(p, np.nan)


def test_breach_matches_reflection_principle():
    # driftless Gaussian random walk: P(min <= -a) ~= 2 P(S_T <= -a)
    rng = np.random.default_rng(7)
    walks = np.cumsum(rng.normal(size=(20000, 400)), axis=1) / np.sqrt(400)
    cum = breach_probability(walks, -1.0).iloc[-1]
    terminal = breach_probability(walks, -1.0, cumulative=False).iloc[-1]
    assert terminal == pytest.approx(0.1587, abs=0.01)
    assert cum == pytest.approx(2 * 0.1587, abs=0.03)


def test_fan_chart_draws_bands_and_attaches_frames():
    p = _gbm()
    ax = fan_chart(p, bands=(0.5, 0.9), threshold=90.0, n_sample_paths=5)
    assert len(ax.collections) == 2  # two bands
    q = ax.fan_quantiles
    np.testing.assert_allclose(q[0.05].to_numpy(), np.quantile(p, 0.05, axis=0))
    # band polygons span the 5-95% and 25-75% quantiles
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "90% band" in labels and "50% band" in labels
    assert "median" in labels and "sample paths" in labels
    thr = [lab for lab in labels if lab.startswith("threshold 90")]
    expected = breach_probability(p, 90.0).iloc[-1]
    assert thr and f"{expected:.1%}" in thr[0]
    assert ax.breach_probability.iloc[-1] == expected
    # 5 sample paths + median
    assert len(ax.lines) == 1 + 5 + 1  # + threshold axhline


def test_fan_chart_sample_paths_are_seeded():
    p = _gbm(200, 20)
    a = fan_chart(p, n_sample_paths=3, seed=3, show_median=False)
    b = fan_chart(p, n_sample_paths=3, seed=3, show_median=False)
    for la, lb in zip(a.lines, b.lines):
        np.testing.assert_array_equal(la.get_ydata(), lb.get_ydata())
    c = fan_chart(p, n_sample_paths=10_000, show_median=False)
    assert len(c.lines) == 200  # capped at number of paths


def test_fan_chart_history_and_dates():
    p = _gbm(100, 12)
    idx = pd.date_range("2027-01-31", periods=12, freq="ME")
    df = pd.DataFrame(p.T, index=idx)
    hist = pd.Series(
        np.linspace(90, 100, 6), index=pd.date_range("2026-07-31", periods=6, freq="ME")
    )
    ax = fan_chart(df, history=hist, show_mean=True, ylabel="NAV")
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "history" in labels and "mean" in labels
    assert ax.get_ylabel() == "NAV"
    with pytest.raises(ValueError, match="integer step labels"):
        fan_chart(df, history=[1.0, 2.0])


def test_fan_chart_array_history_precedes_step_zero():
    ax = fan_chart(_gbm(50, 5), history=[95.0, 97.0, 100.0], bands=(0.8,))
    hist_line = [ln for ln in ax.lines if ln.get_label() == "history"][0]
    assert list(hist_line.get_xdata()) == [-3, -2, -1]


def test_fan_chart_validates_bands():
    with pytest.raises(ValueError, match="coverage"):
        fan_chart(_gbm(10, 5), bands=(1.0,))
    with pytest.raises(ValueError, match="n_sample_paths"):
        fan_chart(_gbm(10, 5), n_sample_paths=-1)


def test_fan_chart_uses_given_ax():
    fig, ax = plt.subplots()
    out = fan_chart(_gbm(50, 5), ax=ax, title="T")
    assert out is ax and ax.get_title() == "T"
