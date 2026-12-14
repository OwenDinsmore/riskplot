"""Tests for riskplot.ml.ranking: gains table, CAP / lift / KS plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

from riskplot import ml
from riskplot.ml._common import auc, binary_roc


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def scored():
    rng = np.random.default_rng(7)
    n = 2000
    y = (rng.random(n) < 0.15).astype(int)
    score = rng.normal(0, 1, n) + 1.2 * y
    return y, score


def test_ks_statistic_matches_scipy(scored):
    y, score = scored
    ks, thr = ml.ks_statistic(y, score)
    expected = ks_2samp(score[y == 1], score[y == 0]).statistic
    assert ks == pytest.approx(expected, abs=1e-12)
    # The cut-off reproduces the separation.
    tpr = np.mean(score[y == 1] >= thr)
    fpr = np.mean(score[y == 0] >= thr)
    assert tpr - fpr == pytest.approx(ks, abs=1e-12)


def test_ks_with_heavy_ties_matches_scipy():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    score = np.round(rng.normal(0, 1, 500) + 0.8 * y, 0)  # few distinct values
    ks, _ = ml.ks_statistic(y, score)
    assert ks == pytest.approx(
        ks_2samp(score[y == 1], score[y == 0]).statistic, abs=1e-12
    )


def test_gains_table_totals_and_monotone(scored):
    y, score = scored
    t = ml.gains_table(y, score)
    assert list(t["bucket"]) == list(range(1, 11))
    assert t["n"].sum() == y.size
    assert t["events"].sum() == y.sum()
    assert (t["n"] == 200).all()  # continuous scores -> exact deciles
    assert t["cum_pct_events"].iloc[-1] == pytest.approx(1.0)
    assert t["cum_pct_population"].iloc[-1] == pytest.approx(1.0)
    assert t["cum_lift"].iloc[-1] == pytest.approx(1.0)
    # Buckets are ordered by descending score and do not overlap.
    assert (t["min_score"].to_numpy()[:-1] > t["max_score"].to_numpy()[1:]).all()
    # A good model has its highest lift in the top bucket.
    assert t["lift"].iloc[0] == t["lift"].max() > 2
    # Max KS across bucket edges cannot exceed the exact KS.
    assert t["ks"].max() <= ml.ks_statistic(y, score)[0] + 1e-12


def test_gains_table_ties_share_a_bucket_and_are_order_independent():
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0] * 10)
    score = np.repeat([0.9, 0.5, 0.1, 0.05], [25, 30, 25, 20])
    t1 = ml.gains_table(y, score, n_bins=10)
    perm = np.random.default_rng(0).permutation(y.size)
    t2 = ml.gains_table(y[perm], score[perm], n_bins=10)
    pd.testing.assert_frame_equal(t1, t2)
    # 4 distinct scores -> at most 4 buckets, each a single score value.
    assert len(t1) == 4
    assert (t1["min_score"] == t1["max_score"]).all()
    assert list(t1["n"]) == [25, 30, 25, 20]


def test_curves_are_order_independent_with_ties():
    y = np.array([1, 0] * 50)
    score = np.ones(100)  # one big tie: model is no better than random
    ax = ml.cumulative_gains(y, score)
    assert ax.accuracy_ratio == pytest.approx(0.0, abs=1e-12)
    ax = ml.ks_plot(y, score)
    assert ax.ks_statistic == pytest.approx(0.0, abs=1e-12)


def test_accuracy_ratio_equals_roc_gini(scored):
    y, score = scored
    fpr, tpr, _ = binary_roc(y, score)
    gini = 2 * auc(fpr, tpr) - 1
    ax = ml.cumulative_gains(y, score)
    assert ax.accuracy_ratio == pytest.approx(gini, abs=1e-10)
    assert ax.event_rate == pytest.approx(y.mean())


def test_perfect_and_inverted_models():
    y = np.array([0] * 80 + [1] * 20)
    perfect = y + 0.0
    assert ml.cumulative_gains(y, perfect).accuracy_ratio == pytest.approx(1.0)
    assert ml.cumulative_gains(y, -perfect).accuracy_ratio == pytest.approx(-1.0)
    assert ml.ks_statistic(y, perfect)[0] == pytest.approx(1.0)
    t = ml.gains_table(y, perfect, n_bins=5)
    assert t["lift"].iloc[0] == pytest.approx(5.0)
    assert t["cum_pct_events"].iloc[0] == pytest.approx(1.0)


def test_lift_chart_draws_bars_and_attaches_table(scored):
    y, score = scored
    ax = ml.lift_chart(y, score, n_bins=5)
    assert len(ax.patches) == 5
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx(list(ax.gains_table["lift"]))
    ax = ml.lift_chart(y, score, n_bins=5, cumulative=True)
    heights = [p.get_height() for p in ax.patches]
    assert heights == pytest.approx(list(ax.gains_table["cum_lift"]))
    assert heights[-1] == pytest.approx(1.0)


def test_ks_plot_attributes(scored):
    y, score = scored
    ax = ml.ks_plot(y, score)
    ks, thr = ml.ks_statistic(y, score)
    assert ax.ks_statistic == pytest.approx(ks)
    assert ax.ks_threshold == pytest.approx(thr)
    assert ax.ks_population == pytest.approx(np.mean(score >= thr))
    assert len(ax.lines) >= 2


def test_string_and_bool_labels():
    y_str = np.array(["good", "bad"] * 50)  # 'good' > 'bad' -> event = 'good'
    score = np.r_[np.linspace(1, 0, 100)]
    a = ml.gains_table(y_str, score, n_bins=4)
    b = ml.gains_table(y_str == "good", score, n_bins=4)
    pd.testing.assert_frame_equal(a, b)


def test_missing_rows_dropped_with_warning(scored):
    y, score = scored
    y = y.astype(float)
    score = score.copy()
    y[0] = np.nan
    score[1] = np.inf
    score[2] = np.nan
    with pytest.warns(UserWarning, match="dropping 3"):
        t = ml.gains_table(y, score)
    assert t["n"].sum() == y.size - 3


@pytest.mark.parametrize(
    "y, s, msg",
    [
        ([0, 1, 1], [0.1, 0.2], "same length"),
        ([1, 1, 1], [0.1, 0.2, 0.3], "both events and non-events"),
        ([0, 1, 2], [0.1, 0.2, 0.3], "Binary"),
        ([np.nan, np.nan], [0.1, 0.2], "no rows left"),
    ],
)
def test_validation(y, s, msg):
    with pytest.warns(UserWarning) if "no rows" in msg else _nullcontext():
        with pytest.raises(ValueError, match=msg):
            ml.gains_table(y, s)


def test_n_bins_validation(scored):
    y, score = scored
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="n_bins"):
            ml.gains_table(y, score, n_bins=bad)


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
