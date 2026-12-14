"""Tests for riskplot.ml.decision (decision curve analysis)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from riskplot import ml


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    n = 600
    x = rng.normal(size=n)
    p_true = 1 / (1 + np.exp(-(-1.0 + 1.5 * x)))
    y = (rng.random(n) < p_true).astype(int)
    noisy = np.clip(p_true + rng.normal(0, 0.15, n), 0, 1)
    return y, p_true, noisy


def _brute_nb(y, p, t):
    n = len(y)
    out = []
    for th in t:
        flag = p >= th
        tp = np.sum(flag & (y == 1))
        fp = np.sum(flag & (y == 0))
        out.append(tp / n - fp / n * th / (1 - th))
    return np.array(out)


def test_net_benefit_matches_bruteforce(data):
    y, p, _ = data
    t = np.linspace(0.02, 0.9, 45)
    np.testing.assert_allclose(ml.net_benefit(y, p, t), _brute_nb(y, p, t))


def test_net_benefit_tie_at_threshold_is_flagged():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.3, 0.3, 0.1, 0.1])
    # threshold 0.3: both 0.3-scored rows flagged -> TP=1, FP=1
    nb = ml.net_benefit(y, p, [0.3])
    assert nb[0] == pytest.approx(1 / 4 - 1 / 4 * 0.3 / 0.7)


def test_default_thresholds_grid(data):
    y, p, _ = data
    assert ml.net_benefit(y, p).shape == (99,)


def test_treat_all_formula_and_crossing_at_prevalence(data):
    y, _, _ = data
    prev = y.mean()
    t = np.array([0.1, prev, 0.8])
    nb = ml.treat_all_net_benefit(y, t)
    np.testing.assert_allclose(nb, prev - (1 - prev) * t / (1 - t))
    assert nb[1] == pytest.approx(0.0, abs=1e-12)


def test_treat_all_equals_model_flagging_everyone(data):
    y, _, _ = data
    t = np.array([0.2, 0.5])
    np.testing.assert_allclose(
        ml.net_benefit(y, np.ones(len(y)), t), ml.treat_all_net_benefit(y, t)
    )


def test_perfect_model_standardized_is_one(data):
    y, _, _ = data
    nb = ml.net_benefit(y, y.astype(float), [0.1, 0.5, 0.9], standardized=True)
    np.testing.assert_allclose(nb, 1.0)


def test_interventions_avoided(data):
    y, p, _ = data
    t = np.array([0.2, 0.4])
    nb = ml.net_benefit(y, p, t)
    nb_all = ml.treat_all_net_benefit(y, t)
    expected = (nb - nb_all) / (t / (1 - t)) * 100
    np.testing.assert_allclose(ml.interventions_avoided(y, p, t), expected)


def test_order_independent(data):
    y, p, _ = data
    perm = np.random.default_rng(1).permutation(len(y))
    np.testing.assert_allclose(ml.net_benefit(y, p), ml.net_benefit(y[perm], p[perm]))


def test_string_and_bool_labels(data):
    y, p, _ = data
    as_str = np.where(y == 1, "yes", "no")  # 'yes' > 'no' -> event
    np.testing.assert_allclose(ml.net_benefit(as_str, p), ml.net_benefit(y, p))
    np.testing.assert_allclose(ml.net_benefit(y.astype(bool), p), ml.net_benefit(y, p))


@pytest.mark.parametrize("bad", [[0.0, 0.5], [0.5, 1.0], [np.nan], []])
def test_invalid_thresholds(data, bad):
    y, p, _ = data
    with pytest.raises(ValueError):
        ml.net_benefit(y, p, bad)


def test_rejects_non_probabilities(data):
    y, p, _ = data
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ml.net_benefit(y, p * 3)


def test_length_mismatch(data):
    y, p, _ = data
    with pytest.raises(ValueError, match="same length"):
        ml.net_benefit(y, p[:-1])


def test_nan_rows_dropped_with_warning(data):
    y, p, _ = data
    p2 = p.copy()
    p2[:5] = np.nan
    with pytest.warns(UserWarning, match="Dropped 5"):
        nb = ml.net_benefit(y, p2, [0.3])
    np.testing.assert_allclose(nb, _brute_nb(y[5:], p[5:], [0.3]))


def test_decision_curve_single_model(data):
    y, p, _ = data
    ax = ml.decision_curve(y, p)
    dc = ax.decision_curve
    assert set(dc["models"]) == {"model"}
    np.testing.assert_allclose(dc["models"]["model"], ml.net_benefit(y, p))
    np.testing.assert_allclose(dc["treat_all"], ml.treat_all_net_benefit(y))
    assert dc["prevalence"] == pytest.approx(y.mean())
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["treat none", "treat all", "model"]
    # true-probability model is useful over a non-trivial threshold range
    assert dc["useful_range"]["model"].size > 20
    lo, hi = ax.get_ylim()
    assert lo < 0 < hi
    assert hi < 1  # treat-all's -inf tail must not blow up the y-axis


def test_decision_curve_mapping_and_ranking(data):
    y, p, noisy = data
    ax = ml.decision_curve(y, {"true": p, "noisy": noisy}, thresholds=[0.2, 0.3, 0.4])
    m = ax.decision_curve["models"]
    assert list(m) == ["true", "noisy"]
    assert np.all(m["true"] >= m["noisy"] - 0.01)


def test_decision_curve_2d_array_labels(data):
    y, p, noisy = data
    ax = ml.decision_curve(y, np.column_stack([p, noisy]), labels=["a", "b"])
    assert list(ax.decision_curve["models"]) == ["a", "b"]
    ax = ml.decision_curve(y, np.column_stack([p, noisy]))
    assert list(ax.decision_curve["models"]) == ["model 1", "model 2"]
    with pytest.raises(ValueError, match="labels"):
        ml.decision_curve(y, np.column_stack([p, noisy]), labels=["a"])
    with pytest.raises(ValueError, match="unique"):
        ml.decision_curve(y, np.column_stack([p, noisy]), labels=["a", "a"])


def test_decision_curve_drops_rows_missing_in_any_model(data):
    y, p, noisy = data
    noisy = noisy.copy()
    noisy[:3] = np.nan
    with pytest.warns(UserWarning, match="Dropped 3"):
        ax = ml.decision_curve(y, {"a": p, "b": noisy}, thresholds=[0.3])
    np.testing.assert_allclose(
        ax.decision_curve["models"]["a"], _brute_nb(y[3:], p[3:], [0.3])
    )


def test_decision_curve_bootstrap_band_seeded(data):
    y, p, _ = data
    t = [0.1, 0.3, 0.5]
    a = ml.decision_curve(y, p, thresholds=t, n_boot=200, random_state=0)
    b = ml.decision_curve(y, p, thresholds=t, n_boot=200, random_state=0)
    lo, hi = a.decision_curve["ci"]["model"]
    np.testing.assert_array_equal(lo, b.decision_curve["ci"]["model"][0])
    nb = a.decision_curve["models"]["model"]
    assert np.all(lo <= nb + 1e-12) and np.all(nb <= hi + 1e-12)
    assert np.all(hi > lo)
    assert len(a.collections) >= 1  # band drawn


def test_decision_curve_standardized(data):
    y, p, _ = data
    ax = ml.decision_curve(y, p, standardized=True, thresholds=[0.2])
    np.testing.assert_allclose(
        ax.decision_curve["models"]["model"],
        ml.net_benefit(y, p, [0.2]) / y.mean(),
    )
    assert ax.get_ylabel() == "Standardized net benefit"


def test_decision_curve_validation(data):
    y, p, _ = data
    with pytest.raises(ValueError, match="ci"):
        ml.decision_curve(y, p, ci=1.5)
    with pytest.raises(ValueError, match="n_boot"):
        ml.decision_curve(y, p, n_boot=-1)
    with pytest.raises(ValueError, match="same length"):
        ml.decision_curve(y, {"a": p[:-1]})
    with pytest.raises(ValueError, match="mapping"):
        ml.decision_curve(y, {"a": p}, labels=["x"])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ml.decision_curve(y, {"a": p * 2})


def test_decision_curve_on_existing_axes(data):
    y, p, _ = data
    fig, ax = plt.subplots()
    out = ml.decision_curve(y, p, ax=ax, show_treat_all=False, show_treat_none=False)
    assert out is ax
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["model"]


def test_object_labels_with_none_are_dropped(data):
    y, p, _ = data
    obj = y.astype(object)
    obj[:4] = None
    with pytest.warns(UserWarning, match="Dropped 4"):
        nb = ml.net_benefit(obj, p, [0.3])
    np.testing.assert_allclose(nb, _brute_nb(y[4:], p[4:], [0.3]))


def test_more_than_two_string_classes_rejected(data):
    _, p, _ = data
    lab = np.array(["a", "b", "c"] * 200)
    with pytest.raises(ValueError, match="Binary"):
        ml.net_benefit(lab, p)


def test_single_class_labels():
    p = np.linspace(0.05, 0.95, 10)
    # all non-events: model only adds false positives, treat-all is negative
    nb = ml.net_benefit(np.zeros(10), p, [0.5])
    assert nb[0] < 0
    np.testing.assert_allclose(ml.treat_all_net_benefit(np.zeros(10), [0.5]), -1.0)
    # all events: everything flagged is a true positive
    assert ml.net_benefit(np.ones(10), p, [0.5])[0] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one label"):
        ml.net_benefit(np.array(["x"] * 10), p)
