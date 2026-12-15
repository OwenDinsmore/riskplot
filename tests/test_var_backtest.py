"""Tests for VaR backtesting: exception tests, traffic light and plot."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import riskplot
from riskplot.charts.var_backtest import (
    basel_traffic_light,
    christoffersen_independence,
    kupiec_pof,
    var_backtest,
    var_backtest_plot,
    var_exceptions,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def normal_returns():
    idx = pd.bdate_range("2022-01-03", periods=1000)
    return pd.Series(np.random.default_rng(11).normal(0, 0.01, 1000), index=idx)


# -- var_exceptions ---------------------------------------------------------------


def test_exceptions_loss_convention():
    exc = var_exceptions([-0.03, -0.01, 0.02, -0.025], [0.02, 0.02, 0.02, 0.02])
    assert exc.tolist() == [True, False, False, True]


def test_exceptions_return_convention_auto_and_explicit():
    r = [-0.03, -0.01, 0.02]
    v = [-0.02, -0.02, -0.02]
    assert var_exceptions(r, v).tolist() == [True, False, False]
    assert var_exceptions(r, v, var_sign="return").tolist() == [True, False, False]
    # Read as a loss amount, a negative VaR makes nearly everything an exception.
    assert var_exceptions(r, v, var_sign="loss").tolist() == [True, True, False]


def test_exceptions_mixed_signs_require_explicit_convention():
    with pytest.raises(ValueError, match="var_sign"):
        var_exceptions([0.0, 0.0], [0.01, -0.01])
    with pytest.raises(ValueError, match="var_sign"):
        var_exceptions([0.0], [0.01], var_sign="pct")


def test_loss_equal_to_var_is_not_an_exception():
    assert var_exceptions([-0.02], [0.02]).tolist() == [False]


def test_series_aligned_on_index_and_nans_dropped():
    idx = pd.date_range("2024-01-01", periods=5)
    r = pd.Series([-0.05, 0.0, -0.05, 0.01, -0.05], index=idx)
    v = pd.Series([np.nan, 0.02, 0.02, 0.02], index=idx[1:])  # starts a day later
    with pytest.warns(UserWarning, match="Dropping 1 row"):
        exc = var_exceptions(r, v)
    assert list(exc.index) == list(idx[2:])
    assert exc.tolist() == [True, False, True]


def test_length_mismatch_and_inf_rejected():
    with pytest.raises(ValueError, match="same length"):
        var_exceptions([0.0, 0.1], [0.01])
    with pytest.raises(ValueError, match="infinite"):
        var_exceptions([0.0, -np.inf], [0.01, 0.01])
    with pytest.raises(ValueError, match="no rows"):
        with pytest.warns(UserWarning):
            var_exceptions([np.nan], [0.01])


# -- Kupiec -----------------------------------------------------------------------


@pytest.mark.parametrize("x", [0, 1, 2, 5, 10, 25, 250])
def test_kupiec_matches_textbook_formula(x):
    n, p = 250, 0.01
    res = kupiec_pof(x, n, 0.99)
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + (x * np.log(p) if x else 0.0)
    ll1 = ((n - x) * np.log(1 - phat) if x < n else 0.0) + (
        x * np.log(phat) if x else 0.0
    )
    expected_lr = -2 * (ll0 - ll1)
    assert res["lr"] == pytest.approx(expected_lr, rel=1e-12, abs=1e-12)
    assert res["p_value"] == pytest.approx(stats.chi2.sf(expected_lr, 1))
    assert res["expected"] == pytest.approx(2.5)


def test_kupiec_known_value():
    # 10 exceptions in 250 days at 99%: LR = 2[240 ln(0.96/0.99) + 10 ln 4] ~ 12.955.
    res = kupiec_pof(10, 250, 0.99)
    assert res["lr"] == pytest.approx(12.9555, abs=1e-3)
    assert res["p_value"] < 0.01
    # Exactly the expected count: LR is 0.
    assert kupiec_pof(5, 500, 0.99)["lr"] == pytest.approx(0.0, abs=1e-12)


def test_kupiec_validation():
    with pytest.raises(ValueError):
        kupiec_pof(3, 2)
    with pytest.raises(ValueError):
        kupiec_pof(1, 0)
    with pytest.raises(ValueError, match="confidence"):
        kupiec_pof(1, 10, confidence=99)


# -- Christoffersen ---------------------------------------------------------------


def test_independence_transition_counts_and_lr():
    e = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0]
    res = christoffersen_independence(e)
    assert (res["n00"], res["n01"], res["n10"], res["n11"]) == (4, 2, 2, 1)
    pi01, pi11, pi = 2 / 6, 1 / 3, 3 / 9
    ll0 = 6 * np.log(1 - pi) + 3 * np.log(pi)
    ll1 = 4 * np.log(1 - pi01) + 2 * np.log(pi01) + 2 * np.log(1 - pi11) + np.log(pi11)
    assert res["lr"] == pytest.approx(-2 * (ll0 - ll1), abs=1e-12)


def test_independence_detects_clustering():
    e = np.zeros(500, dtype=bool)
    e[100:106] = True  # one burst of six exceptions in a row
    res = christoffersen_independence(e)
    assert res["pi11"] == pytest.approx(5 / 6)
    assert res["p_value"] < 1e-6


def test_independence_edge_cases():
    no_exc = christoffersen_independence(np.zeros(50, dtype=bool))
    assert no_exc["lr"] == 0.0 and no_exc["p_value"] == 1.0
    assert np.isnan(no_exc["pi11"])
    last_only = christoffersen_independence([0] * 9 + [1])
    assert np.isfinite(last_only["lr"]) and np.isnan(last_only["pi11"])
    with pytest.raises(ValueError):
        christoffersen_independence([True])


# -- traffic light ----------------------------------------------------------------


def test_basel_zones_250_days():
    zones = [basel_traffic_light(x)["zone"] for x in range(13)]
    assert zones == ["green"] * 5 + ["yellow"] * 5 + ["red"] * 3
    assert basel_traffic_light(4)["cumulative_probability"] == pytest.approx(
        0.8922, abs=1e-4
    )
    assert [basel_traffic_light(x)["plus_factor"] for x in (0, 4, 5, 7, 9, 10, 20)] == [
        0.0,
        0.0,
        0.40,
        0.65,
        0.85,
        1.0,
        1.0,
    ]


def test_basel_zones_other_windows():
    assert basel_traffic_light(12, 1000)["zone"] == "green"
    assert np.isnan(basel_traffic_light(12, 1000)["plus_factor"])
    assert basel_traffic_light(30, 1000)["zone"] == "red"


# -- var_backtest -----------------------------------------------------------------


def test_correct_model_passes(normal_returns):
    var99 = pd.Series(stats.norm.ppf(0.99) * 0.01, index=normal_returns.index)
    out = var_backtest(normal_returns, var99, confidence=0.99)
    row = out.iloc[0]
    expected_x = int((normal_returns < -var99).sum())
    assert row["n_obs"] == 1000
    assert row["n_exceptions"] == expected_x
    assert row["expected_exceptions"] == pytest.approx(10.0)
    assert row["kupiec_p"] > 0.05
    assert row["cc_lr"] == pytest.approx(row["kupiec_lr"] + row["independence_lr"])
    assert row["cc_p"] == pytest.approx(stats.chi2.sf(row["cc_lr"], 2))


def test_understated_var_fails_and_reports_severity(normal_returns):
    models = pd.DataFrame(
        {
            "good": stats.norm.ppf(0.99) * 0.01,
            "too_small": stats.norm.ppf(0.95) * 0.01,
        },
        index=normal_returns.index,
    )
    out = var_backtest(normal_returns, models, confidence=0.99)
    assert list(out.index) == ["good", "too_small"]
    bad = out.loc["too_small"]
    assert bad["n_exceptions"] > 3 * out.loc["good", "n_exceptions"]
    assert bad["kupiec_p"] < 1e-6
    assert bad["zone"] == "red"
    exc = normal_returns < -models["too_small"]
    excess = (-normal_returns[exc] - models["too_small"][exc]).to_numpy()
    assert bad["mean_excess_loss"] == pytest.approx(excess.mean())
    assert bad["max_excess_loss"] == pytest.approx(excess.max())


def test_clustered_exceptions_fail_independence():
    # Right exception count (10 in 1000) but all in two bursts.
    r = np.zeros(1000)
    r[200:205] = -0.05
    r[700:705] = -0.05
    out = var_backtest(r, np.full(1000, 0.02), confidence=0.99).iloc[0]
    assert out["n_exceptions"] == 10
    assert out["kupiec_p"] == pytest.approx(1.0)
    assert out["independence_p"] < 1e-6
    assert out["max_consecutive"] == 5
    assert np.isnan(out["plus_factor"])


def test_mapping_input_and_rolling_warmup(normal_returns):
    hist = -normal_returns.rolling(250).quantile(0.01).shift(1)
    with pytest.warns(UserWarning, match="Dropping 250 row"):
        out = var_backtest(normal_returns, {"hist": hist})
    assert out.loc["hist", "n_obs"] == 750


def test_no_exceptions_row(normal_returns):
    out = var_backtest(normal_returns, np.full(1000, 1.0)).iloc[0]
    assert out["n_exceptions"] == 0
    assert np.isnan(out["mean_excess_loss"])
    assert out["zone"] == "green"


def test_single_observation():
    out = var_backtest([-0.05], [0.02]).iloc[0]
    assert out["n_exceptions"] == 1
    assert np.isnan(out["independence_p"]) and np.isnan(out["cc_p"])


# -- plot -------------------------------------------------------------------------


def test_plot_single_model(normal_returns):
    var99 = pd.Series(0.02, index=normal_returns.index)
    ax = var_backtest_plot(normal_returns, var99)
    assert "VaR backtest" in ax.get_title()
    assert list(ax.backtest.columns)[:2] == ["n_obs", "n_exceptions"]
    n_exc = int((normal_returns < -0.02).sum())
    assert int(ax.exceptions.iloc[:, 0].sum()) == n_exc
    # Exceptions are drawn exactly at the exception returns.
    offsets = ax.collections[-1].get_offsets()
    assert len(offsets) == n_exc
    np.testing.assert_allclose(
        np.sort(np.asarray(offsets)[:, 1]),
        np.sort(normal_returns[normal_returns < -0.02].to_numpy()),
    )


def test_plot_multiple_models_line_mode_and_existing_axes(normal_returns):
    fig, ax0 = plt.subplots()
    models = {"a": np.full(1000, 0.02), "b": np.full(1000, 0.015)}
    ax = var_backtest_plot(
        normal_returns.to_numpy(), models, ax=ax0, show_returns="line"
    )
    assert ax is ax0
    assert list(ax.backtest.index) == ["a", "b"]
    assert ax.get_title() == "VaR backtest (99%)"
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "-a" in labels and "-b" in labels
    with pytest.raises(ValueError, match="show_returns"):
        var_backtest_plot(normal_returns, models, show_returns="area")


def test_top_level_exports():
    for name in (
        "var_backtest",
        "var_backtest_plot",
        "kupiec_pof",
        "basel_traffic_light",
    ):
        assert hasattr(riskplot, name)
        assert name in riskplot.__all__
