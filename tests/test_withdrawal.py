"""Tests for riskplot.charts.withdrawal (sequence-of-returns risk)."""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import withdrawal as wd  # noqa: E402


@pytest.fixture
def history():
    rng = np.random.default_rng(7)
    r = rng.normal(0.05, 0.16, 120).clip(-0.6, 1.0)
    return pd.Series(r, index=pd.RangeIndex(1900, 2020, name="year"))


def test_fixed_rule_matches_hand_recursion():
    r = np.array([0.1, -0.2, 0.05])
    sim = wd.run_withdrawals(r, wd.fixed_real(0.05), initial=100)
    W = 100.0
    for x in r:
        W = (W - 5) * (1 + x)
    assert sim["terminal"][0] == pytest.approx(W)
    assert not sim["depleted"][0]
    np.testing.assert_allclose(sim["paid"][0], 5.0)


def test_depletion_is_flagged_with_period():
    r = np.array([-0.5, -0.5, 0.0, 0.0])
    sim = wd.run_withdrawals(r, 0.3)
    # W: 1 -> 0.35 -> 0.025 -> pay 0.025 < 0.3 at t=2
    assert sim["depleted"][0]
    assert sim["depletion_period"][0] == 2
    assert sim["terminal"][0] == pytest.approx(0.0)
    assert sim["shortfall"][0, 2] == pytest.approx(0.3 - 0.025)


def test_max_sustainable_rate_is_exact_boundary():
    rng = np.random.default_rng(1)
    paths = rng.normal(0.04, 0.15, (200, 30)).clip(-0.7, 2)
    smax = wd.max_sustainable_rate(paths)
    for i in range(0, 200, 25):
        at = wd.run_withdrawals(paths[i], wd.fixed_real(smax[i] * (1 - 1e-9)))
        above = wd.run_withdrawals(paths[i], wd.fixed_real(smax[i] * 1.001))
        assert not at["depleted"][0]
        assert at["terminal"][0] == pytest.approx(0, abs=1e-6)
        assert above["depleted"][0]


def test_constant_return_safemax_is_annuity_due():
    r, T = 0.03, 30
    v = 1 / (1 + r)
    annuity_due = (1 - v**T) / (1 - v)
    assert wd.max_sustainable_rate(np.full(T, r)) == pytest.approx(1 / annuity_due)
    assert wd.max_sustainable_rate(np.zeros(25)) == pytest.approx(1 / 25)


def test_percent_rule_never_depletes():
    rng = np.random.default_rng(2)
    paths = rng.normal(0.0, 0.3, (100, 40)).clip(-0.9, 3)
    sim = wd.run_withdrawals(paths, wd.percent_of_portfolio(0.08))
    assert not sim["depleted"].any()
    np.testing.assert_allclose(sim["paid"], 0.08 * sim["wealth"][:, :-1])


def test_floor_ceiling_bounds_spending():
    rng = np.random.default_rng(3)
    paths = rng.normal(0.05, 0.2, (50, 30)).clip(-0.8, 2)
    rule = wd.floor_ceiling(0.04, floor=0.9, ceiling=1.2)
    sim = wd.run_withdrawals(paths, rule)
    assert sim["planned"].min() >= 0.9 * 0.04 - 1e-12
    assert sim["planned"].max() <= 1.2 * 0.04 + 1e-12


def test_guardrails_cut_after_crash_and_raise_after_boom():
    crash = wd.run_withdrawals([-0.4, 0.0, 0.0], wd.guardrails(0.05, 0.2, 0.1))
    # after the crash w/W = 0.05/0.57 > 0.06 -> cut 10%
    assert crash["planned"][0, 1] == pytest.approx(0.045)
    boom = wd.run_withdrawals([1.0, 0.0, 0.0], wd.guardrails(0.05, 0.2, 0.1))
    assert boom["planned"][0, 1] == pytest.approx(0.055)
    flat = wd.run_withdrawals([0.05, 0.05], wd.guardrails(0.05))
    assert flat["planned"][0, 1] == pytest.approx(0.05)


def test_order_irrelevant_without_withdrawals_and_rearrangement_bounds():
    rng = np.random.default_rng(4)
    r = rng.normal(0.05, 0.18, 8).clip(-0.6, 1)
    res = wd.sequence_risk(r, 0.05, n_perm=0)
    t = res["orders"]
    np.testing.assert_allclose(
        t["terminal_no_withdrawal"].astype(float), np.prod(1 + r), rtol=1e-12
    )
    # brute force over every permutation: worst-first / best-first are extremes
    allp = np.array(list(itertools.permutations(r)))
    smax = wd.max_sustainable_rate(allp)
    assert t.loc["worst_first", "safemax"] == pytest.approx(smax.min())
    assert t.loc["best_first", "safemax"] == pytest.approx(smax.max())
    assert res["wealth_at_risk"].sum() == pytest.approx(1.0)


def test_sequence_permutations_percentile(history):
    res = wd.sequence_risk(history.iloc[:30], 0.04, n_perm=500, seed=0)
    assert 0 <= res["original_percentile"] <= 1
    assert len(res["perm_safemax"]) == 500
    lo, hi = res["orders"].loc[["worst_first", "best_first"], "safemax"]
    assert res["perm_safemax"].min() >= lo - 1e-12
    assert res["perm_safemax"].max() <= hi + 1e-12


def test_historical_cohorts_and_sequence_effect(history):
    co = wd.historical_cohorts(history, horizon=30, rule=0.04)
    assert len(co) == len(history) - 30 + 1
    assert co.index[0] == 1900
    win = history.iloc[5:35].to_numpy()
    assert co["safemax"].iloc[5] == pytest.approx(wd.max_sustainable_rate(win))
    assert (co["success"] == (co["safemax"] >= 0.04)).all()
    s = wd.cohort_summary(co)
    # sequence effect: early returns explain SAFEMAX far more than late ones
    assert s["corr_first"] > s["corr_last"] + 0.2
    assert s["safemax_min"] <= s["safemax_median"]


def test_bootstrap_paths_blocks(history):
    p = wd.bootstrap_paths(history, horizon=31, n_paths=50, block=5, seed=0)
    assert p.shape == (50, 31)
    vals = history.to_numpy()
    pos = {v: i for i, v in enumerate(vals)}
    i0 = [pos[v] for v in p[0, :5]]
    assert np.all(np.diff(i0) == 1)  # first block is contiguous


def test_success_curve_consistent_with_swr(history):
    res = wd.success_curve(history, horizon=30, n_paths=4000, seed=1)
    t = res["table"]
    assert (np.diff(t["success"].to_numpy()) <= 1e-12).all()
    assert ((t["ci_low"] <= t["success"]) & (t["success"] <= t["ci_high"])).all()
    swr = res["swr"]
    assert swr[0.95] <= swr[0.9]
    paths = wd.bootstrap_paths(history, 30, 4000, seed=1)
    sim = wd.run_withdrawals(paths, wd.fixed_real(swr[0.9] * 0.999999))
    assert 1 - sim["depleted"].mean() == pytest.approx(0.9, abs=0.002)


def test_compare_rules_table(history):
    paths = wd.bootstrap_paths(history, 30, 500, seed=2)
    tab = wd.compare_rules(
        paths,
        [wd.fixed_real(0.05), wd.percent_of_portfolio(0.05), wd.guardrails(0.05)],
    )
    assert tab.loc["percent 5.00%", "success"] == 1.0
    assert tab.loc["fixed 5.00%", "spend_vol"] == pytest.approx(0.0)
    assert tab.loc["percent 5.00%", "spend_vol"] > 0
    assert tab["success"].between(0, 1).all()
    tab2 = wd.compare_rules(history, [0.04], horizon=30, n_paths=200, seed=0)
    assert list(tab2.index) == ["fixed 4.00%"]


def test_ruin_probability_matches_monte_carlo():
    mu, sigma, rate = 0.05, 0.2, 0.04
    p = wd.ruin_probability(rate, mu, sigma)
    rng = np.random.default_rng(5)
    n, dt, years = 4000, 0.02, 250
    W = np.ones(n)
    alive = np.ones(n, bool)
    for _ in range(int(years / dt)):
        z = rng.standard_normal(n)
        W = W * np.exp((mu - sigma**2 / 2) * dt + sigma * np.sqrt(dt) * z) - rate * dt
        alive &= W > 0
        W = np.where(alive, W, 0.0)
        if np.all(W[alive] > 50):
            break
    mc = 1 - alive.mean()
    assert 0.1 < p < 0.9
    assert mc == pytest.approx(p, abs=0.03)


def test_ruin_probability_edges():
    assert wd.ruin_probability(0.04, 0.01, 0.2) == 1.0  # nu <= 0
    assert wd.ruin_probability(0.0, 0.05, 0.2) == 0.0
    v = wd.ruin_probability([0.02, 0.04, 0.06], 0.05, 0.15)
    assert np.all(np.diff(v) > 0)


def test_to_real():
    r = pd.Series([0.1, 0.0], index=[2000, 2001])
    pi = pd.Series([0.1, 0.02], index=[2000, 2001])
    out = wd.to_real(r, pi)
    assert out.iloc[0] == pytest.approx(0.0)
    assert out.iloc[1] == pytest.approx(1 / 1.02 - 1)


def test_validation():
    with pytest.raises(ValueError):
        wd.run_withdrawals([0.1, -1.0], 0.04)
    with pytest.raises(ValueError):
        wd.run_withdrawals([0.1, np.nan], 0.04)
    with pytest.raises(ValueError):
        wd.percent_of_portfolio(1.2)
    with pytest.raises(ValueError):
        wd.floor_ceiling(0.04, floor=1.1)
    with pytest.raises(ValueError):
        wd.Rule("bogus", 0.04)
    with pytest.raises(TypeError):
        wd.run_withdrawals([0.1], "4%")
    with pytest.raises(ValueError):
        wd.historical_cohorts([0.1, 0.2], horizon=5)


def test_plots_and_dashboard(history):
    co = wd.historical_cohorts(history, 30)
    assert wd.cohort_plot(co, 0.04) is not None
    res = wd.success_curve(history, horizon=30, n_paths=300, seed=0)
    assert wd.success_curve_plot(res) is not None
    paths = wd.bootstrap_paths(history, 30, 200, seed=0)
    assert wd.wealth_fan_plot(paths, wd.guardrails(0.05)) is not None
    assert wd.sequence_plot(wd.sequence_risk(history.iloc[:30], n_perm=0)) is not None
    fig = wd.withdrawal_dashboard(history, n_paths=300)
    assert len(fig.axes) >= 4
    plt.close("all")
