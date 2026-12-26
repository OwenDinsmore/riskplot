"""Tests for riskplot.charts.pdvalidation."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts.pdvalidation import (  # noqa: E402
    PDValidation,
    auc_delong,
    auc_drop_test,
    calibration_tests,
    compare_auc,
    grade_calibration,
    grade_concentration,
    master_scale,
    pdvalidation_dashboard,
    plot_cap_curve,
    plot_grade_calibration,
    plot_grade_mix,
    plot_traffic_light,
    population_stability,
    rank_ordering,
)


def _portfolio(n=20000, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    pd_ = np.exp(rng.normal(np.log(0.01), 1.0, n)).clip(0.0003, 0.6)
    y = (rng.random(n) < np.clip(pd_ * scale, 0, 1)).astype(int)
    return pd_, y


def _brute_auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    return ((diff > 0) + 0.5 * (diff == 0)).mean()


def test_master_scale_edges_and_labels():
    g = master_scale([0.0005, 0.0006, 0.2, 1.0])
    assert list(g) == ["G01", "G02", "G09", "G10"]
    with pytest.raises(ValueError):
        master_scale([0.5], edges=[0.1, 0.2])
    with pytest.raises(ValueError):
        master_scale([0.05], edges=[0.2, 0.1])


def test_input_validation():
    with pytest.raises(ValueError):
        grade_calibration([0.1, 1.2], [0, 1])
    with pytest.raises(ValueError):
        grade_calibration([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError):
        grade_calibration([0.1], [0, 1])


def test_binomial_and_jeffreys_match_scipy():
    pd_ = np.full(1000, 0.02)
    y = np.zeros(1000)
    y[:30] = 1
    cal = grade_calibration(pd_, y, ["A"] * 1000)
    r = cal.loc["A"]
    assert r["n"] == 1000 and r["defaults"] == 30
    assert r["p_binomial"] == pytest.approx(stats.binom.sf(29, 1000, 0.02))
    assert r["p_jeffreys"] == pytest.approx(stats.beta.cdf(0.02, 30.5, 970.5))
    assert r["p_binomial"] + r["p_binomial_over"] == pytest.approx(
        1 + stats.binom.pmf(30, 1000, 0.02)
    )
    assert r["odr_lo"] < 0.03 < r["odr_hi"]
    assert r["traffic_light"] == "yellow"  # p ~ 0.016


def test_jeffreys_interval_boundaries():
    cal = grade_calibration([0.01] * 50 + [0.5] * 4, [0] * 50 + [1] * 4)
    assert cal["odr_lo"].iloc[0] == 0.0
    assert cal["odr_hi"].iloc[-1] == 1.0


def test_calibrated_portfolio_is_mostly_green():
    p, y = _portfolio()
    cal = grade_calibration(p, y)
    assert list(cal["pd"]) == sorted(cal["pd"])
    assert (cal["traffic_light"] == "red").sum() == 0
    t = calibration_tests(p, y)
    assert t["p_total"] > 0.01 and t["p_hl"] > 0.01
    assert abs(t["spiegelhalter_z"]) < 3


def test_underestimated_pds_go_red():
    p, y = _portfolio(scale=1.6)
    v = PDValidation(p, y)
    assert (v.calibration["traffic_light"] == "red").sum() >= 3
    assert v.tests["p_total"] < 1e-6
    assert v.tests["p_hl"] < 1e-6
    assert v.tests["spiegelhalter_z"] > 3
    assert any("PD too low" in f for f in v.findings())


def test_overestimated_pds_flag_conservatism():
    p, y = _portfolio(scale=0.5)
    v = PDValidation(p, y)
    assert v.tests["p_total_over"] < 1e-6
    assert any("conservative" in f for f in v.findings())


def test_grade_pd_override_and_missing():
    p, y = _portfolio(n=5000)
    g = master_scale(p)
    gp = {k: 0.5 for k in np.unique(g)}
    cal = grade_calibration(p, y, g, grade_pd=gp)
    assert (cal["pd"] == 0.5).all()
    with pytest.raises(ValueError):
        grade_calibration(p, y, g, grade_pd={"G01": 0.1})


def test_vasicek_test_is_more_lenient():
    pd_ = np.full(5000, 0.02)
    y = np.zeros(5000)
    y[:140] = 1  # ODR 2.8%
    cal = grade_calibration(pd_, y, ["A"] * 5000, rho=0.12)
    assert cal["p_binomial"].iloc[0] < 0.001
    assert cal["p_vasicek"].iloc[0] > 0.2
    with pytest.raises(ValueError):
        grade_calibration(pd_, y, ["A"] * 5000, rho=1.5)


def test_poisson_binomial_approx_close_to_exact():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.001, 0.1, 400)
    # exact Poisson-binomial via DP
    dist = np.zeros(p.size + 1)
    dist[0] = 1
    for q in p:
        dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
        dist[0] *= 1 - q
    D = int(round(p.sum() + 2 * np.sqrt((p * (1 - p)).sum())))
    y = np.zeros(p.size)
    y[:D] = 1
    t = calibration_tests(p, y)
    assert t["p_total"] == pytest.approx(dist[D:].sum(), abs=0.01)


def test_hosmer_lemeshow_df_options():
    p, y = _portfolio(n=5000)
    k = calibration_tests(p, y)
    k2 = calibration_tests(p, y, hl_df="k-2")
    assert k2["hl_df"] == k["hl_df"] - 2
    assert k2["p_hl"] < k["p_hl"]
    with pytest.raises(ValueError):
        calibration_tests(p, y, hl_df="x")


def test_rank_ordering_detects_inversion():
    g = ["A"] * 1000 + ["B"] * 1000 + ["C"] * 1000
    pd_ = [0.01] * 1000 + [0.03] * 1000 + [0.05] * 1000
    y = np.zeros(3000)
    y[:10] = 1  # A: 1%
    y[1000:1080] = 1  # B: 8%
    y[2000:2020] = 1  # C: 2%  -> inverted vs B
    ro = rank_ordering(pd_, y, g)
    assert list(ro["better"]) == ["A", "B"]
    assert not ro.iloc[0]["inverted"]
    assert ro.iloc[1]["inverted"] and ro.iloc[1]["significant"]
    v = PDValidation(pd_, y, grade=g)
    assert any("rank-ordering break" in f for f in v.findings())


def test_auc_delong_matches_bruteforce_and_ties():
    rng = np.random.default_rng(1)
    s = rng.integers(0, 6, 400).astype(float)  # heavy ties
    y = (rng.random(400) < 0.1 + 0.08 * s).astype(int)
    d = auc_delong(s, y)
    assert d["auc"] == pytest.approx(_brute_auc(s, y))
    assert d["ar"] == pytest.approx(2 * d["auc"] - 1)
    assert d["auc_lo"] < d["auc"] < d["auc_hi"]


def test_delong_se_close_to_bootstrap():
    p, y = _portfolio(n=4000, seed=5)
    d = auc_delong(p, y)
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(300):
        i = rng.integers(0, p.size, p.size)
        if y[i].sum() in (0, i.size):
            continue
        boots.append(auc_delong(p[i], y[i])["auc"])
    assert d["auc_se"] == pytest.approx(np.std(boots), rel=0.25)


def test_auc_needs_both_classes():
    with pytest.raises(ValueError):
        auc_delong([0.1, 0.2], [0, 0])


def test_compare_auc_paired():
    p, y = _portfolio(n=8000, seed=2)
    rng = np.random.default_rng(9)
    noisy = np.log(p) + rng.normal(0, 2.0, p.size)
    c = compare_auc(p, noisy, y)
    assert c["auc_a"] > c["auc_b"] and c["p_value"] < 0.01
    same = compare_auc(p, 2 * p, y)
    assert same["diff"] == pytest.approx(0) and same["p_value"] == 1.0


def test_auc_drop_test():
    p, y = _portfolio(n=8000, seed=4)
    cur = auc_delong(p, y)["auc"]
    assert auc_drop_test(p, y, cur)["p_value"] == pytest.approx(0.5)
    assert auc_drop_test(p, y, min(cur + 0.1, 1))["p_value"] < 0.01
    v = PDValidation(p, y, auc_initial=min(cur + 0.1, 1))
    assert any("AUC fell" in f for f in v.findings())
    with pytest.raises(ValueError):
        auc_drop_test(p, y, 1.5)


def test_concentration():
    c = grade_concentration(["A", "B", "C", "D"])
    assert c["hhi"] == pytest.approx(0.25) and c["hhi_normalised"] == pytest.approx(0)
    c = grade_concentration(["A"] * 9 + ["B"], exposure=[1] * 9 + [91])
    assert c["max_grade"] == "B" and c["max_share"] == pytest.approx(0.91)
    assert grade_concentration(["A", "A"])["hhi_normalised"] == 1.0
    with pytest.raises(ValueError):
        grade_concentration(["A"], exposure=[-1])


def test_population_stability():
    g = ["A"] * 50 + ["B"] * 50 + ["A"] * 50 + ["B"] * 50 + ["A"] * 90 + ["B"] * 10
    t = [2024] * 100 + [2025] * 100 + [2026] * 100
    s = population_stability(g, t)
    assert s.attrs["reference"] == 2024
    assert s.loc[2024, "psi"] == pytest.approx(0)
    assert s.loc[2025, "status"] == "stable"
    expected = (0.9 - 0.5) * np.log(0.9 / 0.5) + (0.1 - 0.5) * np.log(0.1 / 0.5)
    assert s.loc[2026, "psi"] == pytest.approx(expected)
    assert s.loc[2026, "status"] == "shifted"
    with pytest.raises(ValueError):
        population_stability(g, t, reference=1999)


def test_psi_handles_empty_grade():
    s = population_stability(["A", "A", "B", "A"], [1, 1, 1, 2])
    assert np.isfinite(s.loc[2, "psi"]) and s.loc[2, "psi"] > 0.25


def test_full_report_with_periods_and_plots():
    p1, y1 = _portfolio(n=6000, seed=10)
    p2, y2 = _portfolio(n=6000, seed=11, scale=1.5)
    p = np.r_[p1, p2 * 1.8].clip(0, 1)
    y = np.r_[y1, y2]
    per = np.r_[[2025] * 6000, [2026] * 6000]
    v = PDValidation(p, y, period=per, exposure=np.ones(p.size), rho=0.12)
    assert set(v.by_period["period"]) == {2025, 2026}
    assert "p_vasicek" in v.calibration
    assert v.stability.loc[2026, "psi"] > 0.1
    s = v.summary()
    assert s["grades"] == len(v.calibration)
    assert s["green"] + s["yellow"] + s["red"] == s["grades"]
    md = v.to_markdown()
    assert "| grade |" in md and "### Findings" in md
    assert any("grade mix" in f for f in v.findings())
    fig = v.plot()
    assert len(fig.axes) >= 4
    plt.close("all")


def test_individual_plots_and_errors():
    p, y = _portfolio(n=3000, seed=6)
    v = PDValidation(p, y)
    assert plot_grade_calibration(v) is not None
    ax = plot_cap_curve(p, y)
    assert "AR" in ax.get_title()
    with pytest.raises(ValueError):
        plot_traffic_light(v)
    with pytest.raises(ValueError):
        plot_grade_mix(v)
    fig = pdvalidation_dashboard(v)
    assert len(fig.axes) == 4
    bp = pd.concat(
        [grade_calibration(p, y).reset_index().assign(period=k) for k in (1, 2)]
    )
    assert plot_traffic_light(bp) is not None
    plt.close("all")
