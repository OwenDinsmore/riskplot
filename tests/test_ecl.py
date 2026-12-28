"""Tests for riskplot.charts.ecl."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import ecl  # noqa: E402

MATRIX = pd.DataFrame(
    [
        [0.90, 0.08, 0.015, 0.005],
        [0.05, 0.85, 0.08, 0.02],
        [0.01, 0.09, 0.80, 0.10],
        [0.0, 0.0, 0.0, 1.0],
    ],
    index=["A", "B", "C", "D"],
    columns=["A", "B", "C", "D"],
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture
def curves():
    return ecl.cumulative_pd_from_matrix(MATRIX, 10)


def _book():
    return pd.DataFrame(
        {
            "loan_id": [1, 2, 3, 4, 5],
            "grade": ["A", "B", "C", "C", "B"],
            "origination_grade": ["A", "A", "B", "C", "B"],
            "balance": [1000.0, 2000.0, 500.0, 800.0, 300.0],
            "term": [5, 7, 3, 4, 2.5],
            "rate": [0.05, 0.06, 0.08, 0.07, 0.0],
            "lgd": [0.4, 0.45, 0.5, 0.5, 0.6],
            "days_past_due": [0, 0, 0, 0, 120],
        }
    )


def test_matrix_cumulative_matches_matrix_power(curves):
    P = MATRIX.to_numpy()
    p3 = np.linalg.matrix_power(P, 3)[:, -1]
    np.testing.assert_allclose(curves[3].to_numpy(), p3[:3])
    assert list(curves.index) == ["A", "B", "C"]
    assert (curves.diff(axis=1).iloc[:, 1:] >= -1e-12).all().all()
    np.testing.assert_allclose(curves[1], [0.005, 0.02, 0.10])


def test_matrix_validation():
    with pytest.raises(ValueError):
        ecl.cumulative_pd_from_matrix(np.array([[0.5, 0.4], [0, 1]]), 3)
    with pytest.raises(ValueError):
        ecl.cumulative_pd_from_matrix(np.ones((2, 3)) / 3, 3)


def test_default_state_made_absorbing():
    P = np.array([[0.9, 0.1], [0.3, 0.7]])  # default row not absorbing
    c = ecl.cumulative_pd_from_matrix(P, 2, grades=["A", "D"], default_state="D")
    np.testing.assert_allclose(c.loc["A"].to_numpy(), [0.1, 1 - 0.81])


def test_constant_hazard_and_marginal():
    c = ecl.constant_hazard_curve(0.02, 5)
    m = ecl.marginal_pd(c)
    np.testing.assert_allclose(m, 0.02 * 0.98 ** np.arange(5))
    np.testing.assert_allclose(m.sum(), c.iloc[-1])


def test_marginal_fractional_and_extrapolated():
    c = ecl.constant_hazard_curve(0.1, 3).to_numpy()
    m = ecl.marginal_pd(c, 2.5)
    assert len(m) == 3
    np.testing.assert_allclose(m[2], 0.5 * (c[2] - c[1]))
    m5 = ecl.marginal_pd(c, 5)  # flat-hazard extrapolation beyond curve
    np.testing.assert_allclose(m5, 0.1 * 0.9 ** np.arange(5))


def test_curve_validation():
    with pytest.raises(ValueError):
        ecl.marginal_pd([0.1, 0.05])
    with pytest.raises(ValueError):
        ecl.marginal_pd([0.1, 1.2])


def test_conditional_curve_averages_to_unconditional():
    c = ecl.constant_hazard_curve(0.03, 1).to_numpy()
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    avg = sum(wi * ecl.conditional_curve(c, 0.2, xi)[0] for xi, wi in zip(x, w))
    np.testing.assert_allclose(avg, 0.03, rtol=1e-6)


def test_conditional_curve_direction_and_reversion():
    c = ecl.constant_hazard_curve(0.02, 5).to_numpy()
    down = ecl.conditional_curve(c, 0.15, [-2, -1])
    up = ecl.conditional_curve(c, 0.15, 1.5)
    assert down[0] > c[0] > up[0]
    # after the path, the hazard reverts to the unconditional 2%
    h4 = (down[3] - down[2]) / (1 - down[2])
    np.testing.assert_allclose(h4, 0.02)
    # z = 0 is the median economy, below the mean (TTC) PD for low PDs
    assert ecl.conditional_curve(c, 0.15, 0.0)[0] < c[0]
    with pytest.raises(ValueError):
        ecl.conditional_curve(c, 1.0, 0)


def test_ead_schedules():
    b = ecl.ead_schedule(1000, 0.05, 3, "bullet")
    np.testing.assert_allclose(b, [1000, 1000, 1000])
    lin = ecl.ead_schedule(900, 0.05, 3, "linear")
    np.testing.assert_allclose(lin, [900, 600, 300])
    ann = ecl.ead_schedule(1000, 0.05, 3)
    pmt = 1000 * 0.05 / (1 - 1.05**-3)
    np.testing.assert_allclose(ann[1], 1000 * 1.05 - pmt)
    np.testing.assert_allclose(ann[2] * 1.05 - pmt, 0, atol=1e-9)
    np.testing.assert_allclose(ecl.ead_schedule(100, 0.0, 4), [100, 75, 50, 25])
    rev = ecl.ead_schedule(100, 0.1, 2, "bullet", undrawn=50, ccf=0.6)
    np.testing.assert_allclose(rev, [130, 130])
    with pytest.raises(ValueError):
        ecl.ead_schedule(100, 0.1, 2, "balloon")


def test_lifetime_ecl_closed_form():
    c = ecl.constant_hazard_curve(0.03, 10)
    table, e12, elt = ecl.lifetime_ecl(c, 0.4, 1000.0, eir=0.0, term=5)
    np.testing.assert_allclose(elt, 0.4 * 1000 * (1 - 0.97**5))
    np.testing.assert_allclose(e12, 0.4 * 1000 * 0.03)
    assert len(table) == 5
    _, _, eltd = ecl.lifetime_ecl(c, 0.4, 1000.0, eir=0.05, term=5)
    expected = sum(0.03 * 0.97**t * 400 / 1.05 ** (t + 1) for t in range(5))
    np.testing.assert_allclose(eltd, expected)


def test_stage_allocation_rules():
    loans = pd.DataFrame(
        {
            "pd_origination": [0.01, 0.0001, 0.01, 0.01, 0.01, 0.01, 0.01],
            "pd_current": [0.012, 0.0004, 0.03, 0.012, 0.012, 0.012, 0.03],
            "days_past_due": [0, 0, 0, 45, 0, 95, 0],
            "notches_downgraded": [0, 0, 0, 0, 3, 0, 0],
            "defaulted": [False] * 6 + [True],
        }
    )
    st = ecl.stage_allocation(loans)
    assert st["stage"].tolist() == [1, 1, 2, 2, 2, 3, 3]
    assert st["stage_reason"].tolist() == [
        "performing",
        "performing",  # 4x but tiny absolute increase
        "PD increase",
        "30+ dpd backstop",
        "notch downgrade",
        "90+ dpd",
        "defaulted",
    ]
    lcr = ecl.stage_allocation(loans, low_credit_risk_pd=0.05)
    assert lcr["stage"].tolist() == [1, 1, 1, 2, 1, 3, 3]


def test_portfolio_ifrs9(curves):
    res = ecl.portfolio_ecl(_book(), curves)
    d = res.loans
    assert d["stage"].tolist() == [1, 2, 2, 1, 3]
    # stage 3: LGD x exposure
    np.testing.assert_allclose(d.loc[4, "ecl"], 0.6 * 300)
    s1 = d["stage"] == 1
    np.testing.assert_allclose(d.loc[s1, "ecl"], d.loc[s1, "ecl_12m"])
    s2 = d["stage"] == 2
    np.testing.assert_allclose(d.loc[s2, "ecl"], d.loc[s2, "ecl_lifetime"])
    np.testing.assert_allclose(res.total_ecl, d["ecl"].sum())
    np.testing.assert_allclose(res.by_stage["ecl"].sum(), res.total_ecl)
    # single loan cross-check against lifetime_ecl
    ead = ecl.ead_schedule(1000, 0.05, 5)
    _, e12, _ = ecl.lifetime_ecl(curves.loc["A"], 0.4, ead, 0.05, 5)
    np.testing.assert_allclose(d.loc[0, "ecl"], e12)
    assert "stage" in res.to_markdown()


def test_cecl_lifetime_for_all_and_undiscounted(curves):
    book = _book()
    i9 = ecl.portfolio_ecl(book, curves)
    ce = ecl.portfolio_ecl(book, curves, standard="cecl")
    np.testing.assert_allclose(ce.loans["ecl"], ce.loans["ecl_lifetime"])
    assert ce.total_ecl > i9.total_ecl
    und = ecl.portfolio_ecl(book, curves, standard="cecl", discount_cecl=False)
    assert und.total_ecl > ce.total_ecl
    with pytest.raises(ValueError):
        ecl.portfolio_ecl(book, curves, standard="gaap")


def test_scenarios_weighting_and_gap(curves):
    scen = {
        "upside": {"weight": 0.3, "z": [1.0, 0.5]},
        "base": {"weight": 0.4, "z": [0.0]},
        "downside": {"weight": 0.3, "z": [-1.8, -1.0], "lgd_multiplier": 1.2},
    }
    res = ecl.portfolio_ecl(_book(), curves, scenarios=scen, rho=0.15)
    sc = res.scenarios
    assert sc.loc["downside", "ecl"] > sc.loc["base", "ecl"] > sc.loc["upside", "ecl"]
    np.testing.assert_allclose((sc["weight"] * sc["ecl"]).sum(), res.total_ecl)
    assert res.nonlinearity_gap > 0  # convex losses in the factor
    with pytest.raises(ValueError):
        ecl.portfolio_ecl(_book(), curves, scenarios={"a": (0.5, 0.0)})
    tup = ecl.portfolio_ecl(
        _book(), curves, scenarios={"a": (0.5, 1.0), "b": (0.5, -1.0)}
    )
    assert tup.total_ecl > 0


def test_missing_columns_and_grade(curves):
    with pytest.raises(ValueError):
        ecl.portfolio_ecl(pd.DataFrame({"grade": ["A"]}), curves)
    b = _book()
    b.loc[0, "grade"] = "Z"
    with pytest.raises(KeyError):
        ecl.portfolio_ecl(b, curves)


def test_given_stage_overrides(curves):
    b = _book().assign(stage=[2, 2, 2, 2, 2])
    res = ecl.portfolio_ecl(b, curves)
    np.testing.assert_allclose(res.loans["ecl"], res.loans["ecl_lifetime"])


def test_cliff_effect(curves):
    res = ecl.portfolio_ecl(_book(), curves)
    ce = ecl.cliff_effect(res)
    assert ce["all_stage1"] <= ce["booked"] <= ce["all_lifetime"]
    np.testing.assert_allclose(
        ce["booked"] - ce["all_stage1"], ce["stage2_lifetime_uplift"]
    )


def test_ecl_movement_reconciles(curves):
    prev = ecl.portfolio_ecl(_book(), curves)
    b = _book().iloc[1:].copy()  # loan 1 repaid
    b.loc[3, "grade"] = "B"  # loan 4 improves... and loan 2 deteriorates
    b.loc[1, "days_past_due"] = 100
    b = pd.concat(
        [
            b,
            pd.DataFrame(
                {
                    "loan_id": [9],
                    "grade": ["A"],
                    "origination_grade": ["A"],
                    "balance": [400.0],
                    "term": [3],
                    "rate": [0.04],
                    "lgd": [0.4],
                    "days_past_due": [0],
                }
            ),
        ],
        ignore_index=True,
    )
    cur = ecl.portfolio_ecl(b, curves)
    mv = ecl.ecl_movement(prev, cur)
    amt = mv["amount"]
    np.testing.assert_allclose(amt.iloc[:-1].sum(), amt["closing allowance"])
    assert amt["derecognitions"] < 0 and amt["new originations"] > 0
    assert "stage 2 → 3" in mv.index
    with pytest.raises(ValueError):
        ecl.ecl_movement(prev.loans.drop(columns="loan_id"), cur)


def test_plots(curves):
    scen = {"up": (0.25, 1.0), "base": (0.5, 0.0), "down": (0.25, -1.5)}
    res = ecl.portfolio_ecl(_book(), curves, scenarios=scen)
    mv = ecl.ecl_movement(ecl.portfolio_ecl(_book(), curves), res)
    for fn, arg in [
        (ecl.pd_term_structure_plot, curves),
        (ecl.stage_summary_plot, res),
        (ecl.scenario_ecl_plot, res),
        (ecl.ecl_movement_plot, mv),
        (ecl.ecl_profile_plot, res),
    ]:
        fig, ax = fn(arg)
        assert fig is not None
    fig, axes = ecl.ecl_dashboard(res, curves=curves, movement=mv)
    assert axes.shape == (2, 2)
    np.testing.assert_allclose(res.profile.to_numpy().sum(), res.total_ecl)
