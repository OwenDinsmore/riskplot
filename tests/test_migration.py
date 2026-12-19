"""Tests for riskplot.charts.migration (rating transition matrices)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm

import riskplot
from riskplot.charts.migration import (
    SP_SCALE,
    TransitionMatrix,
    cumulative_default_curve,
    migration_heatmap,
    rating_grade,
    transition_matrix,
)

GRADES = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D"]
TRUE_P = np.array(
    [
        [0.90, 0.08, 0.015, 0.004, 0.001, 0, 0, 0],
        [0.01, 0.90, 0.07, 0.015, 0.004, 0.001, 0, 0],
        [0.001, 0.02, 0.91, 0.06, 0.006, 0.002, 0.0005, 0.0005],
        [0, 0.002, 0.04, 0.89, 0.05, 0.01, 0.004, 0.004],
        [0, 0, 0.003, 0.06, 0.83, 0.08, 0.012, 0.015],
        [0, 0, 0.002, 0.004, 0.06, 0.83, 0.06, 0.044],
        [0, 0, 0, 0.002, 0.01, 0.11, 0.6, 0.278],
        [0, 0, 0, 0, 0, 0, 0, 1],
    ]
)
TRUE_P = TRUE_P / TRUE_P.sum(axis=1, keepdims=True)


@pytest.fixture(scope="module")
def markov_panel():
    """Annual Jan-1 ratings simulated from TRUE_P, 3000 issuers x 16 years."""
    rng = np.random.default_rng(0)
    rows = []
    for e in range(3000):
        s = int(rng.integers(0, 7))
        for y in range(2000, 2016):
            rows.append((f"e{e}", pd.Timestamp(f"{y}-01-01"), GRADES[s]))
            if s == 7:
                break
            s = int(rng.choice(8, p=TRUE_P[s]))
    return pd.DataFrame(rows, columns=["entity", "date", "rating"])


def _panel(records):
    return pd.DataFrame(records, columns=["entity", "date", "rating"])


# -- cohort estimator --------------------------------------------------------


def test_cohort_recovers_simulated_matrix(markov_panel):
    tm = transition_matrix(markov_panel, scale=GRADES)
    assert isinstance(tm, TransitionMatrix)
    assert tm.n_cohorts == 15
    assert list(tm.probabilities.index) == GRADES[:7]
    assert list(tm.probabilities.columns) == GRADES
    np.testing.assert_allclose(tm.probabilities.sum(axis=1), 1.0)
    err = (tm.probabilities.to_numpy() - TRUE_P[:7]).__abs__().max()
    assert err < 0.02
    assert tm.exposure.sum() == tm.counts.to_numpy().sum()
    # Monotone default rates by grade in the simulated world.
    dr = tm.default_rates
    assert dr["CCC/C"] > dr["B"] > dr["BB"] > dr["BBB"]


def test_cohort_counts_hand_example():
    # A: AA all along. B: BBB -> BB mid-2001. C: BB -> D in Mar-2001 then
    # re-rated B (default inside the window still counts). D: A, withdrawn 2001.
    df = _panel(
        [
            ("A", "2000-01-01", "AA"),
            ("B", "2000-01-01", "BBB"),
            ("B", "2001-06-30", "BB"),
            ("C", "2000-01-01", "BB"),
            ("C", "2000-03-01", "D"),
            ("C", "2000-09-01", "B"),
            ("D", "2000-01-01", "A"),
            ("D", "2000-07-01", "NR"),
            ("E", "1999-05-01", "B"),
        ]
    )
    tm = transition_matrix(df, cohorts=["2000-01-01"], end="2002-01-01")
    c = tm.counts
    assert c.loc["AA", "AA"] == 1
    assert c.loc["BBB", "BBB"] == 1  # downgrade came after the 1y window
    assert c.loc["BB", "D"] == 1
    assert c.loc["A", "NR"] == 1
    assert c.loc["B", "B"] == 1  # rated before the cohort date still counts
    assert "SD" not in c.columns  # unobserved alternative default label hidden
    s = tm.summary()
    assert s.loc["A", "withdrawn"] == 1.0
    assert s.loc["BB", "default"] == 1.0
    assert s.loc["BB", "downgrade"] == 0.0  # default is not a downgrade
    adj = transition_matrix(
        df, cohorts=["2000-01-01"], end="2002-01-01", include_withdrawn=False
    )
    assert "NR" not in adj.probabilities.columns
    assert "A" not in adj.probabilities.index  # only withdrawn obs dropped
    np.testing.assert_allclose(adj.probabilities.sum(axis=1), 1.0)


def test_entities_in_default_or_withdrawn_excluded_from_cohort():
    df = _panel(
        [
            ("X", "2000-01-01", "D"),
            ("Y", "1999-01-01", "NR"),
            ("Z", "2000-01-01", "BBB"),
            ("Z", "2001-06-01", "BBB"),
        ]
    )
    tm = transition_matrix(df, cohorts=["2000-01-01"])
    assert list(tm.probabilities.index) == ["BBB"]
    assert tm.exposure["BBB"] == 1


def test_default_cohorts_fit_inside_window():
    df = _panel(
        [("A", f"{y}-03-15", "A") for y in range(2000, 2006)]
        + [("B", "2000-02-01", "BB")]
    )
    tm = transition_matrix(df)
    # YS cohorts on/after 2000-03-15 whose 1y window ends by 2005-03-15.
    assert tm.n_cohorts == 4
    tm2 = transition_matrix(df, horizon=2.0)
    assert tm2.n_cohorts == 3


def test_grades_collapse_and_scale_inference():
    assert rating_grade("AA-") == "AA"
    assert rating_grade("CC") == "CCC/C"
    assert rating_grade("Baa2") == "Baa"
    assert rating_grade("Caa1") == "Caa/C"
    assert rating_grade("SD") == "D"
    assert rating_grade("weird") == "weird"
    df = _panel(
        [
            ("A", "2000-01-01", "AA+"),
            ("A", "2000-06-01", "AA-"),
            ("B", "2000-01-01", "BB+"),
            ("B", "2000-08-01", "SD"),
        ]
    )
    notched = transition_matrix(df, cohorts=["2000-01-01"], end="2001-06-01")
    assert notched.scale == list(SP_SCALE)
    assert notched.counts.loc["BB+", "SD"] == 1
    graded = transition_matrix(
        df, cohorts=["2000-01-01"], end="2001-06-01", grades=True
    )
    assert graded.counts.loc["AA", "AA"] == 1
    assert graded.counts.loc["BB", "D"] == 1
    moodys = _panel([("A", "2000-01-01", "Baa1"), ("A", "2000-05-01", "Ba2")])
    tm = transition_matrix(moodys, cohorts=["2000-01-01"], end="2001-01-01")
    assert tm.counts.loc["Baa1", "Ba2"] == 1
    assert tm.summary().loc["Baa1", "downgrade"] == 1.0


def test_input_validation_and_warnings():
    df = _panel([("A", "2000-01-01", "AA"), ("A", "2001-06-01", "A")])
    with pytest.raises(TypeError):
        transition_matrix(df.to_numpy())
    with pytest.raises(ValueError, match="missing column"):
        transition_matrix(df.rename(columns={"rating": "r"}))
    with pytest.raises(ValueError, match="method"):
        transition_matrix(df, method="markov")
    with pytest.raises(ValueError, match="horizon"):
        transition_matrix(df, horizon=0)
    with pytest.raises(ValueError, match="not in scale"):
        transition_matrix(df, scale=["AA", "BBB", "D"])
    with pytest.raises(ValueError, match="infer"):
        transition_matrix(
            _panel([("A", "2000-01-01", "low"), ("A", "2002-01-01", "high")])
        )
    with pytest.raises(ValueError, match="no cohort"):
        transition_matrix(df, horizon=5)
    with pytest.raises(ValueError, match="duplicate"):
        transition_matrix(df, scale=["AA", "AA", "A"])
    with_nan = pd.concat([df, _panel([("B", None, "AA")])])
    with pytest.warns(UserWarning, match="missing"):
        transition_matrix(with_nan, end="2002-01-01")
    conflict = pd.concat([df, _panel([("A", "2000-01-01", "BBB")])])
    with pytest.warns(UserWarning, match="conflicting"):
        tm = transition_matrix(conflict, cohorts=["2000-01-01"])
    assert "BBB" in tm.probabilities.index  # last row of the duplicate wins


def test_custom_scale_and_column_names():
    df = pd.DataFrame(
        {
            "issuer": ["a", "a", "b", "b"],
            "asof": ["2000-01-01", "2000-06-01", "2000-01-01", "2000-04-01"],
            "grade": ["1", "2", "2", "X"],
        }
    )
    tm = transition_matrix(
        df,
        entity="issuer",
        date="asof",
        rating="grade",
        scale=["1", "2", "3", "X"],
        default_states=["X"],
        cohorts=["2000-01-01"],
        end="2001-01-01",
    )
    assert tm.counts.loc["1", "2"] == 1
    assert tm.counts.loc["2", "X"] == 1
    assert tm.default_rates["2"] == 1.0


# -- duration estimator ------------------------------------------------------


def test_duration_generator_hand_example():
    # One issuer: BB for 1y, B for 0.5y, then default; observation ends later.
    df = _panel(
        [
            ("A", "2000-01-01", "BB"),
            ("A", "2000-12-31 06:00", "B"),
            ("A", "2001-07-01 21:00", "D"),
            ("Z", "2000-01-01", "BB"),
            ("Z", "2002-12-31 18:00", "BB"),
        ]
    )
    tm = transition_matrix(df, method="duration", end="2002-12-31 18:00")
    g = tm.generator
    # Time in BB: A 1y + Z 3y; one BB->B move. Time in B: 0.5y; one B->D.
    assert tm.exposure["BB"] == pytest.approx(4.0, rel=1e-3)
    assert tm.exposure["B"] == pytest.approx(0.5, rel=1e-3)
    assert g.loc["BB", "B"] == pytest.approx(0.25, rel=1e-3)
    assert g.loc["B", "D"] == pytest.approx(2.0, rel=1e-3)
    np.testing.assert_allclose(g.sum(axis=1), 0.0, atol=1e-12)
    # Indirect BB -> B -> D within a year: positive PD with no direct BB->D.
    assert tm.counts.loc["BB", "D"] == 0
    assert tm.default_rates["BB"] > 0
    expected = expm(g.to_numpy())
    np.testing.assert_allclose(
        tm.probabilities.loc["BB"].to_numpy(),
        expected[list(g.index).index("BB")],
        atol=1e-12,
    )


def test_duration_withdrawal_censors_and_window_clips():
    df = _panel(
        [
            ("A", "1990-01-01", "A"),
            ("A", "2001-01-01", "NR"),
            ("A", "2002-01-01", "BBB"),
        ]
    )
    tm = transition_matrix(df, method="duration", start="2000-01-01", end="2003-01-01")
    # A: 2000-01-01..2001-01-01 (clipped start), BBB: 2002..2003; NR gap excluded.
    assert tm.exposure["A"] == pytest.approx(366 / 365.25, rel=1e-6)
    assert tm.exposure["BBB"] == pytest.approx(365 / 365.25, rel=1e-6)
    assert tm.counts.to_numpy().sum() == 0  # moves to/from NR are not transitions


def test_duration_close_to_cohort_on_simulated_panel(markov_panel):
    c = transition_matrix(markov_panel, scale=GRADES)
    d = transition_matrix(markov_panel, scale=GRADES, method="duration")
    np.testing.assert_allclose(d.probabilities.sum(axis=1), 1.0)
    assert (d.probabilities.to_numpy() >= 0).all()
    diag_c = np.diag(c.probabilities.loc[:, GRADES[:7]].to_numpy())
    diag_d = np.diag(d.probabilities.loc[:, GRADES[:7]].to_numpy())
    # AAA..B agree closely; CCC/C is volatile enough that unobserved intra-year
    # round trips (annual snapshots) make the estimators differ more.
    np.testing.assert_allclose(diag_c[:6], diag_d[:6], atol=0.03)
    assert abs(diag_c[6] - diag_d[6]) < 0.1


# -- extrapolation -----------------------------------------------------------


def test_to_horizon_and_cumulative_default(markov_panel):
    tm = transition_matrix(markov_panel, scale=GRADES)
    sq = tm.square()
    assert list(sq.index) == GRADES
    assert sq.loc["D", "D"] == 1.0
    np.testing.assert_allclose(sq.sum(axis=1), 1.0)
    p5 = tm.to_horizon(5)
    np.testing.assert_allclose(p5.to_numpy(), np.linalg.matrix_power(sq.to_numpy(), 5))
    with pytest.raises(ValueError, match="whole multiples"):
        tm.to_horizon(1.5)
    with pytest.raises(ValueError):
        tm.to_horizon(0)
    cdr = tm.cumulative_default([1, 3, 5, 10])
    assert list(cdr.index) == GRADES[:7]
    assert (cdr.diff(axis=1).iloc[:, 1:] >= -1e-12).all().all()  # non-decreasing
    np.testing.assert_allclose(cdr[1], tm.default_rates)

    d = transition_matrix(markov_panel, scale=GRADES, method="duration")
    half = d.to_horizon(0.5).to_numpy()
    np.testing.assert_allclose(half @ half, d.to_horizon(1).to_numpy(), atol=1e-10)


def test_square_requires_every_state_as_a_start():
    df = _panel([("A", "2000-01-01", "AA"), ("A", "2000-06-01", "A")])
    tm = transition_matrix(df, cohorts=["2000-01-01"], end="2001-01-01")
    with pytest.raises(ValueError, match="never observed"):
        tm.square()


# -- plotting ----------------------------------------------------------------


def test_migration_heatmap(markov_panel):
    tm = transition_matrix(markov_panel, scale=GRADES)
    ax = migration_heatmap(tm)
    assert ax.migration.equals(tm.probabilities)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0].startswith("AAA (n=")
    assert [t.get_text() for t in ax.get_xticklabels()] == GRADES
    texts = [t.get_text() for t in ax.texts]
    assert f"{tm.probabilities.loc['AAA', 'AAA']:.1%}" in texts
    assert "rating migration" in ax.get_title()
    img = ax.images[0].get_array()
    # Upgrade cell greener than red, downgrade cell redder than green.
    up = img[3, 2]  # BBB -> A
    down = img[3, 4]  # BBB -> BB
    assert up[1] > up[0] and down[0] > down[1]
    plt.close(ax.figure)

    ax = tm.plot(annot=False, show_n=False, title="x")
    assert not ax.texts and ax.get_yticklabels()[0].get_text() == "AAA"
    plt.close(ax.figure)

    d = transition_matrix(markov_panel, scale=GRADES, method="duration")
    ax = migration_heatmap(d)
    assert "yrs)" in ax.get_yticklabels()[0].get_text()
    plt.close(ax.figure)


def test_migration_heatmap_from_dataframe_and_validation():
    p = pd.DataFrame(
        [[0.9, 0.08, 0.02], [0.1, 0.8, 0.1]],
        index=["A", "B"],
        columns=["A", "B", "D"],
    )
    fig, ax = plt.subplots()
    out = migration_heatmap(p, ax=ax, hide_below=0.05)
    assert out is ax
    assert "2.0%" not in [t.get_text() for t in ax.texts]
    plt.close(fig)
    with pytest.raises(ValueError):
        migration_heatmap(p * -1)
    with pytest.raises(ValueError):
        migration_heatmap(pd.DataFrame())
    with pytest.raises(TypeError):
        migration_heatmap(p.to_numpy())


def test_cumulative_default_curve(markov_panel):
    tm = transition_matrix(markov_panel, scale=GRADES)
    ax = cumulative_default_curve(tm)
    assert list(ax.cumulative_default.columns) == list(range(1, 11))
    assert len(ax.lines) == 7
    assert ax.get_yscale() == "log"
    plt.close(ax.figure)
    ax = cumulative_default_curve(tm, [1, 2], ratings=["BB", "B"], log=False)
    assert len(ax.lines) == 2 and ax.get_yscale() == "linear"
    plt.close(ax.figure)
    with pytest.raises(ValueError, match="unknown"):
        cumulative_default_curve(tm, [1], ratings=["ZZ"])
    with pytest.raises(TypeError):
        cumulative_default_curve(tm.probabilities)


def test_top_level_exports():
    for name in (
        "transition_matrix",
        "migration_heatmap",
        "cumulative_default_curve",
        "TransitionMatrix",
        "rating_grade",
    ):
        assert hasattr(riskplot, name)
        assert hasattr(riskplot.charts, name)
