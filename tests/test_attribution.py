"""Tests for riskplot.charts.attribution (Brinson attribution)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.charts.attribution import (
    attribution_plot,
    attribution_waterfall,
    brinson_attribution,
    carino_factor,
    linked_attribution,
)

WP = {"Equity": 0.70, "Bonds": 0.20, "Cash": 0.10}
WB = {"Equity": 0.60, "Bonds": 0.30, "Cash": 0.10}
RP = {"Equity": 0.05, "Bonds": 0.02, "Cash": 0.01}
RB = {"Equity": 0.04, "Bonds": 0.025, "Cash": 0.01}


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_brinson_fachler_hand_computed():
    res = brinson_attribution(WP, WB, RP, RB)
    # Rb = .6*.04 + .3*.025 + .1*.01 = .0325 ; Rp = .035 + .004 + .001 = .040
    assert res.benchmark_return == pytest.approx(0.0325)
    assert res.portfolio_return == pytest.approx(0.040)
    t = res.table
    assert t.loc["Equity", "allocation"] == pytest.approx(0.10 * (0.04 - 0.0325))
    assert t.loc["Bonds", "allocation"] == pytest.approx(-0.10 * (0.025 - 0.0325))
    assert t.loc["Equity", "selection"] == pytest.approx(0.60 * 0.01)
    assert t.loc["Bonds", "selection"] == pytest.approx(0.30 * -0.005)
    assert t.loc["Equity", "interaction"] == pytest.approx(0.10 * 0.01)
    assert t.loc["Bonds", "interaction"] == pytest.approx(-0.10 * -0.005)
    assert t.loc["Cash", ["allocation", "selection", "interaction"]].abs().sum() == 0
    assert res.totals["total"] == pytest.approx(res.active_return)


def test_bhb_differs_per_segment_but_same_total():
    bf = brinson_attribution(WP, WB, RP, RB, method="bf")
    bhb = brinson_attribution(WP, WB, RP, RB, method="brinson_hood_beebower")
    assert bhb.method == "brinson_hood_beebower"
    assert bhb.table.loc["Equity", "allocation"] == pytest.approx(0.10 * 0.04)
    assert bf.totals["allocation"] == pytest.approx(bhb.totals["allocation"])
    assert bhb.totals["total"] == pytest.approx(bhb.active_return)
    pd.testing.assert_series_equal(bf.table["selection"], bhb.table["selection"])


def test_interaction_folded_into_selection():
    sep = brinson_attribution(WP, WB, RP, RB)
    fold = brinson_attribution(WP, WB, RP, RB, interaction="selection")
    assert (fold.table["interaction"] == 0).all()
    np.testing.assert_allclose(
        fold.table["selection"], sep.table["selection"] + sep.table["interaction"]
    )
    assert fold.totals["total"] == pytest.approx(sep.totals["total"])


def test_off_benchmark_and_unheld_segments():
    wp = {"Equity": 0.6, "Gold": 0.4}
    wb = {"Equity": 0.5, "Bonds": 0.5}
    rp = {"Equity": 0.03, "Gold": 0.10}
    rb = {"Equity": 0.02, "Bonds": 0.01}
    res = brinson_attribution(wp, wb, rp, rb)
    Rb = 0.5 * 0.02 + 0.5 * 0.01
    t = res.table
    # Gold: not in benchmark -> measured against Rb, allocation zero
    assert t.loc["Gold", "rb"] == pytest.approx(Rb)
    assert t.loc["Gold", "allocation"] == pytest.approx(0.0)
    assert t.loc["Gold", "total"] == pytest.approx(0.4 * (0.10 - Rb))
    # Bonds: not held -> only allocation
    assert t.loc["Bonds", "selection"] == 0
    assert t.loc["Bonds", "interaction"] == 0
    assert t.loc["Bonds", "allocation"] == pytest.approx(-0.5 * (0.01 - Rb))
    assert res.totals["total"] == pytest.approx(res.active_return)


def test_series_input_and_normalize():
    wp = pd.Series({"A": 2.0, "B": 2.0})
    wb = pd.Series({"A": 1.0, "B": 3.0})
    rp = pd.Series({"A": 0.1, "B": 0.0})
    with pytest.raises(ValueError, match="sum to 4"):
        brinson_attribution(wp, wb, rp, rp)
    res = brinson_attribution(wp, wb, rp, rp, normalize=True)
    assert res.table["wp"].sum() == pytest.approx(1)
    assert res.table["wb"].tolist() == pytest.approx([0.25, 0.75])
    assert res.totals["selection"] == pytest.approx(0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"method": "nope"}, "unknown method"),
        ({"interaction": "both"}, "interaction must"),
    ],
)
def test_bad_options(kwargs, match):
    with pytest.raises(ValueError, match=match):
        brinson_attribution(WP, WB, RP, RB, **kwargs)


def test_missing_and_bad_inputs():
    with pytest.raises(ValueError, match="portfolio_returns missing"):
        brinson_attribution(WP, WB, {"Equity": 0.1, "Cash": 0.0}, RB)
    with pytest.raises(ValueError, match="benchmark_returns missing"):
        brinson_attribution(WP, WB, RP, {"Equity": 0.1})
    with pytest.raises(ValueError, match="non-finite"):
        brinson_attribution(WP, WB, {**RP, "Bonds": np.nan}, RB)
    with pytest.raises(TypeError):
        brinson_attribution([0.5, 0.5], WB, RP, RB)
    with pytest.raises(ValueError, match="duplicate"):
        brinson_attribution(pd.Series([0.5, 0.5], index=["A", "A"]), WB, RP, RB)
    with pytest.raises(ValueError, match="short"):
        brinson_attribution(
            {"A": 1.5, "B": -0.5},
            {"A": 1.0},
            {"A": 0, "B": 0},
            {"A": 0},
            normalize=True,
        )


def test_carino_factor():
    assert carino_factor(0.05, 0.03) == pytest.approx(
        (np.log(1.05) - np.log(1.03)) / 0.02
    )
    assert carino_factor(0.04, 0.04) == pytest.approx(1 / 1.04)
    with pytest.raises(ValueError):
        carino_factor(-1.0, 0.0)


def _panel(n_periods=4, seed=0):
    rng = np.random.default_rng(seed)
    segs = ["Tech", "Energy", "Health", "Utilities"]
    rows = []
    for p in range(n_periods):
        wp = rng.dirichlet(np.ones(len(segs)))
        wb = rng.dirichlet(np.ones(len(segs)))
        rb = rng.normal(0.01, 0.04, len(segs))
        rp = rb + rng.normal(0.002, 0.01, len(segs))
        for i, s in enumerate(segs):
            rows.append(
                {
                    "period": f"2026Q{p + 1}",
                    "segment": s,
                    "wp": wp[i],
                    "wb": wb[i],
                    "rp": rp[i],
                    "rb": rb[i],
                }
            )
    return pd.DataFrame(rows)


def test_linked_attribution_reconciles_geometric_active_return():
    df = _panel()
    res = linked_attribution(df)
    Rp = np.prod([1 + r.portfolio_return for r in res.periods.values()]) - 1
    Rb = np.prod([1 + r.benchmark_return for r in res.periods.values()]) - 1
    assert res.portfolio_return == pytest.approx(Rp)
    assert res.totals["total"] == pytest.approx(Rp - Rb, abs=1e-14)
    assert res.by_period["total"].sum() == pytest.approx(Rp - Rb, abs=1e-14)
    # naive arithmetic sum of period active returns does NOT reconcile
    naive = res.summary()["arithmetic_sum_of_periods"]
    assert abs(naive - (Rp - Rb)) > 1e-6
    assert list(res.by_period.index) == sorted(df["period"].unique())
    assert set(res.table.index) == set(df["segment"])


def test_linked_single_period_equals_single_period():
    df = _panel(n_periods=1)
    linked = linked_attribution(df)
    single = next(iter(linked.periods.values()))
    pd.testing.assert_frame_equal(
        linked.table[["allocation", "selection", "interaction"]],
        single.table[["allocation", "selection", "interaction"]],
        check_names=False,
    )


def test_linked_custom_columns_and_missing_segment():
    df = _panel(n_periods=2).rename(columns={"wp": "port_w", "rp": "port_r"})
    # Utilities not held in the second period: NaN portfolio weight/return
    mask = (df["period"] == "2026Q2") & (df["segment"] == "Utilities")
    held = df.loc[(df["period"] == "2026Q2") & ~mask, "port_w"]
    df.loc[(df["period"] == "2026Q2") & ~mask, "port_w"] = held / held.sum()
    df.loc[mask, ["port_w", "port_r"]] = np.nan
    res = linked_attribution(df, columns={"wp": "port_w", "rp": "port_r"})
    q2 = res.periods["2026Q2"].table
    assert q2.loc["Utilities", "wp"] == 0
    assert q2.loc["Utilities", "selection"] == 0
    assert res.totals["total"] == pytest.approx(res.active_return, abs=1e-14)


def test_linked_validation():
    df = _panel(n_periods=1)
    with pytest.raises(ValueError, match="missing columns"):
        linked_attribution(df.drop(columns="rb"))
    with pytest.raises(ValueError, match="duplicate"):
        linked_attribution(pd.concat([df, df.iloc[:1]]))
    with pytest.raises(ValueError, match="unknown column keys"):
        linked_attribution(df, columns={"weights": "wp"})
    with pytest.raises(ValueError, match="empty"):
        linked_attribution(df.iloc[:0])


def test_attribution_plot_and_waterfall():
    res = brinson_attribution(WP, WB, RP, RB)
    fig, ax = attribution_plot(res)
    assert [t.get_text() for t in ax.get_yticklabels()] == list(
        res.table.sort_values("total").index
    )
    assert "bps" in ax.get_xlabel()
    assert "+75.0 bps" in ax.get_title()
    fig, ax = attribution_waterfall(res)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "Benchmark",
        "Allocation",
        "Selection",
        "Interaction",
        "Portfolio",
    ]
    # last bar height is the portfolio return in %
    assert ax.patches[-1].get_height() == pytest.approx(4.0)


def test_plots_with_folded_interaction_and_linked():
    res = brinson_attribution(WP, WB, RP, RB, interaction="selection")
    fig, ax = attribution_waterfall(res, as_pct=False)
    assert "Interaction" not in [t.get_text() for t in ax.get_xticklabels()]
    _, ax = attribution_plot(res, as_bps=False, sort=False)
    labels = ax.get_legend_handles_labels()[1]
    assert "Interaction" not in labels and "%" in ax.get_xlabel()
    linked = linked_attribution(_panel())
    fig, ax2 = plt.subplots()
    out_fig, out_ax = attribution_plot(linked, ax=ax2)
    assert out_ax is ax2
    with pytest.raises(ValueError, match="unknown effects"):
        attribution_plot(res, effects=["alpha"])
