"""Tests for riskplot.charts.concentration (concentration-risk metrics and plots)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import riskplot as rp
from riskplot.charts.concentration import (
    concentration_by_group,
    concentration_history,
    concentration_history_plot,
    concentration_metrics,
    lorenz_curve,
    lorenz_plot,
    pareto_chart,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_equal_exposures_are_perfectly_diversified():
    m = concentration_metrics(np.full(25, 4.0))
    assert m["n"] == 25
    assert m["total"] == pytest.approx(100.0)
    assert m["hhi"] == pytest.approx(1 / 25)
    assert m["hhi_normalized"] == pytest.approx(0.0, abs=1e-12)
    assert m["effective_n"] == pytest.approx(25.0)
    assert m["entropy_n"] == pytest.approx(25.0)
    assert m["gini"] == pytest.approx(0.0, abs=1e-12)
    assert m["top_5_share"] == pytest.approx(0.2)


def test_known_values_small_book():
    m = concentration_metrics({"a": 50, "b": 30, "c": 20})
    assert m["hhi"] == pytest.approx(0.25 + 0.09 + 0.04)
    assert m["hhi_normalized"] == pytest.approx((0.38 - 1 / 3) / (2 / 3))
    assert m["effective_n"] == pytest.approx(1 / 0.38)
    # Gini of (0.2, 0.3, 0.5): 2*(1*.2 + 2*.3 + 3*.5)/3 - 4/3
    assert m["gini"] == pytest.approx(0.2)
    h = -(0.5 * math.log(0.5) + 0.3 * math.log(0.3) + 0.2 * math.log(0.2))
    assert m["entropy_n"] == pytest.approx(math.exp(h))
    assert m["largest"] == "a"
    assert m["largest_share"] == pytest.approx(0.5)
    assert m["top_1_share"] == pytest.approx(0.5)
    assert m["top_10_share"] == pytest.approx(1.0)


def test_single_dominant_name_approaches_full_concentration():
    x = np.r_[1e6, np.ones(99)]
    m = concentration_metrics(x, top=(1, 3))
    assert m["hhi_normalized"] > 0.99
    assert m["effective_n"] < 1.01
    assert m["gini"] > 0.98
    assert set(m.index) >= {"top_1_share", "top_3_share"}
    assert "top_5_share" not in m.index


def test_gini_matches_lorenz_area():
    rng = np.random.default_rng(0)
    x = rng.lognormal(0, 1.5, 500)
    curve = lorenz_curve(x)
    assert curve.iloc[0].tolist() == [0.0, 0.0]
    assert curve.iloc[-1].tolist() == pytest.approx([1.0, 1.0])
    assert np.all(np.diff(curve["exposure_share"]) >= 0)
    xs, ys = curve["name_share"].to_numpy(), curve["exposure_share"].to_numpy()
    area = float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2))
    assert concentration_metrics(x)["gini"] == pytest.approx(1 - 2 * area, abs=1e-9)


def test_scale_and_order_invariant():
    rng = np.random.default_rng(1)
    x = rng.gamma(0.5, size=200)
    a = concentration_metrics(x)
    b = concentration_metrics(rng.permutation(x) * 1e6)
    for k in ("hhi", "effective_n", "gini", "entropy_n", "top_5_share"):
        assert a[k] == pytest.approx(b[k])


def test_signed_missing_and_invalid_inputs():
    s = pd.Series({"long": 60.0, "short": -40.0, "gone": np.nan})
    m = concentration_metrics(s)
    assert m["n"] == 2 and m["total"] == pytest.approx(100.0)
    with pytest.raises(ValueError, match="negative"):
        concentration_metrics(s, absolute=False)
    with pytest.raises(ValueError, match="infinite"):
        concentration_metrics([1.0, np.inf])
    with pytest.raises(ValueError, match="all missing"):
        concentration_metrics([np.nan, np.nan])
    with pytest.raises(ValueError, match="zero"):
        concentration_metrics([0.0, 0.0])
    with pytest.raises(TypeError):
        concentration_metrics(pd.DataFrame({"a": [1.0]}))
    with pytest.raises(ValueError, match="top"):
        concentration_metrics([1.0, 2.0], top=(0,))
    single = concentration_metrics([5.0])
    assert single["effective_n"] == 1.0 and math.isnan(single["hhi_normalized"])
    assert single["gini"] == 0.0


def test_by_group_contributions_and_cross_group_hhi():
    exp = pd.Series({"A": 40.0, "B": 10.0, "C": 25.0, "D": 25.0})
    sector = pd.Series({"A": "energy", "B": "energy", "C": "banks", "D": "banks"})
    out = concentration_by_group(exp, sector)
    assert list(out.index) == [
        "energy",
        "banks",
    ]  # tie (50 v 50) keeps first-seen order
    assert out["share"].sum() == pytest.approx(1.0)
    assert out["hhi_contribution"].sum() == pytest.approx(1.0)
    assert out.loc["banks", "effective_n"] == pytest.approx(2.0)
    assert out.loc["energy", "effective_n"] == pytest.approx(1 / (0.8**2 + 0.2**2))
    assert out.loc["energy", "largest_share"] == pytest.approx(0.8)
    name_hhi = 0.4**2 + 0.1**2 + 0.25**2 + 0.25**2
    assert out.attrs["name_hhi"] == pytest.approx(name_hhi)
    assert out.loc["energy", "hhi_contribution"] == pytest.approx(
        (0.16 + 0.01) / name_hhi
    )
    assert out.attrs["group_hhi"] == pytest.approx(0.5)
    assert out.attrs["group_effective_n"] == pytest.approx(2.0)
    # Largest group first; ties keep first-seen order.
    assert out["exposure"].is_monotonic_decreasing


def test_by_group_positional_and_alignment_errors():
    out = concentration_by_group([5.0, np.nan, 5.0, 10.0], ["x", "y", "x", None])
    assert set(out.index) == {"x", "(none)"}  # 'y' only had a missing exposure
    assert out.loc["x", "n"] == 2
    with pytest.raises(ValueError, match="labels for"):
        concentration_by_group([1.0, 2.0], ["a"])
    with pytest.raises(ValueError, match="no group"):
        concentration_by_group(pd.Series({"a": 1.0, "b": 2.0}), {"a": "g"})
    mapped = concentration_by_group({"a": 1.0, "b": 3.0}, {"b": "g2", "a": "g1"})
    assert mapped.loc["g2", "share"] == pytest.approx(0.75)


def test_history_panel_tracks_concentration_build_up():
    dates = pd.date_range("2025-01-31", periods=4, freq="ME", name="date")
    panel = pd.DataFrame(
        {
            "a": [10, 20, 40, 0],
            "b": [10, 10, 10, 0],
            "c": [10, 10, np.nan, 0],
            "d": [10, 5, np.nan, 0],
        },
        index=dates,
        dtype=float,
    )
    hist = concentration_history(panel, top=(1,))
    assert len(hist) == 3  # last date has zero total -> skipped
    assert hist.index.name == "date"
    assert list(hist["n"]) == [4, 4, 2]
    assert hist["effective_n"].iloc[0] == pytest.approx(4.0)
    assert hist["effective_n"].is_monotonic_decreasing
    assert hist["top_1_share"].iloc[-1] == pytest.approx(0.8)
    with pytest.raises(TypeError):
        concentration_history(panel["a"])
    with pytest.raises(ValueError, match="positive total"):
        concentration_history(panel.iloc[[3]])


def test_lorenz_plot_overlays_with_single_diagonal():
    rng = np.random.default_rng(2)
    ax = lorenz_plot(pd.Series(rng.lognormal(size=100), name="book A"))
    ax = lorenz_plot(rng.lognormal(sigma=2, size=100), label="book B", ax=ax)
    assert len(ax.lines) == 3  # diagonal + two curves
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts[0] == "equal exposures"
    assert texts[1].startswith("book A (Gini") and texts[2].startswith("book B (Gini")
    assert ax.concentration["gini"] > 0.5


def test_pareto_chart_threshold_and_others_bar():
    exp = pd.Series(
        [50, 20, 10, 5, 5, 4, 3, 2, 1], index=list("abcdefghi"), dtype=float
    )
    ax = pareto_chart(exp, top=5, threshold=0.8)
    assert ax.names_to_threshold == 3  # 50+20+10 = 80%
    assert len(ax.patches) == 6  # 5 names + others
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels[:5] == list("abcde") and labels[-1] == "others (4)"
    assert ax.patches[-1].get_height() == pytest.approx(0.10)
    cum = ax.cumulative_ax.lines[0].get_ydata()
    assert cum[-1] == pytest.approx(1.0)
    assert "3 largest names = 80%" in ax.get_title()
    assert "effective N" in ax.get_title()


def test_pareto_chart_no_others_and_threshold_beyond_top():
    exp = np.linspace(1, 2, 30)
    ax = pareto_chart(exp, top=40, threshold=0.5)
    assert len(ax.patches) == 30
    ax2 = pareto_chart(exp, top=3, threshold=0.9)
    assert ax2.names_to_threshold > 3  # marker not drawn, number still reported
    with pytest.raises(ValueError, match="threshold"):
        pareto_chart(exp, threshold=0)
    with pytest.raises(ValueError, match="top"):
        pareto_chart(exp, top=0)


def test_history_plot_and_top_level_exports():
    rng = np.random.default_rng(3)
    panel = pd.DataFrame(
        rng.lognormal(size=(12, 30)),
        index=pd.date_range("2025-01-01", periods=12, freq="MS"),
    )
    ax = concentration_history_plot(panel, top=(1, 10))
    assert len(ax.lines) == 2 and len(ax.share_ax.lines) == 2
    assert len(ax.history) == 12
    for name in (
        "concentration_metrics",
        "lorenz_curve",
        "concentration_by_group",
        "concentration_history",
        "lorenz_plot",
        "pareto_chart",
        "concentration_history_plot",
    ):
        assert hasattr(rp, name) and name in rp.__all__
