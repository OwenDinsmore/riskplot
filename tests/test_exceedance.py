"""Tests for loss exceedance curves and VaR/TVaR helpers."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import riskplot
from riskplot.charts.exceedance import (
    annual_losses,
    exceedance_curve,
    exceedance_probabilities,
    loss_quantiles,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def lognormal_losses():
    return np.random.default_rng(7).lognormal(mean=10, sigma=1.2, size=2000)


# -- exceedance_probabilities -----------------------------------------------------


def test_exceedance_probabilities_simple():
    ep = exceedance_probabilities([1, 2, 2, 3])
    assert ep["loss"].tolist() == [3, 2, 1]
    np.testing.assert_allclose(ep["exceedance_probability"], [0.25, 0.75, 1.0])
    np.testing.assert_allclose(ep["return_period"], [4, 4 / 3, 1])


def test_exceedance_probabilities_integer_weights_equal_repetition():
    weighted = exceedance_probabilities([5, 1, 9], weights=[2, 3, 1])
    repeated = exceedance_probabilities([5, 5, 1, 1, 1, 9])
    pd.testing.assert_frame_equal(weighted, repeated)


def test_exceedance_probabilities_drops_zero_weight_rows():
    ep = exceedance_probabilities([1, 100], weights=[1, 0])
    assert ep["loss"].tolist() == [1]


def test_nan_dropped_with_warning_and_inf_rejected():
    with pytest.warns(UserWarning, match="NaN"):
        ep = exceedance_probabilities([1.0, np.nan, 3.0])
    assert ep["loss"].tolist() == [3, 1]
    with pytest.raises(ValueError, match="infinite"):
        exceedance_probabilities([1.0, np.inf])


@pytest.mark.parametrize(
    "weights, match",
    [([1, 2], "same length"), ([1, -1, 1], "non-negative"), ([0, 0, 0], "zero")],
)
def test_invalid_weights(weights, match):
    with pytest.raises(ValueError, match=match):
        exceedance_probabilities([1, 2, 3], weights=weights)


def test_empty_and_non_numeric_inputs():
    with pytest.raises(ValueError, match="no finite"):
        exceedance_probabilities([])
    with pytest.raises(ValueError, match="numeric"):
        exceedance_probabilities(["a", "b"])


# -- loss_quantiles -----------------------------------------------------------------


@pytest.mark.parametrize("level", [0.5, 0.9, 0.95, 0.99, 0.995])
def test_var_matches_numpy_inverted_cdf(lognormal_losses, level):
    q = loss_quantiles(lognormal_losses, [level])
    expected = np.quantile(lognormal_losses, level, method="inverted_cdf")
    assert q.loc[level, "var"] == pytest.approx(expected)


def test_tvar_is_mean_of_tail_for_continuous_sample():
    losses = np.arange(1, 101, dtype=float)  # 1..100, no ties
    q = loss_quantiles(losses, [0.95])
    assert q.loc[0.95, "var"] == 95
    # Worst 5%: 96..100 -> mean 98.
    assert q.loc[0.95, "tvar"] == pytest.approx(98.0)


def test_tvar_with_atom_at_zero():
    # 90% of years lose nothing, 10% lose 10.
    losses = np.r_[np.zeros(90), np.full(10, 10.0)]
    q = loss_quantiles(losses, [0.85, 0.95])
    # 95%: the tail is entirely the 10-loss atom.
    assert q.loc[0.95, "var"] == 10
    assert q.loc[0.95, "tvar"] == pytest.approx(10.0)
    # 85%: tail = 10% at 10 plus 5% at 0 -> 1 / 0.15.
    assert q.loc[0.85, "var"] == 0
    assert q.loc[0.85, "tvar"] == pytest.approx(1 / 0.15)
    # The quantile sits on the zero atom, so P(L >= var) is 1, not 0.15.
    assert q.loc[0.85, "exceedance_probability"] == pytest.approx(1.0)


def test_tvar_never_below_var_and_monotone(lognormal_losses):
    q = loss_quantiles(lognormal_losses)
    assert (q["tvar"] >= q["var"]).all()
    assert q["var"].is_monotonic_increasing
    assert q["tvar"].is_monotonic_increasing
    assert list(q.index) == [0.9, 0.95, 0.99, 0.995, 0.999]


def test_weighted_quantiles_equal_repetition():
    a = loss_quantiles([5, 1, 9, 3], [0.5, 0.8], weights=[2, 3, 1, 4])
    b = loss_quantiles([5, 5, 1, 1, 1, 9, 3, 3, 3, 3], [0.5, 0.8])
    pd.testing.assert_frame_equal(a, b)


def test_return_periods_argument(lognormal_losses):
    q = loss_quantiles(lognormal_losses, return_periods=[100, 250])
    np.testing.assert_allclose(q.index, [0.99, 0.996])
    np.testing.assert_allclose(q["return_period"], [100, 250])
    expected = np.quantile(lognormal_losses, 0.996, method="inverted_cdf")
    assert q["var"].iloc[1] == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"levels": [1.0]},
        {"levels": [0.0]},
        {"levels": [np.nan]},
        {"return_periods": [1]},
        {"levels": [0.9], "return_periods": [10]},
    ],
)
def test_invalid_levels(kwargs):
    with pytest.raises(ValueError):
        loss_quantiles([1, 2, 3], **kwargs)


# -- annual_losses ------------------------------------------------------------------


@pytest.fixture
def event_table():
    return pd.DataFrame({"year": [1, 1, 3, 4, 4, 4], "loss": [5, 7, 2, 1, 1, 10]})


def test_annual_losses_aep_and_oep_pad_event_free_years(event_table):
    aep = annual_losses(event_table, n_years=5, kind="aep")
    oep = annual_losses(event_table, n_years=5, kind="OEP")
    np.testing.assert_allclose(aep, [12, 2, 12, 0, 0])
    np.testing.assert_allclose(oep, [7, 2, 10, 0, 0])
    assert (aep >= oep).all()
    # Empirical probability of any loss is 3/5, not 3/3.
    ep = exceedance_probabilities(aep)
    assert ep["exceedance_probability"].iloc[-2] == pytest.approx(0.6)


def test_annual_losses_validation(event_table):
    with pytest.raises(ValueError, match="distinct years"):
        annual_losses(event_table, n_years=2)
    with pytest.raises(ValueError, match="kind"):
        annual_losses(event_table, n_years=5, kind="tvar")
    with pytest.raises(KeyError, match="amount"):
        annual_losses(event_table, n_years=5, loss_col="amount")
    with pytest.raises(ValueError, match="positive integer"):
        annual_losses(event_table, n_years=0)


def test_annual_losses_nan_event_warns_but_year_counts():
    events = pd.DataFrame({"yr": ["a", "b"], "amt": [np.nan, 4.0]})
    with pytest.warns(UserWarning, match="NaN"):
        out = annual_losses(events, n_years=3, year_col="yr", loss_col="amt")
    np.testing.assert_allclose(out, [0, 4, 0])


# -- exceedance_curve ------------------------------------------------------------------


def test_curve_return_period_axis_steps(lognormal_losses):
    ax = exceedance_curve(lognormal_losses)
    line = ax.get_lines()[0]
    rp, loss = line.get_xdata(), line.get_ydata()
    assert ax.get_xscale() == "log"
    assert rp.min() == pytest.approx(1.0)
    assert rp.max() == pytest.approx(len(lognormal_losses))
    assert loss.max() == pytest.approx(lognormal_losses.max())
    assert np.all(np.diff(loss) >= 0)
    assert ax.get_ylabel() == "Loss"
    assert list(ax.exceedance_table) == ["losses"]


def test_curve_probability_axis(lognormal_losses):
    ax = exceedance_curve(lognormal_losses, axis="probability")
    line = ax.get_lines()[0]
    assert ax.get_yscale() == "log"
    probs = line.get_ydata()
    assert probs.max() == pytest.approx(1.0)
    assert probs.min() == pytest.approx(1 / len(lognormal_losses))
    assert ax.get_ylabel() == "Exceedance probability"


def test_curve_marks_return_periods(lognormal_losses):
    ax = exceedance_curve(lognormal_losses, return_periods=[100, 250])
    table = ax.exceedance_table["losses"]
    np.testing.assert_allclose(table["return_period"], [100, 250])
    texts = [t.get_text() for t in ax.texts]
    assert any(t.startswith("1-in-100:") for t in texts)
    assert any(t.startswith("1-in-250:") for t in texts)
    marker = [ln for ln in ax.get_lines() if ln.get_marker() == "o"][0]
    assert marker.get_ydata()[0] == pytest.approx(table["var"].iloc[0])


def test_curve_multiple_named_samples():
    rng = np.random.default_rng(3)
    gross = rng.lognormal(5, 1, 500)
    net = np.minimum(gross, 400.0)
    ax = exceedance_curve(pd.DataFrame({"gross": gross, "net": net}))
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["gross", "net"]
    assert set(ax.exceedance_table) == {"gross", "net"}
    assert ax.exceedance_table["net"]["var"].max() <= 400.0
    with pytest.raises(ValueError, match="single"):
        exceedance_curve({"a": [1, 2], "b": [3, 4]}, weights=[1, 1])


def test_curve_tolerance_breaches():
    losses = np.arange(1, 101, dtype=float)
    # P(L >= 50) = 0.51 > 0.4 (breach); P(L >= 90) = 0.11 < 0.2 (ok).
    tol = {50.0: 0.4, 90.0: 0.2}
    ax = exceedance_curve(losses, tolerance=tol, axis="probability")
    br = ax.tolerance_breaches
    assert br["loss"].tolist() == [50.0]
    assert br["exceedance_probability"].iloc[0] == pytest.approx(0.51)
    assert "Tolerance" in [t.get_text() for t in ax.get_legend().get_texts()]
    # DataFrame form, no breaches.
    ok = pd.DataFrame({"Loss": [50.0], "Probability": [0.9]})
    ax2 = exceedance_curve(losses, tolerance=ok)
    assert ax2.tolerance_breaches.empty
    assert list(ax2.tolerance_breaches.columns) == [
        "curve",
        "loss",
        "probability",
        "exceedance_probability",
        "breach",
    ]


def test_curve_tolerance_validation():
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        exceedance_curve([1, 2, 3], tolerance={1.0: 1.5})
    with pytest.raises(TypeError):
        exceedance_curve([1, 2, 3], tolerance=[1, 2])


def test_curve_bootstrap_band_contains_curve_and_is_seeded(lognormal_losses):
    ax = exceedance_curve(lognormal_losses, ci=0.9, n_boot=50, random_state=1)
    assert len(ax.collections) == 1
    path = ax.collections[0].get_paths()[0].vertices
    ax2 = exceedance_curve(lognormal_losses, ci=0.9, n_boot=50, random_state=1)
    np.testing.assert_allclose(path, ax2.collections[0].get_paths()[0].vertices)
    # The band brackets the point estimate at the median return period.
    q = loss_quantiles(lognormal_losses, [0.5])["var"].iloc[0]
    ys = path[:, 1]
    assert ys.min() <= q <= ys.max()


@pytest.mark.parametrize(
    "kwargs",
    [{"axis": "loss"}, {"ci": 1.5}, {"ci": 0.9, "n_boot": 2}],
)
def test_curve_argument_validation(kwargs):
    with pytest.raises(ValueError):
        exceedance_curve([1, 2, 3], **kwargs)


def test_curve_on_existing_axes_and_top_level_export(lognormal_losses):
    fig, ax = plt.subplots()
    out = riskplot.exceedance_curve(lognormal_losses, ax=ax, log=False)
    assert out is ax
    assert ax.get_xscale() == "linear"
    assert riskplot.charts.loss_quantiles is loss_quantiles
    assert "annual_losses" in riskplot.__all__
