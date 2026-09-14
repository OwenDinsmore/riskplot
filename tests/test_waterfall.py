"""Regression tests for WaterfallChart bar geometry and labels."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from riskplot import WaterfallChart


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_negative_total_is_drawn_below_zero():
    data = pd.DataFrame({"factor": ["Inflow", "Outflow"], "contribution": [100.0, -250.0]})
    _, ax = WaterfallChart().plot(data, "factor", "contribution")

    total_bar = ax.patches[-1]
    assert total_bar.get_y() == pytest.approx(-150.0)
    assert total_bar.get_y() + total_bar.get_height() == pytest.approx(0.0)
    assert ax.get_ylim()[0] <= -150.0


def test_negative_start_value_is_drawn_below_zero():
    data = pd.DataFrame({"factor": ["Recovery"], "contribution": [30.0]})
    _, ax = WaterfallChart().plot(data, "factor", "contribution", start_value=-80.0)

    start_bar = ax.patches[0]
    assert start_bar.get_y() == pytest.approx(-80.0)
    assert start_bar.get_y() + start_bar.get_height() == pytest.approx(0.0)


def test_value_label_centered_on_negative_total():
    data = pd.DataFrame({"factor": ["Inflow", "Outflow"], "contribution": [100.0, -250.0]})
    _, ax = WaterfallChart().plot(data, "factor", "contribution")

    total_label = ax.texts[-1]
    assert total_label.get_text() == "Total: -150.00"
    assert total_label.get_position()[1] == pytest.approx(-75.0)


def test_label_contrast_uses_magnitude_when_all_values_negative():
    data = pd.DataFrame({"factor": ["Small", "Large"], "contribution": [-1.0, -100.0]})
    _, ax = WaterfallChart().plot(data, "factor", "contribution")

    colors = {t.get_text(): t.get_color() for t in ax.texts}
    assert colors["-1.00"] == "black"      # thin bar: label sits over the background
    assert colors["-100.00"] == "white"    # tall bar: label sits over the bar
