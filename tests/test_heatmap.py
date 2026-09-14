"""Regression tests for RiskHeatmap annotation colors."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from riskplot import RiskHeatmap


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _annotation_colors(ax):
    return {t.get_text(): t.get_color() for t in ax.texts}


def test_annotation_contrast_follows_cell_color_for_large_values():
    # viridis runs from dark purple (low) to bright yellow (high).
    data = pd.DataFrame([[0.0, 100.0], [200.0, 300.0]], index=["a", "b"], columns=["x", "y"])
    _, ax = RiskHeatmap().plot(data, cmap="viridis", fmt=".0f")

    colors = _annotation_colors(ax)
    assert colors["0"] == "white"
    assert colors["300"] == "black"


def test_annotation_contrast_on_centered_diverging_map():
    # RdBu_r centered at 0: near-zero cells are pale, extremes are saturated.
    data = pd.DataFrame(
        [[1.0, 0.05], [0.05, -1.0]], index=["a", "b"], columns=["a", "b"]
    )
    _, ax = RiskHeatmap().plot(data, cmap="RdBu_r", center=0)

    colors = _annotation_colors(ax)
    assert colors["0.05"] == "black"
    assert colors["1.00"] == "white"
    assert colors["-1.00"] == "white"
