"""Tests for shared RiskVisualization helpers."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from riskplot.base import PlotConfig, RiskVisualization


class _Chart(RiskVisualization):
    def plot(self, data, **kwargs):
        return self._setup_figure(**kwargs)


def test_apply_color_scheme_uses_config_colormap():
    colors = _Chart(PlotConfig(colormap="viridis"))._apply_color_scheme(np.array([0.0, 1.0]))

    assert colors.shape == (2, 4)
    assert np.allclose(colors[0], matplotlib.colormaps["viridis"](0.0))
    assert np.allclose(colors[1], matplotlib.colormaps["viridis"](1.0))


def test_apply_color_scheme_accepts_explicit_colormap():
    colors = _Chart()._apply_color_scheme(np.array([2.0, 4.0, 6.0]), colormap="magma")

    assert np.allclose(colors[1], matplotlib.colormaps["magma"](0.5))


def test_apply_color_scheme_rejects_unknown_colormap():
    with pytest.raises(ValueError):
        _Chart()._apply_color_scheme(np.array([0.0, 1.0]), colormap="not-a-colormap")
