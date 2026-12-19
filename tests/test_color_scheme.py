"""Tests for ColorScheme palette helpers."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import pytest

from riskplot.base import ColorScheme


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 8, 12])
def test_risk_palette_returns_n_hex_strings(n):
    colors = ColorScheme.get_risk_palette(n)

    assert isinstance(colors, list)
    assert len(colors) == n
    for c in colors:
        assert isinstance(c, str)
        assert c.startswith("#") and len(c) == 7
        mcolors.to_rgba(c)  # valid matplotlib color


def test_risk_palette_small_uses_named_risk_colors():
    assert ColorScheme.get_risk_palette(4) == list(ColorScheme.RISK_COLORS.values())
    assert ColorScheme.get_risk_palette(2) == [
        ColorScheme.RISK_COLORS["low"],
        ColorScheme.RISK_COLORS["medium"],
    ]


def test_risk_palette_interpolated_runs_green_to_red():
    colors = ColorScheme.get_risk_palette(6)
    first = mcolors.to_rgb(colors[0])
    last = mcolors.to_rgb(colors[-1])

    # Low risk end is green-dominant, high risk end is red-dominant.
    assert first[1] > first[0]
    assert last[0] > last[1]
    assert len(set(colors)) == 6


def test_risk_palette_rejects_negative_count():
    # Previously a negative count silently sliced from the end (e.g. -1 -> 3 colors).
    with pytest.raises(ValueError):
        ColorScheme.get_risk_palette(-1)


def test_rating_palette_is_a_copy():
    palette = ColorScheme.get_rating_palette()
    palette["aaa"] = "#000000"

    assert ColorScheme.RATING_COLORS["aaa"] == "#006400"
