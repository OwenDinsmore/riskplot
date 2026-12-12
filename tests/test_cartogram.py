"""Tests for riskplot.geo.cartogram (Dorling method)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from riskplot.geo.cartogram import (  # noqa: E402
    _ring_centroid,
    cartogram,
    country_centroids,
    dorling_layout,
)

GDP = pd.Series(
    {
        "USA": 27.0,
        "CHN": 18.0,
        "DEU": 4.4,
        "FRA": 3.0,
        "BEL": 0.6,
        "NLD": 1.1,
        "LUX": 0.09,
        "CHE": 0.9,
        "AUT": 0.5,
        "GBR": 3.3,
    }
)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _min_gap(layout: pd.DataFrame) -> float:
    pts = layout[["x", "y"]].to_numpy()
    r = layout["r"].to_numpy()
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float((d - r[:, None] - r[None, :]).min())


def test_ring_centroid_square():
    area, cx, cy = _ring_centroid(np.array([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]))
    assert area == pytest.approx(4.0)
    assert (cx, cy) == pytest.approx((1.0, 1.0))


def test_centroids_use_largest_polygon():
    c = country_centroids()
    assert len(c) > 150
    # France's anchor is in metropolitan France, not dragged toward Guiana.
    assert 40 < c.loc["FRA", "lat"] < 52
    assert -5 < c.loc["FRA", "lon"] < 10
    assert c.loc["USA", "lon"] < -60


def test_area_proportional_to_value():
    layout = dorling_layout(GDP, max_radius=10.0)
    assert layout.loc["USA", "r"] == pytest.approx(10.0)
    ratio = (layout["r"] ** 2) / layout["value"]
    assert np.allclose(ratio, ratio.iloc[0])


def test_no_overlaps_in_crowded_europe():
    layout = dorling_layout(GDP)
    # Benelux anchors are far closer than their radii; relaxation separates them.
    assert _min_gap(layout) > -0.1
    # Large isolated circles stay at their anchors.
    assert layout.loc["USA", "x"] == pytest.approx(layout.loc["USA", "lon"], abs=1)


def test_full_world_layout_mostly_separated():
    c = country_centroids()
    rng = np.random.default_rng(1)
    vals = pd.Series(rng.lognormal(sigma=1.5, size=len(c)), index=c.index)
    layout = dorling_layout(vals)
    assert len(layout) == len(c)
    assert _min_gap(layout) > -0.5


def test_layout_is_deterministic():
    a = dorling_layout(GDP)
    b = dorling_layout(GDP)
    pd.testing.assert_frame_equal(a, b)


def test_zero_iterations_keeps_anchors():
    layout = dorling_layout(GDP, iterations=0)
    assert np.allclose(layout["x"], layout["lon"])
    assert np.allclose(layout["y"], layout["lat"])


def test_negative_values_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        dorling_layout(pd.Series({"USA": 1.0, "CAN": -2.0}))


def test_bad_params_rejected():
    with pytest.raises(ValueError):
        dorling_layout(GDP, max_radius=0)
    with pytest.raises(ValueError):
        dorling_layout(GDP, iterations=-1)


def test_unknown_code_dropped_with_warning():
    with pytest.warns(UserWarning, match="No bundled geometry"):
        layout = dorling_layout(pd.Series({"USA": 1.0, "ZZZ": 2.0}))
    assert list(layout.index) == ["USA"]


def test_all_zero_values():
    layout = dorling_layout(pd.Series({"USA": 0.0, "CAN": 0.0}))
    assert (layout["r"] == 0).all()


def test_cartogram_draws_circles_and_layout():
    ax = cartogram(GDP, title="GDP")
    circles = [p for p in ax.patches if isinstance(p, Circle)]
    assert len(circles) == len(GDP)
    assert set(ax.cartogram_layout.index) == set(GDP.index)
    assert ax.get_title() == "GDP"
    # Largest circle drawn first so small ones sit on top.
    assert circles[0].get_radius() == pytest.approx(ax.cartogram_layout["r"].max())
    texts = {t.get_text() for t in ax.texts}
    assert "USA" in texts


def test_cartogram_dataframe_names_and_duplicates_summed():
    df = pd.DataFrame(
        {
            "country": ["United States", "Germany", "Germany", "France"],
            "exposure": [10.0, 1.0, 2.0, 4.0],
        }
    )
    ax = cartogram(df, location="country", value="exposure", labels=False)
    layout = ax.cartogram_layout
    assert layout.loc["DEU", "value"] == pytest.approx(3.0)
    assert len(ax.texts) == 0


def test_cartogram_drops_nonfinite_and_unresolved():
    df = pd.DataFrame(
        {"iso": ["USA", "CAN", "Atlantis"], "v": [1.0, np.nan, 2.0]},
    )
    with pytest.warns(UserWarning):
        ax = cartogram(df, location="iso", value="v", colorbar=False)
    assert list(ax.cartogram_layout.index) == ["USA"]


def test_cartogram_existing_axes_and_no_basemap():
    fig, ax = plt.subplots()
    out = cartogram(GDP, ax=ax, basemap=False, colorbar=False)
    assert out is ax
    assert len(ax.collections) == 0


def test_cartogram_unknown_method():
    with pytest.raises(ValueError, match="Unknown method"):
        cartogram(GDP, method="hexagon")


def test_cartogram_nothing_drawable():
    with pytest.raises(ValueError, match="No locations"), pytest.warns(UserWarning):
        cartogram(pd.Series({"ZZZ": 1.0}), resolve=False)


def test_label_colour_contrasts_with_fill():
    ax = cartogram(GDP, cmap="viridis", colorbar=False)
    colours = {t.get_text(): t.get_color() for t in ax.texts}
    assert colours["USA"] == "black"  # top of viridis is yellow
    assert colours["LUX"] == "white"  # bottom of viridis is dark purple
