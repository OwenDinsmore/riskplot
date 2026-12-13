"""Tests for riskplot.geo.globe (interactive Plotly globes)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from riskplot.geo.globe import resolve_iso3

# -- resolve_iso3 (no plotly needed) ------------------------------------------


def test_resolve_iso3_codes_names_and_missing():
    out = resolve_iso3([" usa", "Germany", "Atlantis", None, np.nan, "FRA"])
    assert out == ["USA", "DEU", None, None, None, "FRA"]


def test_resolve_iso3_without_resolution_keeps_only_codes():
    assert resolve_iso3(["deu", "Germany"], resolve=False) == ["DEU", None]


# -- everything below draws with plotly ---------------------------------------

go = pytest.importorskip("plotly.graph_objects")

from riskplot.geo.globe import (  # noqa: E402
    GlobeRiskPlot,
    country_risk_globe,
    globe,
    trade_flow_globe,
)


def _no_warnings(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn(*args, **kwargs)


# -- globe() -------------------------------------------------------------------


def test_globe_resolves_mixed_names_and_codes():
    df = pd.DataFrame({"c": ["United States", "DEU", "france"], "v": [1, 2, 3]})
    fig = _no_warnings(globe, df, location="c", value="v")
    trace = fig.data[0]
    assert list(trace.locations) == ["USA", "DEU", "FRA"]
    assert list(trace.z) == [1, 2, 3]
    # Hover shows the original label.
    assert list(trace.text) == ["United States", "DEU", "france"]
    assert trace.colorbar.title.text == "v"


def test_globe_warns_and_drops_unresolved_and_nan():
    df = pd.DataFrame(
        {"c": ["USA", "Atlantis", "FRA", None], "v": [1.0, 2.0, np.nan, 4.0]}
    )
    with pytest.warns(UserWarning) as rec:
        fig = globe(df, location="c", value="v")
    messages = " ".join(str(w.message) for w in rec)
    assert "Atlantis" in messages
    assert "non-finite" in messages
    assert list(fig.data[0].locations) == ["USA"]
    assert list(fig.data[0].z) == [1.0]


def test_globe_warns_on_duplicate_countries():
    df = pd.DataFrame({"c": ["USA", "United States"], "v": [1, 2]})
    with pytest.warns(UserWarning, match="same country"):
        globe(df, location="c", value="v")


def test_globe_series_input_uses_index_and_name():
    s = pd.Series({"USA": 1.0, "Japan": 2.0}, name="risk")
    fig = _no_warnings(globe, s)
    assert list(fig.data[0].locations) == ["USA", "JPN"]
    assert fig.data[0].colorbar.title.text == "risk"


def test_globe_styling_kwargs():
    df = pd.DataFrame({"iso_a3": ["USA", "BRA"], "v": [-1.0, 3.0]})
    fig = globe(
        df,
        value="v",
        zmin=-5,
        zmax=5,
        zmid=0,
        colorbar_title="Score",
        center=(-60, -10),
    )
    trace = fig.data[0]
    assert (trace.zmin, trace.zmax, trace.zmid) == (-5, 5, 0)
    assert trace.colorbar.title.text == "Score"
    assert fig.layout.geo.projection.rotation.lon == -60
    assert fig.layout.geo.projection.rotation.lat == -10


def test_globe_rejects_unknown_kwargs_and_missing_columns():
    df = pd.DataFrame({"iso_a3": ["USA"], "v": [1]})
    with pytest.raises(TypeError, match="colour_bar"):
        globe(df, value="v", colour_bar="x")
    with pytest.raises(ValueError, match="Missing columns"):
        globe(df, value="nope")
    with pytest.raises(ValueError, match="value"):
        globe(df)


# -- GlobeRiskPlot.plot ------------------------------------------------------


def test_plot_resolves_country_names():
    # Previously the raw names went straight into ISO-3 mode: blank map.
    df = pd.DataFrame({"country": ["United States", "France"], "value": [1, 2]})
    fig = _no_warnings(GlobeRiskPlot().plot, df)
    assert list(fig.data[0].locations) == ["USA", "FRA"]
    assert list(fig.data[0].text) == ["United States", "France"]


def test_plot_colorbar_title_and_ranges():
    df = pd.DataFrame({"country": ["USA"], "risk_score": [1.0]})
    fig = country_risk_globe(df)
    assert fig.data[0].colorbar.title.text == "Risk Score"
    fig = GlobeRiskPlot().plot(
        df, value="risk_score", zmin=0, zmax=10, center_lon=30, center_lat=20
    )
    assert (fig.data[0].zmin, fig.data[0].zmax) == (0, 10)
    assert fig.layout.geo.projection.rotation.lon == 30


def test_plot_missing_columns():
    with pytest.raises(ValueError, match="Missing columns"):
        GlobeRiskPlot().plot(pd.DataFrame({"country": ["USA"]}))


# -- plot_time_series ----------------------------------------------------------


@pytest.fixture
def panel():
    return pd.DataFrame(
        {
            "country": ["USA", "France"] * 3,
            "value": [1, 2, 10, 20, 5, 6],
            "date": ["2021", "2021", "2023", "2023", "2022", "2022"],
        }
    )


def test_time_series_frames_chronological_with_shared_range(panel):
    fig = _no_warnings(GlobeRiskPlot().plot_time_series, panel)
    assert [f.name for f in fig.frames] == ["2021", "2022", "2023"]
    # One colour range for every frame: global finite min/max.
    assert fig.layout.coloraxis.cmin == 1
    assert fig.layout.coloraxis.cmax == 20
    # Country names resolved.
    assert set(fig.frames[0].data[0].locations) == {"USA", "FRA"}


def test_time_series_datetime_frames_sorted(panel):
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"] + "-06-30")
    panel = panel.iloc[::-1]
    fig = GlobeRiskPlot().plot_time_series(panel)
    assert [f.name for f in fig.frames] == ["2021-06-30", "2022-06-30", "2023-06-30"]


def test_time_series_layout_kwargs_not_forwarded_to_px(panel):
    # center_lon used to be forwarded to px.choropleth -> TypeError.
    fig = GlobeRiskPlot().plot_time_series(
        panel, center_lon=40, center_lat=10, width=500, range_color=(0, 100)
    )
    assert fig.layout.geo.projection.rotation.lon == 40
    assert fig.layout.width == 500
    assert fig.layout.coloraxis.cmax == 100


def test_time_series_warns_on_unresolved(panel):
    panel = pd.concat(
        [panel, pd.DataFrame({"country": ["Atlantis"], "value": [3], "date": ["2021"]})]
    )
    with pytest.warns(UserWarning, match="Atlantis"):
        GlobeRiskPlot().plot_time_series(panel)


# -- plot_connections ----------------------------------------------------------


@pytest.fixture
def links():
    return pd.DataFrame(
        {
            "source_country": ["USA", "USA", "CHN"],
            "target_country": ["CHN", "DEU", "DEU"],
            "strength": [0.9, 0.5, 0.1],
            "source_lat": [38, 38, 35],
            "source_lon": [-97, -97, 103],
            "target_lat": [35, 51, 51],
            "target_lon": [103, 10, 10],
        }
    )


def _lines(fig):
    return [t for t in fig.data if t.mode == "lines"]


def test_connections_unit_strengths_unchanged(links):
    fig = GlobeRiskPlot().plot_connections(links)
    lines = _lines(fig)
    assert [t.line.color for t in lines] == ["red", "orange", "green"]
    assert [t.line.width for t in lines] == pytest.approx([4.5, 2.5, 1.0])


def test_connections_large_strengths_scaled(links):
    # Dollar volumes used to give 250-px lines and all-red tiers.
    links = links.assign(strength=links["strength"] * 1e9)
    lines = _lines(GlobeRiskPlot().plot_connections(links))
    assert max(t.line.width for t in lines) == pytest.approx(5.0)
    assert [t.line.color for t in lines] == ["red", "orange", "green"]


def test_connections_mark_sources_and_targets_once(links):
    fig = GlobeRiskPlot().plot_connections(links)
    markers = {t.name: list(t.text) for t in fig.data if t.mode == "markers"}
    assert markers["Source Countries"] == ["USA", "CHN"]
    assert markers["Target Countries"] == ["CHN", "DEU"]


def test_connections_drop_nan_rows(links):
    links.loc[1, "strength"] = np.nan
    with pytest.warns(UserWarning, match="1 connection"):
        fig = GlobeRiskPlot().plot_connections(links)
    assert len(_lines(fig)) == 2


# -- add_markers / trade_flow_globe ------------------------------------------


def test_add_markers_handles_nan_sizes_and_coords():
    plot = GlobeRiskPlot()
    plot.plot(pd.DataFrame({"country": ["USA"], "value": [1]}))
    locs = pd.DataFrame(
        {
            "latitude": [1.0, 2.0, np.nan],
            "longitude": [3.0, 4.0, 5.0],
            "text": ["a", "b", "c"],
            "s": [1.0, np.nan, 2.0],
        }
    )
    with pytest.warns(UserWarning):
        plot.add_markers(locs, size_col="s")
    trace = plot.fig.data[-1]
    assert list(trace.lat) == [1.0, 2.0]
    assert list(trace.marker.size) == [10.0, 0.0]


def test_add_markers_requires_figure():
    with pytest.raises(ValueError, match="Call plot"):
        GlobeRiskPlot().add_markers(pd.DataFrame({"latitude": [], "longitude": []}))


def test_trade_flow_globe_totals_and_names():
    flows = pd.DataFrame(
        {
            "source_country": ["United States", "China"],
            "target_country": ["China", "United States"],
            "trade_volume": [10, 5],
        }
    )
    fig = _no_warnings(trade_flow_globe, flows)
    got = dict(zip(fig.data[0].locations, fig.data[0].z))
    assert got == {"CHN": 15, "USA": 15}
