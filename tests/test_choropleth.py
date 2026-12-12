"""Tests for riskplot.geo.choropleth and geometry loading (Phase 1)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.geo import choropleth, load_world
from riskplot.geo.choropleth import compute_breaks
from riskplot.geo.geometry import WorldGeometry


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "country": [
                "United States",
                "Brazil",
                "Germany",
                "India",
                "China",
                "Ivory Coast",
                "Burma",
                "UK",
                "Russia",
                "Nigeria",
            ],
            "risk": [10, 45, 22, 60, 33, 70, 55, 18, 40, 66],
        }
    )


# -- geometry ---------------------------------------------------------------


def test_load_world_bundled():
    geometry = load_world("bundled")
    assert isinstance(geometry, WorldGeometry)
    assert len(geometry) > 150
    codes = geometry.iso_codes()
    assert "USA" in codes and "FRA" in codes
    assert all(len(c) == 3 for c in codes)


def test_load_world_by_iso_returns_features():
    geometry = load_world("bundled")
    mapping = geometry.by_iso()
    assert mapping["USA"]["geometry"]["type"] in {"Polygon", "MultiPolygon"}


def test_load_world_unknown_source_raises():
    with pytest.raises(ValueError):
        load_world("mars")


def test_load_world_naturalearth_requires_extra():
    # geopandas is not installed in the core test environment.
    with pytest.raises((ImportError, NotImplementedError)):
        load_world("naturalearth")


# -- break computation ------------------------------------------------------


def test_equal_breaks():
    breaks = compute_breaks(np.arange(11), "equal", 5)
    assert len(breaks) == 6
    assert breaks[0] == 0 and breaks[-1] == 10


def test_quantile_breaks_span_data():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    breaks = compute_breaks(values, "quantiles", 5)
    assert breaks[0] == 1 and breaks[-1] == 10


def test_jenks_breaks_separate_clusters():
    values = np.array([1, 2, 3, 50, 51, 52, 100, 101], dtype=float)
    breaks = compute_breaks(values, "jenks", 3)
    assert breaks[0] == 1 and breaks[-1] == 101
    assert len(breaks) >= 2


def test_constant_values_do_not_crash():
    breaks = compute_breaks(np.array([5.0, 5.0, 5.0]), "quantiles", 5)
    assert breaks[0] < breaks[-1]


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        compute_breaks(np.arange(10.0), "made_up", 5)


# -- choropleth (matplotlib) ------------------------------------------------


def test_choropleth_dataframe_autoresolves(sample_df):
    ax = choropleth(sample_df, location="country", value="risk")
    assert ax.collections  # at least one PatchCollection drawn
    plt.close(ax.get_figure())


def test_choropleth_series_input():
    s = pd.Series({"USA": 1.0, "CAN": 2.0, "MEX": 3.0, "FRA": 4.0})
    ax = choropleth(s)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_accepts_existing_axes(sample_df):
    fig, ax = plt.subplots()
    returned = choropleth(sample_df, location="country", value="risk", ax=ax)
    assert returned is ax
    plt.close(fig)


@pytest.mark.parametrize("scheme", ["quantiles", "equal", "jenks"])
def test_choropleth_schemes(sample_df, scheme):
    ax = choropleth(sample_df, location="country", value="risk", scheme=scheme)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_missing_value_column_raises(sample_df):
    with pytest.raises(ValueError):
        choropleth(sample_df, location="country")


def test_choropleth_missing_location_column_raises(sample_df):
    with pytest.raises(KeyError):
        choropleth(sample_df, location="nope", value="risk")


def test_choropleth_unknown_backend_raises(sample_df):
    with pytest.raises(ValueError):
        choropleth(sample_df, location="country", value="risk", backend="svg")


def test_choropleth_iso_codes_without_resolution():
    df = pd.DataFrame({"iso_a3": ["USA", "CAN", "BRA"], "v": [1.0, 2.0, 3.0]})
    ax = choropleth(df, location="iso_a3", value="v", resolve=False)
    assert ax.collections
    plt.close(ax.get_figure())


def test_choropleth_plotly_backend_requires_extra(sample_df):
    # plotly is not installed in the core test environment.
    with pytest.raises(ImportError):
        choropleth(sample_df, location="country", value="risk", backend="plotly")


# -- class assignment, labels and input validation ---------------------------

from riskplot.geo.choropleth import _bin_index, _legend_labels  # noqa: E402


def _classes(values, breaks):
    return [_bin_index(float(v), breaks) for v in values]


def _facecolor(ax, iso):
    """Facecolour of the first polygon drawn for ``iso``."""
    geometry = load_world("bundled")
    index = 0
    for feature in geometry.features:
        geom = feature["geometry"]
        n_rings = 1 if geom["type"] == "Polygon" else len(geom["coordinates"])
        if feature["properties"]["iso_a3"] == iso:
            return tuple(ax.collections[0].get_facecolors()[index])
        index += n_rings
    raise AssertionError(f"{iso} not in bundled geometry")


def test_jenks_class_maxima_stay_in_their_cluster():
    # Regression: Jenks edges were class *maxima* while binning is
    # lower-inclusive, so 3 was coloured with the 50s and 52 with the 100s.
    values = np.array([1, 2, 3, 50, 51, 52, 100, 101], dtype=float)
    breaks = compute_breaks(values, "jenks", 3)
    assert _classes(values, breaks) == [0, 0, 0, 1, 1, 1, 2, 2]


def _brute_force_sse(data, k):
    import itertools

    best = np.inf
    for cuts in itertools.combinations(range(1, len(data)), k - 1):
        idx = [0, *cuts, len(data)]
        sse = sum(
            ((data[a:b] - data[a:b].mean()) ** 2).sum() for a, b in zip(idx, idx[1:])
        )
        best = min(best, sse)
    return best


@pytest.mark.parametrize("seed", range(25))
def test_jenks_classes_are_optimal(seed):
    rng = np.random.default_rng(seed)
    data = np.sort(np.round(rng.gamma(2.0, size=int(rng.integers(5, 10))), 3))
    k = int(rng.integers(2, 5))
    breaks = compute_breaks(data, "jenks", k)
    classes = np.array(_classes(data, breaks))
    sse = sum(
        ((data[classes == c] - data[classes == c].mean()) ** 2).sum()
        for c in set(classes)
    )
    assert sse == pytest.approx(_brute_force_sse(data, k), abs=1e-9)


def test_jenks_singleton_top_class_is_kept():
    values = np.array([1.0, 1.1, 1.2, 5.0, 5.1, 20.0])
    breaks = compute_breaks(values, "jenks", 3)
    assert breaks[-1] == breaks[-2] == 20.0
    assert _classes(values, breaks) == [0, 0, 0, 1, 1, 2]


def test_quantile_ties_at_maximum_get_their_own_class():
    values = np.array([0, 1, 2, 3, 4, 100, 100, 100, 100, 100], dtype=float)
    breaks = compute_breaks(values, "quantiles", 4)
    classes = _classes(values, breaks)
    assert classes[-5:] == [len(breaks) - 2] * 5
    assert len(breaks) - 2 not in classes[:5]


def test_quantile_interior_duplicate_edges_dropped():
    values = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], dtype=float)
    breaks = compute_breaks(values, "quantiles", 5)
    assert np.all(np.diff(breaks[:-1]) > 0)
    assert breaks[0] == 0 and breaks[-1] == 4


@pytest.mark.parametrize("k", [0, -1, 2.5, True, "3"])
def test_invalid_k_raises(k):
    with pytest.raises(ValueError):
        compute_breaks(np.arange(10.0), "equal", k)


@pytest.mark.parametrize(
    "breaks", [[1.0], [3.0, 2.0, 5.0], [0.0, np.nan, 1.0], [0.0, np.inf]]
)
def test_choropleth_invalid_breaks_raise(breaks):
    s = pd.Series({"USA": 1.0, "FRA": 2.0})
    with pytest.raises(ValueError):
        choropleth(s, breaks=breaks)


def test_legend_labels_adapt_precision():
    assert _legend_labels(np.array([0, 1e9, 5e9])) == [
        "0 - 1,000,000,000",
        "1,000,000,000 - 5,000,000,000",
    ]
    assert _legend_labels(np.array([0.001, 0.0025, 0.004])) == [
        "0.0010 - 0.0025",
        "0.0025 - 0.0040",
    ]
    assert _legend_labels(np.array([1.0, 2.0, 5.0, 5.0])) == ["1 - 2", "2 - 5", "5"]
    assert _legend_labels(np.array([0.0, 0.5, 1.0]), "{:.0%}") == [
        "0% - 50%",
        "50% - 100%",
    ]


def test_legend_title_defaults_to_value_name(sample_df):
    ax = choropleth(sample_df, location="country", value="risk")
    assert ax.get_legend().get_title().get_text() == "risk"
    plt.close(ax.get_figure())

    ax = choropleth(pd.Series({"USA": 1.0, "FRA": 2.0}, name="score"))
    assert ax.get_legend().get_title().get_text() == "score"
    plt.close(ax.get_figure())

    ax = choropleth(
        sample_df, location="country", value="risk", legend_title="Risk score"
    )
    assert ax.get_legend().get_title().get_text() == "Risk score"
    plt.close(ax.get_figure())


def test_choropleth_legend_fmt(sample_df):
    ax = choropleth(
        sample_df,
        location="country",
        value="risk",
        scheme="equal",
        k=2,
        legend_fmt="{:.1f}",
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["10.0 - 40.0", "40.0 - 70.0"]
    plt.close(ax.get_figure())


def test_choropleth_jenks_colours_match_clusters():
    s = pd.Series(
        {
            "USA": 1.0,
            "CAN": 2.0,
            "MEX": 3.0,
            "FRA": 50.0,
            "DEU": 51.0,
            "ITA": 52.0,
            "BRA": 100.0,
            "ARG": 101.0,
        }
    )
    ax = choropleth(s, scheme="jenks", k=3, legend=False)
    assert _facecolor(ax, "MEX") == _facecolor(ax, "USA")
    assert _facecolor(ax, "ITA") == _facecolor(ax, "FRA")
    assert _facecolor(ax, "ITA") != _facecolor(ax, "BRA")
    plt.close(ax.get_figure())


def test_choropleth_non_numeric_values_raise_clearly():
    df = pd.DataFrame({"iso": ["USA", "FRA"], "v": ["1.5", "high"]})
    with pytest.raises(TypeError, match="'v' must be numeric.*'high'"):
        choropleth(df, location="iso", value="v")


def test_choropleth_numeric_strings_and_missing_values_accepted():
    df = pd.DataFrame({"iso": ["USA", "FRA", "DEU"], "v": ["1.5", None, "3"]})
    ax = choropleth(df, location="iso", value="v")
    assert _facecolor(ax, "FRA") == pytest.approx(matplotlib.colors.to_rgba("#f0f0f0"))
    plt.close(ax.get_figure())


def test_choropleth_warns_on_unresolved_locations():
    df = pd.DataFrame(
        {"c": ["United States", "Atlantis", "Atlantis", None], "v": [1, 2, 3, 4]}
    )
    with pytest.warns(UserWarning, match=r"2 row\(s\).*'Atlantis'") as record:
        ax = choropleth(df, location="c", value="v")
    # Missing (None) locations are not reported as unrecognised names.
    assert not any(
        "'None'" in str(w.message) or "'nan'" in str(w.message) for w in record
    )
    plt.close(ax.get_figure())


def test_choropleth_missing_location_is_not_resolved_as_text():
    from riskplot.geo.choropleth import _resolve_locations, _to_frame

    df = pd.DataFrame({"c": ["France", None, np.nan], "v": [1.0, 2.0, 3.0]})
    frame = _resolve_locations(_to_frame(df, "c", "v"), True)
    assert frame["_iso"].iloc[0] == "FRA"
    assert frame["_iso"].iloc[1:].isna().all()


def test_choropleth_draws_geometry_only_codes():
    # XKX (Kosovo) is in the bundled map but not in ISO 3166 / pycountry.
    s = pd.Series({"XKX": 10.0, "SRB": 1.0, "ALB": 1.0})
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ax = choropleth(s, resolve=False, scheme="equal", k=2)
    assert _facecolor(ax, "XKX") != pytest.approx(matplotlib.colors.to_rgba("#f0f0f0"))
    assert _facecolor(ax, "XKX") != _facecolor(ax, "SRB")
    plt.close(ax.get_figure())
