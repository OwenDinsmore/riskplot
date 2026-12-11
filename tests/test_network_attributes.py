"""Network plot: node attributes honour the caller's column names, ratings and
numeric risk are coloured, duplicate edges are combined, metrics are defined
for empty and disconnected graphs."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

nx = pytest.importorskip("networkx")

from riskplot.base import ColorScheme  # noqa: E402
from riskplot.charts.network import (  # noqa: E402
    MISSING_COLOR,
    NetworkRiskPlot,
    country_network,
    financial_network,
)

LOW = ColorScheme.RISK_COLORS["low"].lower()
MED = ColorScheme.RISK_COLORS["medium"].lower()
HIGH = ColorScheme.RISK_COLORS["high"].lower()


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def node_colors(ax, graph):
    faces = [mcolors.to_hex(c) for c in ax.collections[0].get_facecolors()]
    return dict(zip(graph.nodes(), faces, strict=True))


def test_country_network_uses_its_own_column_names_for_risk():
    d = pd.DataFrame(
        {
            "country": ["USA", "CHN", "GBR"],
            "partner": ["CHN", "GBR", "USA"],
            "strength": [100, 80, 60],
            "risk": ["low", "high", "medium"],
        }
    )
    plot = NetworkRiskPlot()
    fig, ax = plot.plot(
        d, source="country", target="partner", weight="strength", risk="risk"
    )
    got = node_colors(ax, plot.graph)
    # First edge row a node appears in: USA, CHN from row 0 (low), GBR from row 1.
    assert got == {"USA": LOW, "CHN": LOW, "GBR": HIGH}
    fig, ax = country_network(d, risk="risk")
    assert {mcolors.to_hex(c) for c in ax.collections[0].get_facecolors()} == {
        LOW,
        HIGH,
    }


def test_financial_network_colours_ratings_and_accepts_layout():
    d = pd.DataFrame(
        {
            "bank": ["JPM", "BAC", "WFC"],
            "counterparty": ["BAC", "WFC", "XYZ"],
            "exposure": [50.0, 30.0, 25.0],
            "rating": ["AA", "BBB-", "CCC+"],
        }
    )
    fig, ax = financial_network(d, rating="rating", layout="spring")
    faces = {mcolors.to_hex(c) for c in ax.collections[0].get_facecolors()}
    R = ColorScheme.RATING_COLORS
    assert faces == {R["aa"].lower(), R["bbb"].lower(), R["c"].lower()}
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["AA", "BBB-", "CCC+"]


def test_falsy_node_ids_get_their_risk():
    d = pd.DataFrame(
        {"source": [0, 1], "target": [1, 2], "weight": [1, 2], "risk": ["high", "low"]}
    )
    plot = NetworkRiskPlot()
    _, ax = plot.plot(d, risk="risk")
    assert node_colors(ax, plot.graph)[0] == HIGH


def test_constant_numeric_risk_does_not_crash_and_gets_a_colorbar():
    d = pd.DataFrame(
        {
            "source": ["A", "B"],
            "target": ["B", "C"],
            "weight": [1, 2],
            "risk": [0.5, 0.5],
        }
    )
    fig, ax = NetworkRiskPlot().plot(d, risk="risk")
    assert len(fig.axes) == 2  # plot + colorbar
    assert len({mcolors.to_hex(c) for c in ax.collections[0].get_facecolors()}) == 1


def test_numeric_risk_scale_and_missing_values_grey():
    d = pd.DataFrame(
        {
            "source": ["A", "B", "C"],
            "target": ["B", "C", "D"],
            "weight": [1, 2, 3],
            "risk": [0.0, np.nan, 1.0],
        }
    )
    nodes = pd.DataFrame({"risk": [0.0, np.nan, 1.0, 0.5]}, index=["A", "B", "C", "D"])
    plot = NetworkRiskPlot()
    fig, ax = plot.plot(d, risk="risk", node_data=nodes)
    got = node_colors(ax, plot.graph)
    cmap = plt.get_cmap("RdYlGn_r")
    assert got["A"] == mcolors.to_hex(cmap(0.0))
    assert got["C"] == mcolors.to_hex(cmap(1.0))
    assert got["B"] == MISSING_COLOR.lower()
    assert len(fig.axes) == 2


def test_node_data_overrides_first_edge_attribution():
    d = pd.DataFrame(
        {
            "source": ["A", "A"],
            "target": ["B", "C"],
            "weight": [1, 1],
            "risk": ["low", "low"],
        }
    )
    plot = NetworkRiskPlot()
    _, ax = plot.plot(
        d, risk="risk", node_data={"A": "low", "B": "high", "C": "medium"}
    )
    assert node_colors(ax, plot.graph) == {"A": LOW, "B": HIGH, "C": MED}
    assert plot.node_risk == {"A": "low", "B": "high", "C": "medium"}


def test_node_size_from_node_data_and_edge_columns():
    d = pd.DataFrame({"source": ["A"], "target": ["B"], "weight": [1.0], "size": [2.0]})
    plot = NetworkRiskPlot()
    _, ax = plot.plot(
        d,
        node_size="size",
        node_data=pd.DataFrame({"size": [1.0, 3.0]}, index=["A", "B"]),
    )
    assert list(ax.collections[0].get_sizes()) == [300.0, 700.0]
    _, ax = plot.plot(d, node_size="size")
    assert list(ax.collections[0].get_sizes()) == [500.0, 500.0]


@pytest.mark.parametrize(
    "policy,expected", [("sum", 6.0), ("mean", 2.0), ("max", 3.0), ("last", 2.0)]
)
def test_duplicate_edges_are_combined(policy, expected):
    d = pd.DataFrame(
        {
            "source": ["A", "B", "A"],
            "target": ["B", "A", "B"],
            "weight": [1.0, 3.0, 2.0],
        }
    )
    plot = NetworkRiskPlot()
    plot.plot(d, duplicates=policy)
    assert plot.graph["A"]["B"]["weight"] == pytest.approx(expected)
    assert plot.graph["A"]["B"]["n_edges"] == 3


def test_nan_weights_and_missing_endpoints():
    d = pd.DataFrame(
        {
            "source": ["A", "B", None, "A"],
            "target": ["B", "C", "D", "B"],
            "weight": [np.nan, 2.0, 1.0, np.nan],
        }
    )
    plot = NetworkRiskPlot()
    plot.plot(d)
    assert set(plot.graph.nodes()) == {"A", "B", "C"}
    assert np.isnan(plot.graph["A"]["B"]["weight"])  # both NaN stays NaN
    widths = plot._edge_widths()
    assert all(np.isfinite(widths))


def test_invalid_layout_and_policy_raise():
    d = pd.DataFrame({"source": ["A"], "target": ["B"], "weight": [1.0]})
    with pytest.raises(ValueError, match="Unknown layout"):
        NetworkRiskPlot().plot(d, layout="hairball")
    with pytest.raises(ValueError, match="duplicates"):
        NetworkRiskPlot().plot(d, duplicates="first")


@pytest.mark.parametrize("layout", ["shell", "kamada_kawai", "circular"])
def test_other_layouts(layout):
    d = pd.DataFrame(
        {"source": list("ABCD"), "target": list("BCDA"), "weight": [1, 2, 3, 4]}
    )
    fig, _ = NetworkRiskPlot().plot(d, layout=layout)
    assert isinstance(fig, plt.Figure)


def test_spring_layout_is_reproducible():
    d = pd.DataFrame(
        {"source": list("ABCDE"), "target": list("BCDEA"), "weight": [1] * 5}
    )

    def offsets(seed):
        _, ax = NetworkRiskPlot().plot(d, seed=seed)
        return ax.collections[0].get_offsets().copy()

    np.testing.assert_allclose(offsets(7), offsets(7))


def test_metrics_empty_and_disconnected():
    plot = NetworkRiskPlot()
    plot.plot(pd.DataFrame(columns=["source", "target", "weight"]))
    m = plot.get_metrics()
    assert m["nodes"] == 0 and m["components"] == 0 and np.isnan(m["diameter"])

    d = pd.DataFrame(
        {"source": ["A", "B", "X"], "target": ["B", "C", "Y"], "weight": [1, 1, 1]}
    )
    plot.plot(d)
    m = plot.get_metrics()
    assert m["components"] == 2
    assert m["largest_component"] == 3
    assert m["diameter"] == 2
    assert m["avg_path"] == pytest.approx(4 / 3)
