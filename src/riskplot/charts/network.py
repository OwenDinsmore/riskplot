"""Network plots for risk analysis.

Edges come from a DataFrame (one row per relationship). Node attributes (risk
colour, size) can come from two places:

* ``node_data`` -- a mapping, Series or DataFrame keyed by node id. This is the
  unambiguous way to give each node its own value.
* edge columns -- the historical behaviour: a node takes the value of the first
  edge row it appears in (as source or target), using the ``source``/``target``
  column names passed to :meth:`NetworkRiskPlot.plot`.

Risk values may be categorical (``'low'``..``'critical'``, or credit ratings such
as ``'AA'`` / ``'BBB-'``) or numeric. Numeric risk is drawn on a red-yellow-green
colour scale with a colourbar; missing values are drawn grey.
"""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..base import ColorScheme, RiskVisualization

try:
    import networkx as nx

    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    nx = None

LAYOUTS = ("spring", "circular", "shell", "kamada_kawai")
DUPLICATE_POLICIES = ("sum", "mean", "max", "last")
MISSING_COLOR = "#B0B0B0"
NUMERIC_CMAP = "RdYlGn_r"


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_numeric(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    )


def _category_color(value):
    """Colour for a categorical risk level or a credit rating, else ``None``."""
    key = str(value).strip().lower()
    if key in ColorScheme.RISK_COLORS:
        return ColorScheme.RISK_COLORS[key]
    # Credit ratings: 'AA+' / 'BBB-' share their letter grade's colour.
    grade = key.rstrip("+-")
    if grade in ColorScheme.RATING_COLORS:
        return ColorScheme.RATING_COLORS[grade]
    if grade in ("ccc", "cc"):
        return ColorScheme.RATING_COLORS["c"]
    return None


def _combine(old, new, policy):
    """Combine two weights of a repeated edge; NaN only if both are NaN."""
    if policy == "last":
        return new
    if np.isnan(old):
        return new
    if np.isnan(new):
        return old
    return max(old, new) if policy == "max" else old + new


class NetworkRiskPlot(RiskVisualization):
    """Network plot for relationships between entities."""

    def __init__(self, config=None):
        if not HAS_NETWORKX:
            raise ImportError("NetworkX required. Install with: pip install networkx")
        super().__init__(config)
        self.graph = None
        self.node_risk = {}

    def plot(
        self,
        data,
        source="source",
        target="target",
        weight="weight",
        risk=None,
        layout="spring",
        node_size=None,
        node_data=None,
        duplicates="sum",
        seed=0,
        **kwargs,
    ):
        """Create a network plot.

        Parameters
        ----------
        data : pandas.DataFrame
            One row per edge.
        source, target, weight : str
            Edge columns. Rows with a missing source or target are dropped.
        risk : str, optional
            Name of the risk attribute: looked up in ``node_data`` first, then in
            the edge columns of ``data``.
        layout : {'spring', 'circular', 'shell', 'kamada_kawai'}
            Node layout. ``spring`` is seeded with ``seed`` so plots are
            reproducible.
        node_size : str, optional
            Name of a numeric size attribute (``node_data`` first, then edge
            columns).
        node_data : mapping, Series or DataFrame, optional
            Per-node attributes keyed by node id (DataFrame index = node id). A
            Series or dict is used for ``risk``.
        duplicates : {'sum', 'mean', 'max', 'last'}
            How to combine the weights of repeated edges (A-B listed twice, or as
            A-B and B-A). Default ``'sum'``: two exposures to the same
            counterparty add up.
        seed : int or None
            Seed for the spring layout.

        Returns
        -------
        (matplotlib.figure.Figure, matplotlib.axes.Axes)
        """
        required = [source, target, weight]
        missing = [col for col in required if col not in data.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        if layout not in LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}; expected one of {LAYOUTS}")
        if duplicates not in DUPLICATE_POLICIES:
            raise ValueError(
                f"Unknown duplicates policy {duplicates!r}; "
                f"expected one of {DUPLICATE_POLICIES}"
            )

        edges = data[data[source].notna() & data[target].notna()]
        self.graph = self._build_graph(edges, source, target, weight, duplicates)

        fig, ax = self._setup_figure(**kwargs)
        pos = self._layout(layout, seed)

        nodes = list(self.graph.nodes())
        risk_values = self._node_values(nodes, edges, source, target, risk, node_data)
        self.node_risk = risk_values
        colors, scale = self._get_colors(nodes, risk_values)
        size_values = self._node_values(
            nodes, edges, source, target, node_size, node_data
        )
        sizes = self._get_sizes(nodes, size_values)
        widths = self._edge_widths()

        nx.draw_networkx_nodes(
            self.graph,
            pos,
            node_color=colors,
            node_size=sizes,
            alpha=self.config.alpha,
            ax=ax,
        )
        nx.draw_networkx_edges(
            self.graph, pos, width=widths, alpha=0.6, edge_color="gray", ax=ax
        )
        nx.draw_networkx_labels(
            self.graph,
            pos,
            font_size=self.config.font_size,
            font_color=self.config.text_color,
            ax=ax,
        )

        ax.set_title(
            kwargs.get("title", "Network Plot"), fontsize=self.config.title_size
        )
        ax.axis("off")

        if scale is not None:
            sm = plt.cm.ScalarMappable(cmap=NUMERIC_CMAP, norm=scale)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.7, label=str(risk))
        elif risk is not None:
            self._add_legend(ax, risk_values)

        plt.tight_layout()
        return fig, ax

    # ------------------------------------------------------------------ build

    @staticmethod
    def _build_graph(edges, source, target, weight, duplicates):
        graph = nx.Graph()
        for s, t, w in zip(edges[source], edges[target], edges[weight]):
            w = np.nan if _is_missing(w) else float(w)
            if graph.has_edge(s, t):
                seen = graph[s][t]
                seen[weight] = _combine(seen[weight], w, duplicates)
                seen["n_edges"] += 1
            else:
                graph.add_edge(s, t, **{weight: w, "n_edges": 1})
        if duplicates == "mean":
            for _, _, attrs in graph.edges(data=True):
                attrs[weight] = attrs[weight] / attrs["n_edges"]
        graph.graph["weight_attr"] = weight
        return graph

    def _layout(self, layout, seed):
        if self.graph.number_of_nodes() == 0:
            return {}
        if layout == "circular":
            return nx.circular_layout(self.graph)
        if layout == "shell":
            return nx.shell_layout(self.graph)
        if layout == "kamada_kawai":
            return nx.kamada_kawai_layout(self.graph)
        return nx.spring_layout(self.graph, k=1, iterations=50, seed=seed)

    @staticmethod
    def _node_values(nodes, edges, source, target, attr, node_data):
        """``{node: value}`` for ``attr`` from ``node_data`` or the first edge row."""
        if attr is None:
            return {}
        values = {}
        if node_data is not None:
            if isinstance(node_data, pd.DataFrame):
                if attr in node_data.columns:
                    values = node_data[attr].to_dict()
            elif isinstance(node_data, pd.Series):
                values = node_data.to_dict()
            else:
                values = dict(node_data)
        if not values and attr in edges.columns:
            for s, t, v in zip(edges[source], edges[target], edges[attr]):
                values.setdefault(s, v)
                values.setdefault(t, v)
        return {n: values[n] for n in nodes if n in values}

    def _edge_widths(self):
        weight = self.graph.graph.get("weight_attr", "weight")
        w = np.array([d[weight] for _, _, d in self.graph.edges(data=True)], float)
        if w.size == 0:
            return [1.0]
        finite = w[np.isfinite(w)]
        if finite.size == 0:
            return [1.0] * w.size
        lo, hi = finite.min(), finite.max()
        if hi > lo:
            widths = 1 + 4 * (w - lo) / (hi - lo)
        else:
            widths = np.full(w.size, 2.0)
        widths[~np.isfinite(widths)] = 1.0
        return widths.tolist()

    # ----------------------------------------------------------- appearance

    def _get_colors(self, nodes, risk_values):
        """Node colours and, for numeric risk, the colour normaliser."""
        default = ColorScheme.RISK_COLORS["medium"]
        if not risk_values:
            return [default] * len(nodes), None

        present = [v for v in risk_values.values() if not _is_missing(v)]
        if present and all(_is_numeric(v) for v in present):
            arr = np.array(present, dtype=float)
            lo, hi = float(arr.min()), float(arr.max())
            if hi == lo:  # a single level: centre it on the scale
                lo, hi = lo - 0.5, hi + 0.5
            norm = mcolors.Normalize(vmin=lo, vmax=hi)
            cmap = plt.get_cmap(NUMERIC_CMAP)
            colors = []
            for node in nodes:
                v = risk_values.get(node)
                colors.append(MISSING_COLOR if _is_missing(v) else cmap(norm(float(v))))
            return colors, norm

        colors = []
        for node in nodes:
            v = risk_values.get(node)
            if _is_missing(v):
                colors.append(MISSING_COLOR if node in risk_values else default)
            else:
                colors.append(_category_color(v) or default)
        return colors, None

    @staticmethod
    def _get_sizes(nodes, size_values):
        """Node sizes: 100 + 200 x value (value defaults to 1)."""
        if not size_values:
            return [300] * len(nodes)
        sizes = []
        for node in nodes:
            v = size_values.get(node, 1)
            v = 1.0 if _is_missing(v) else float(v)
            sizes.append(100 + v * 200)
        return sizes

    def _add_legend(self, ax, risk_values):
        """Legend of the categorical levels that are actually on the plot."""
        from matplotlib.patches import Patch

        seen = {}
        for v in risk_values.values():
            if _is_missing(v) or _is_numeric(v):
                continue
            color = _category_color(v)
            if color is not None:
                seen.setdefault(str(v).strip(), color)
        patches = [
            Patch(facecolor=c, label=label if label.isupper() else label.title())
            for label, c in seen.items()
        ]
        if any(_is_missing(v) for v in risk_values.values()):
            patches.append(Patch(facecolor=MISSING_COLOR, label="Missing"))
        if patches:
            ax.legend(handles=patches, loc="upper right", bbox_to_anchor=(1.15, 1))

    # -------------------------------------------------------------- metrics

    def get_metrics(self):
        """Basic network metrics.

        Diameter and average path length are computed on the largest connected
        component when the graph is disconnected (``inf`` was not informative);
        ``components`` and ``largest_component`` say how much of the graph that
        covers.
        """
        if self.graph is None:
            raise ValueError("No graph. Call plot() first.")

        g = self.graph
        n = g.number_of_nodes()
        if n == 0:
            return {
                "nodes": 0,
                "edges": 0,
                "density": 0.0,
                "clustering": 0.0,
                "components": 0,
                "largest_component": 0,
                "diameter": float("nan"),
                "avg_path": float("nan"),
            }
        components = list(nx.connected_components(g))
        largest = g.subgraph(max(components, key=len))
        multi = largest.number_of_nodes() > 1
        return {
            "nodes": n,
            "edges": g.number_of_edges(),
            "density": nx.density(g),
            "clustering": nx.average_clustering(g),
            "components": len(components),
            "largest_component": largest.number_of_nodes(),
            "diameter": nx.diameter(largest) if multi else 0,
            "avg_path": nx.average_shortest_path_length(largest) if multi else 0.0,
        }

    def get_central_nodes(self, method="betweenness"):
        """Get most central nodes."""
        if self.graph is None:
            raise ValueError("No graph. Call plot() first.")

        if method == "betweenness":
            return nx.betweenness_centrality(self.graph)
        elif method == "closeness":
            return nx.closeness_centrality(self.graph)
        elif method == "degree":
            return nx.degree_centrality(self.graph)
        else:
            raise ValueError(f"Unknown method: {method}")


def country_network(
    data, country="country", partner="partner", strength="strength", risk=None, **kwargs
):
    """Country interaction network."""
    plot = NetworkRiskPlot()
    return plot.plot(
        data, source=country, target=partner, weight=strength, risk=risk, **kwargs
    )


def financial_network(
    data,
    bank="bank",
    counterparty="counterparty",
    exposure="exposure",
    rating=None,
    **kwargs,
):
    """Financial institution network (ratings such as 'AA' / 'BBB-' are coloured)."""
    kwargs.setdefault("layout", "circular")
    plot = NetworkRiskPlot()
    return plot.plot(
        data,
        source=bank,
        target=counterparty,
        weight=exposure,
        risk=rating,
        **kwargs,
    )
