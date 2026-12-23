"""Scenario stress testing.

Three complementary ways to ask "what does this portfolio lose if ...":

* **Historical scenarios** (:func:`historical_stress`): replay the asset
  returns of named windows (e.g. "GFC", "Covid crash") on today's weights, or
  let :func:`worst_windows` find the worst non-overlapping rolling windows for
  this portfolio automatically.  Each scenario reports the buy-and-hold
  portfolio P&L, its exact per-asset contributions and the maximum drawdown
  reached inside the window.
* **Hypothetical factor shocks** (:func:`factor_shock`): shock a few assets
  or factors by chosen amounts and propagate the shock to every other asset
  through the Gaussian conditional expectation

  .. math::  E[x_u \\mid x_s] = \\mu_u + \\Sigma_{us}\\Sigma_{ss}^{-1}(x_s - \\mu_s),

  with the conditional covariance
  :math:`\\Sigma_{uu} - \\Sigma_{us}\\Sigma_{ss}^{-1}\\Sigma_{su}` giving
  uncertainty bands around each propagated move and around the portfolio
  P&L.
* **Reverse stress test** (:func:`reverse_stress`): the single most likely
  joint move (smallest Mahalanobis distance from ``mu``) that produces a
  given portfolio loss.  Under a Gaussian model it has the closed form

  .. math::  x^* = \\mu - \\Sigma w\\,\\frac{L + w'\\mu}{w'\\Sigma w},
             \\qquad d = \\frac{L + w'\\mu}{\\sqrt{w'\\Sigma w}},

  where ``L`` is the loss (positive number) and ``d`` the Mahalanobis
  distance of the scenario.

All returns are simple returns in consistent units (the covariance and shocks
of :func:`factor_shock` / :func:`reverse_stress` must share a horizon).
P&L is expressed as a fraction of the starting portfolio value when the
weights sum to one; otherwise it is in units of the weights (e.g. pass
dollar positions to get dollar P&L).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "worst_windows",
    "historical_stress",
    "factor_shock",
    "reverse_stress",
    "HistoricalStressResult",
    "FactorShockResult",
    "ReverseStressResult",
    "scenario_pnl_plot",
    "stress_contribution_heatmap",
    "shock_plot",
    "reverse_stress_plot",
    "stress_dashboard",
]


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _clean_returns(returns) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame (one column per asset)")
    if returns.shape[1] < 1:
        raise ValueError("returns has no columns")
    if len(set(returns.columns)) != returns.shape[1]:
        raise ValueError("asset names (returns columns) must be unique")
    data = returns.apply(pd.to_numeric, errors="coerce").astype(float)
    if np.isinf(data.to_numpy()).any():
        raise ValueError("returns contain infinite values")
    if (data.to_numpy() <= -1.0).any():
        raise ValueError("simple returns must be greater than -1 (-100%)")
    return data


def _weights(weights, names: Sequence) -> pd.Series:
    """Align weights to ``names``; missing assets get weight 0."""
    names = list(names)
    if weights is None:
        return pd.Series(np.full(len(names), 1.0 / len(names)), index=names)
    if isinstance(weights, Mapping) and not isinstance(weights, pd.Series):
        weights = pd.Series(dict(weights), dtype=float)
    if isinstance(weights, pd.Series):
        unknown = [k for k in weights.index if k not in names]
        if unknown:
            raise ValueError(f"weights reference unknown assets: {unknown}")
        w = weights.astype(float).reindex(names).fillna(0.0)
    else:
        arr = np.asarray(weights, dtype=float).ravel()
        if arr.size != len(names):
            raise ValueError(
                f"weights has {arr.size} entries but there are {len(names)} assets"
            )
        w = pd.Series(arr, index=names)
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError("weights must be finite")
    if np.allclose(w.to_numpy(), 0.0):
        raise ValueError("weights are all zero")
    return w


def _cov(cov, names=None) -> pd.DataFrame:
    if isinstance(cov, pd.DataFrame):
        if list(cov.index) != list(cov.columns):
            raise ValueError("covariance index and columns must match")
        c = cov.astype(float)
    else:
        arr = np.asarray(cov, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("covariance must be a square matrix")
        labels = (
            list(names)
            if names is not None
            else [f"asset_{i}" for i in range(arr.shape[0])]
        )
        if len(labels) != arr.shape[0]:
            raise ValueError("names length does not match covariance size")
        c = pd.DataFrame(arr, index=labels, columns=labels)
    a = c.to_numpy()
    if not np.isfinite(a).all():
        raise ValueError("covariance must be finite")
    if not np.allclose(a, a.T, atol=1e-10 * max(1.0, np.abs(a).max())):
        raise ValueError("covariance must be symmetric")
    eig = np.linalg.eigvalsh((a + a.T) / 2)
    if eig.min() < -1e-8 * max(1.0, abs(eig.max())):
        raise ValueError("covariance must be positive semi-definite")
    return c


def _mu(mu, names) -> pd.Series:
    if mu is None:
        return pd.Series(0.0, index=list(names))
    if isinstance(mu, Mapping) and not isinstance(mu, pd.Series):
        mu = pd.Series(dict(mu), dtype=float)
    if isinstance(mu, pd.Series):
        missing = [n for n in names if n not in mu.index]
        if missing:
            raise ValueError(f"mu is missing assets: {missing}")
        m = mu.astype(float).reindex(list(names))
    else:
        arr = np.asarray(mu, dtype=float).ravel()
        if arr.size != len(names):
            raise ValueError("mu length does not match covariance size")
        m = pd.Series(arr, index=list(names))
    if not np.isfinite(m.to_numpy()).all():
        raise ValueError("mu must be finite")
    return m


def _max_drawdown(values: np.ndarray, start: float) -> float:
    """Largest peak-to-trough fall of a value path that starts at ``start``.

    Returned as a non-positive fraction of the peak (``-0.2`` = 20% fall).
    For long-short books the starting gross value may be tiny or negative;
    then the drawdown is measured in value units relative to ``start``'s
    absolute size.
    """
    path = np.concatenate([[start], values])
    peak = np.maximum.accumulate(path)
    if np.all(peak > 0):
        dd = path / peak - 1.0
    else:
        dd = (path - peak) / max(abs(start), 1e-12)
    return float(min(dd.min(), 0.0))


# ---------------------------------------------------------------------------
# historical scenarios
# ---------------------------------------------------------------------------


def _bh_rolling_pnl(x: np.ndarray, w: np.ndarray, window: int) -> np.ndarray:
    """Buy-and-hold P&L of every length-``window`` window (index = start row)."""
    growth = np.vstack([np.ones(x.shape[1]), np.cumprod(1.0 + x, axis=0)])
    g = growth[window:] / growth[:-window]  # (n - window + 1, p)
    return (g - 1.0) @ w


def worst_windows(
    returns: pd.DataFrame,
    weights=None,
    window: int = 21,
    n: int = 5,
) -> dict[str, tuple]:
    """Find the ``n`` worst non-overlapping rolling windows for a portfolio.

    Windows are ranked by buy-and-hold portfolio P&L over ``window`` rows,
    and chosen greedily: the worst window first, then the worst window that
    does not overlap any already chosen, and so on.  Rows with missing
    values are dropped first.

    Returns
    -------
    dict
        ``{"worst 1": (start_label, end_label), ...}`` (inclusive labels),
        ready to pass as ``scenarios`` to :func:`historical_stress`.
    """
    data = _clean_returns(returns).dropna(how="any")
    window = int(window)
    if window < 1:
        raise ValueError("window must be at least 1")
    if n < 1:
        raise ValueError("n must be at least 1")
    if len(data) < window:
        raise ValueError(
            f"need at least window={window} complete rows, got {len(data)}"
        )
    w = _weights(weights, data.columns).to_numpy()
    pnl = _bh_rolling_pnl(data.to_numpy(), w, window)
    order = np.argsort(pnl, kind="stable")
    taken = np.zeros(len(pnl), dtype=bool)
    chosen: list[int] = []
    for s in order:
        if taken[s]:
            continue
        chosen.append(int(s))
        taken[max(0, s - window + 1) : s + window] = True
        if len(chosen) == n:
            break
    idx = data.index
    return {
        f"worst {k + 1}": (idx[s], idx[s + window - 1]) for k, s in enumerate(chosen)
    }


@dataclass
class HistoricalStressResult:
    """Output of :func:`historical_stress`.

    Attributes
    ----------
    table : DataFrame
        One row per scenario: ``start``, ``end``, ``n_periods``, ``pnl``
        (buy-and-hold P&L), ``max_drawdown`` (worst peak-to-trough inside
        the window), ``trough`` (label where the drawdown bottomed) and
        ``worst_asset``.
    contributions : DataFrame
        Scenario x asset P&L contributions; rows sum exactly to ``pnl``.
    asset_returns : DataFrame
        Scenario x asset cumulative returns over each window.
    paths : dict
        Scenario -> Series of portfolio value (starting value excluded).
    weights : Series
    """

    table: pd.DataFrame
    contributions: pd.DataFrame
    asset_returns: pd.DataFrame
    paths: dict
    weights: pd.Series
    compounding: bool = True

    def summary(self) -> pd.DataFrame:
        return self.table.copy()

    def worst(self) -> str:
        """Name of the scenario with the largest loss."""
        return str(self.table["pnl"].idxmin())


def historical_stress(
    returns: pd.DataFrame,
    weights=None,
    scenarios: Mapping[str, tuple] | None = None,
    window: int = 21,
    n_worst: int = 5,
    compounding: bool = True,
) -> HistoricalStressResult:
    """Replay historical windows on the current portfolio weights.

    Parameters
    ----------
    returns : DataFrame
        Periodic simple returns, one column per asset, indexed by date (or any
        sortable label).
    weights : Series, mapping, array or None
        Current portfolio weights (or positions).  ``None`` = equal weight.
        Assets absent from a Series/mapping get weight 0.
    scenarios : mapping or None
        ``{name: (start, end)}`` with inclusive label bounds, as accepted by
        ``returns.loc[start:end]``.  ``None`` finds the ``n_worst`` worst
        non-overlapping ``window``-row windows with :func:`worst_windows`.
    compounding : bool
        ``True`` (default): buy-and-hold, each asset grows by
        ``prod(1 + r) - 1`` and the portfolio drifts with prices.
        ``False``: constant weights, returns are summed (a linear
        approximation that ignores compounding).

    Notes
    -----
    Contributions are exact under both conventions: with buy-and-hold the
    portfolio P&L is ``sum_i w_i (G_i - 1)``.  Within a scenario, an asset
    with missing returns is treated as flat (0%) on those rows; a scenario
    in which an asset with non-zero weight has *no* data at all raises.
    """
    data = _clean_returns(returns)
    if not data.index.is_monotonic_increasing:
        data = data.sort_index()
    w = _weights(weights, data.columns)
    if scenarios is None:
        scenarios = worst_windows(data, w, window=window, n=n_worst)
    if not scenarios:
        raise ValueError("no scenarios given")

    rows, contribs, rets, paths = [], {}, {}, {}
    wv = w.to_numpy()
    start_value = float(wv.sum())
    for name, bounds in scenarios.items():
        try:
            start, end = bounds
        except (TypeError, ValueError):
            raise ValueError(f"scenario {name!r} must be a (start, end) pair") from None
        block = data.loc[start:end]
        if block.empty:
            raise ValueError(f"scenario {name!r} selects no rows")
        empty_assets = [
            c for c, wi in zip(block.columns, wv) if wi != 0 and block[c].isna().all()
        ]
        if empty_assets:
            raise ValueError(
                f"scenario {name!r} has no returns for held assets {empty_assets}"
            )
        x = block.fillna(0.0).to_numpy()
        if compounding:
            growth = np.cumprod(1.0 + x, axis=0)
            asset_ret = growth[-1] - 1.0
            value = growth @ wv
        else:
            cum = np.cumsum(x, axis=0)
            asset_ret = cum[-1]
            value = start_value + cum @ wv
        contrib = wv * asset_ret
        pnl = float(contrib.sum())
        dd = _max_drawdown(value, start_value)
        path = pd.Series(value, index=block.index, name=name)
        trough_pos = int(np.argmin(np.concatenate([[start_value], value])))
        trough = block.index[trough_pos - 1] if trough_pos > 0 else block.index[0]
        rows.append(
            {
                "scenario": name,
                "start": block.index[0],
                "end": block.index[-1],
                "n_periods": len(block),
                "pnl": pnl,
                "max_drawdown": dd,
                "trough": trough,
                "worst_asset": block.columns[int(np.argmin(contrib))],
            }
        )
        contribs[name] = contrib
        rets[name] = asset_ret
        paths[name] = path

    table = pd.DataFrame(rows).set_index("scenario")
    cols = list(data.columns)
    return HistoricalStressResult(
        table=table,
        contributions=pd.DataFrame.from_dict(contribs, orient="index", columns=cols),
        asset_returns=pd.DataFrame.from_dict(rets, orient="index", columns=cols),
        paths=paths,
        weights=w,
        compounding=compounding,
    )


# ---------------------------------------------------------------------------
# hypothetical shocks
# ---------------------------------------------------------------------------


def _z(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    from scipy.stats import norm

    return float(norm.ppf(0.5 + confidence / 2.0))


@dataclass
class FactorShockResult:
    """Output of :func:`factor_shock`.

    Attributes
    ----------
    table : DataFrame
        Per asset: ``shocked`` (bool), ``expected`` move (the shock itself for
        shocked assets, the conditional mean otherwise), ``std`` (conditional
        standard deviation, 0 for shocked assets), ``lower``/``upper`` band,
        ``weight`` and ``contribution`` (= weight x expected).
    pnl : float
        Expected portfolio P&L given the shocks.
    pnl_std : float
        Conditional standard deviation of the portfolio P&L.
    pnl_band : (float, float)
    conditional_cov : DataFrame
        Covariance of the unshocked assets given the shocks.
    """

    table: pd.DataFrame
    pnl: float
    pnl_std: float
    pnl_band: tuple
    conditional_cov: pd.DataFrame
    shocks: pd.Series
    confidence: float
    rank_deficient: bool = False

    def summary(self) -> pd.DataFrame:
        return self.table.copy()

    @property
    def contributions(self) -> pd.Series:
        return self.table["contribution"].copy()


def factor_shock(
    cov,
    shocks: Mapping[str, float],
    weights=None,
    mu=None,
    confidence: float = 0.95,
) -> FactorShockResult:
    """Propagate shocks on some assets/factors to the rest of the universe.

    Parameters
    ----------
    cov : DataFrame or array
        Covariance of asset (and factor) returns over the stress horizon.
    shocks : mapping
        ``{asset: move}`` for the shocked subset, in the same units as
        ``cov`` (e.g. ``{"Equity": -0.25, "Rates": 0.01}``).
    weights : Series, mapping, array or None
        Portfolio weights over the same assets.  Pure factors can be
        included in ``cov`` with weight 0.  ``None`` = equal weight.
    mu : Series, mapping, array or None
        Unconditional expected moves over the horizon (default 0).
    confidence : float
        Two-sided coverage of the Gaussian ``lower``/``upper`` bands.

    Notes
    -----
    ``Sigma_ss`` is inverted with a pseudo-inverse, so redundant shocked
    factors (e.g. perfectly correlated) are handled; inconsistent shocks on
    a singular block are then projected and ``rank_deficient`` is set.
    """
    c = _cov(cov)
    names = list(c.index)
    if not shocks:
        raise ValueError("give at least one shock")
    shock = pd.Series(dict(shocks), dtype=float)
    unknown = [k for k in shock.index if k not in names]
    if unknown:
        raise ValueError(f"shocks reference unknown assets: {unknown}")
    if not np.isfinite(shock.to_numpy()).all():
        raise ValueError("shocks must be finite")
    m = _mu(mu, names)
    w = _weights(weights, names)
    z = _z(confidence)

    s_idx = [names.index(k) for k in shock.index]
    u_idx = [i for i in range(len(names)) if i not in s_idx]
    a = c.to_numpy()
    s_ss = a[np.ix_(s_idx, s_idx)]
    rank = np.linalg.matrix_rank(s_ss) if s_ss.size else 0
    rank_deficient = rank < len(s_idx)
    if np.allclose(s_ss, 0.0):
        raise ValueError("shocked assets have zero variance; nothing to propagate")
    s_inv = np.linalg.pinv(s_ss, hermitian=True)
    dev = shock.to_numpy() - m.to_numpy()[s_idx]

    expected = m.to_numpy().copy()
    expected[s_idx] = shock.to_numpy()
    cond_cov = np.zeros((len(u_idx), len(u_idx)))
    if u_idx:
        s_us = a[np.ix_(u_idx, s_idx)]
        beta = s_us @ s_inv
        expected[u_idx] = m.to_numpy()[u_idx] + beta @ dev
        cond_cov = a[np.ix_(u_idx, u_idx)] - beta @ s_us.T
        cond_cov = (cond_cov + cond_cov.T) / 2.0
        # clip tiny negative eigenvalues from round-off
        ev, vec = np.linalg.eigh(cond_cov)
        cond_cov = (vec * np.clip(ev, 0.0, None)) @ vec.T

    std = np.zeros(len(names))
    if u_idx:
        std[u_idx] = np.sqrt(np.clip(np.diag(cond_cov), 0.0, None))
    wv = w.to_numpy()
    contrib = wv * expected
    pnl = float(contrib.sum())
    wu = wv[u_idx] if u_idx else np.zeros(0)
    pnl_std = float(math.sqrt(max(float(wu @ cond_cov @ wu), 0.0))) if u_idx else 0.0

    shocked = np.zeros(len(names), dtype=bool)
    shocked[s_idx] = True
    table = pd.DataFrame(
        {
            "shocked": shocked,
            "expected": expected,
            "std": std,
            "lower": expected - z * std,
            "upper": expected + z * std,
            "weight": wv,
            "contribution": contrib,
        },
        index=names,
    )
    u_names = [names[i] for i in u_idx]
    return FactorShockResult(
        table=table,
        pnl=pnl,
        pnl_std=pnl_std,
        pnl_band=(pnl - z * pnl_std, pnl + z * pnl_std),
        conditional_cov=pd.DataFrame(cond_cov, index=u_names, columns=u_names),
        shocks=shock,
        confidence=confidence,
        rank_deficient=bool(rank_deficient),
    )


# ---------------------------------------------------------------------------
# reverse stress test
# ---------------------------------------------------------------------------


@dataclass
class ReverseStressResult:
    """Output of :func:`reverse_stress`.

    Attributes
    ----------
    scenario : Series
        The most likely asset moves producing the target loss.
    contributions : Series
        ``weight x move`` per asset; sums to ``-loss``.
    loss : float
        Target loss (positive = money lost).
    distance : float
        Mahalanobis distance of the scenario from ``mu`` (in standard
        deviations of the portfolio P&L).
    probability : float
        Gaussian probability that the portfolio loses at least ``loss``:
        ``Phi(-distance)`` (or ``1 - Phi(distance)`` when the "loss" is
        already better than the expected P&L).
    z_scores : Series
        Each asset's move in its own standard deviations.
    """

    scenario: pd.Series
    contributions: pd.Series
    loss: float
    distance: float
    probability: float
    z_scores: pd.Series
    expected_pnl: float
    pnl_std: float
    weights: pd.Series = field(repr=False, default=None)

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "move": self.scenario,
                "z": self.z_scores,
                "weight": self.weights,
                "contribution": self.contributions,
            }
        )


def reverse_stress(cov, weights, loss: float, mu=None) -> ReverseStressResult:
    """Most likely scenario that makes the portfolio lose ``loss``.

    Minimises the Mahalanobis distance ``(x - mu)' S^+ (x - mu)`` subject to
    ``w'x = -loss``.  The solution moves every asset along ``S w`` (its
    covariance with the portfolio), which is why it is the natural "what
    breaks us" scenario: assets that co-move with the book fall together,
    hedges rally.

    Parameters
    ----------
    cov : DataFrame or array
        Covariance of returns over the stress horizon.
    weights : Series, mapping or array
        Portfolio weights (or positions; then ``loss`` is in the same units).
    loss : float
        Target loss as a positive number (``0.2`` = lose 20% of value).
    mu : optional
        Expected moves (default 0).
    """
    c = _cov(cov)
    names = list(c.index)
    if weights is None:
        raise ValueError("weights are required for a reverse stress test")
    w = _weights(weights, names)
    m = _mu(mu, names)
    loss = float(loss)
    if not math.isfinite(loss):
        raise ValueError("loss must be finite")
    a = c.to_numpy()
    wv = w.to_numpy()
    sw = a @ wv
    var = float(wv @ sw)
    if var <= 1e-18:
        raise ValueError(
            "portfolio has zero variance under this covariance; no finite "
            "scenario changes its P&L"
        )
    sd = math.sqrt(var)
    exp_pnl = float(wv @ m.to_numpy())
    gap = loss + exp_pnl  # how far below its mean the P&L must go
    move = m.to_numpy() - sw * gap / var
    distance = abs(gap) / sd
    from scipy.stats import norm

    prob = float(norm.cdf(-gap / sd))
    vols = np.sqrt(np.clip(np.diag(a), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        zs = np.where(vols > 0, (move - m.to_numpy()) / vols, 0.0)
    return ReverseStressResult(
        scenario=pd.Series(move, index=names, name="move"),
        contributions=pd.Series(wv * move, index=names, name="contribution"),
        loss=loss,
        distance=float(distance),
        probability=prob,
        z_scores=pd.Series(zs, index=names, name="z"),
        expected_pnl=exp_pnl,
        pnl_std=sd,
        weights=w,
    )


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

_NEG = "#C0392B"
_POS = "#2E8B57"
_NEUTRAL = "#4682B4"


def _ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _pad_x(ax, values, frac: float = 0.15) -> None:
    """Widen the x-range so value labels outside the bars stay readable."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    lo, hi = min(float(v.min()), 0.0), max(float(v.max()), 0.0)
    span = (hi - lo) or 1.0
    ax.set_xlim(lo - frac * span * (lo < 0), hi + frac * span * (hi > 0) or None)


def _fmt_prob(p: float) -> str:
    return f"{p:.2%}" if p >= 1e-4 else f"{p:.1e}"


def scenario_pnl_plot(
    result: HistoricalStressResult,
    ax=None,
    figsize=(8, 5),
    pct: bool = True,
    title: str | None = "Historical stress scenarios",
):
    """Horizontal bars of scenario P&L with the in-window max drawdown marked."""
    if not isinstance(result, HistoricalStressResult):
        raise TypeError("result must be a HistoricalStressResult")
    fig, ax = _ax(ax, figsize)
    t = result.table.sort_values("pnl", ascending=False)
    scale = 100.0 if pct else 1.0
    y = np.arange(len(t))
    pnl = t["pnl"].to_numpy() * scale
    colors = [_NEG if v < 0 else _POS for v in pnl]
    ax.barh(y, pnl, color=colors, alpha=0.85, label="P&L")
    show_dd = bool(np.isclose(result.weights.sum(), 1.0))
    if show_dd:
        ax.scatter(
            t["max_drawdown"].to_numpy() * scale,
            y,
            marker="|",
            s=250,
            color="black",
            zorder=3,
            label="max drawdown",
        )
    dd_vals = t["max_drawdown"].to_numpy() * scale if show_dd else pnl
    for yi, v, d in zip(y, pnl, dd_vals):
        ax.annotate(
            f"{v:.1f}%" if pct else f"{v:.3g}",
            (min(v, d) if v < 0 else v, yi),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=8,
        )
    _pad_x(ax, np.concatenate([pnl, dd_vals]), frac=0.2)
    ax.set_yticks(y)
    ax.set_yticklabels(list(t.index))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("portfolio P&L (%)" if pct else "portfolio P&L")
    ax.legend(loc="best", fontsize=8)
    if title:
        ax.set_title(title)
    return fig, ax


def stress_contribution_heatmap(
    result,
    ax=None,
    figsize=(9, 5),
    pct: bool = True,
    annotate: bool = True,
    cmap: str = "RdYlGn",
    title: str | None = "P&L contribution by asset",
):
    """Scenario x asset heatmap of P&L contributions (diverging around 0).

    Accepts a :class:`HistoricalStressResult` (all scenarios) or a single
    :class:`FactorShockResult` / :class:`ReverseStressResult` (one row).
    """
    if isinstance(result, HistoricalStressResult):
        data = result.contributions
    elif isinstance(result, FactorShockResult):
        data = result.contributions.to_frame("shock").T
    elif isinstance(result, ReverseStressResult):
        data = result.contributions.to_frame("reverse").T
    else:
        raise TypeError("unsupported result type")
    fig, ax = _ax(ax, figsize)
    scale = 100.0 if pct else 1.0
    vals = data.to_numpy(dtype=float) * scale
    lim = float(np.nanmax(np.abs(vals))) if vals.size else 1.0
    lim = lim if lim > 0 else 1.0
    im = ax.imshow(vals, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(data.shape[1]))
    ax.set_xticklabels([str(c) for c in data.columns], rotation=45, ha="right")
    ax.set_yticks(range(data.shape[0]))
    ax.set_yticklabels([str(i) for i in data.index])
    if annotate and vals.size <= 400:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                ax.text(
                    j,
                    i,
                    f"{v:.1f}" if pct else f"{v:.2g}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.6 * lim else "black",
                )
    fig.colorbar(im, ax=ax, label="contribution (%)" if pct else "contribution")
    if title:
        ax.set_title(title)
    return fig, ax


def shock_plot(
    result: FactorShockResult,
    ax=None,
    figsize=(8, 5),
    pct: bool = True,
    title: str | None = None,
):
    """Shocked moves and propagated conditional moves with uncertainty bands."""
    if not isinstance(result, FactorShockResult):
        raise TypeError("result must be a FactorShockResult")
    fig, ax = _ax(ax, figsize)
    t = result.table
    scale = 100.0 if pct else 1.0
    x = np.arange(len(t))
    exp = t["expected"].to_numpy() * scale
    err = np.vstack(
        [
            (t["expected"] - t["lower"]).to_numpy() * scale,
            (t["upper"] - t["expected"]).to_numpy() * scale,
        ]
    )
    colors = [
        "#34495E" if s else (_NEG if v < 0 else _POS) for s, v in zip(t["shocked"], exp)
    ]
    ax.bar(x, exp, color=colors, alpha=0.85, yerr=err, capsize=3, ecolor="grey")
    for xi, s in zip(x, t["shocked"]):
        if s:
            ax.annotate(
                "shock",
                (xi, 0),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#34495E",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(list(t.index), rotation=45, ha="right")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("move (%)" if pct else "move")
    lo, hi = result.pnl_band
    unit = "%" if pct else ""
    ax.set_title(
        title
        or (
            f"Factor shock: portfolio {result.pnl * scale:.2f}{unit} "
            f"[{lo * scale:.2f}, {hi * scale:.2f}] at {result.confidence:.0%}"
        )
    )
    return fig, ax


def reverse_stress_plot(
    result: ReverseStressResult,
    ax=None,
    figsize=(8, 5),
    pct: bool = True,
    title: str | None = None,
):
    """Bars of the reverse-stress scenario moves, sorted, with z-scores."""
    if not isinstance(result, ReverseStressResult):
        raise TypeError("result must be a ReverseStressResult")
    fig, ax = _ax(ax, figsize)
    s = result.scenario.sort_values()
    scale = 100.0 if pct else 1.0
    y = np.arange(len(s))
    vals = s.to_numpy() * scale
    ax.barh(y, vals, color=[_NEG if v < 0 else _POS for v in vals], alpha=0.85)
    for yi, name, v in zip(y, s.index, vals):
        ax.annotate(
            f"{result.z_scores[name]:+.1f}σ",
            (v, yi),
            xytext=(4 if v >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=8,
        )
    _pad_x(ax, vals)
    ax.set_yticks(y)
    ax.set_yticklabels(list(s.index))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("move (%)" if pct else "move")
    ax.set_title(
        title
        or (
            f"Reverse stress: loss {result.loss * scale:.3g}{'%' if pct else ''} "
            f"at {result.distance:.2f}σ (p={_fmt_prob(result.probability)})"
        )
    )
    return fig, ax


def stress_dashboard(
    historical: HistoricalStressResult | None = None,
    shock: FactorShockResult | None = None,
    reverse: ReverseStressResult | None = None,
    figsize=(15, 10),
    pct: bool = True,
):
    """Grid of the available stress views (historical bars + heatmap, shock,
    reverse stress).  Returns ``(fig, axes_dict)``."""
    panels = []
    if historical is not None:
        panels += [
            ("scenarios", scenario_pnl_plot, historical),
            ("contributions", stress_contribution_heatmap, historical),
        ]
    if shock is not None:
        panels.append(("shock", shock_plot, shock))
    if reverse is not None:
        panels.append(("reverse", reverse_stress_plot, reverse))
    if not panels:
        raise ValueError("give at least one result to plot")
    ncols = 2 if len(panels) > 1 else 1
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    out = {}
    for (key, fn, res), ax in zip(panels, axes.ravel()):
        fn(res, ax=ax, pct=pct)
        out[key] = ax
    for ax in axes.ravel()[len(panels) :]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig, out
