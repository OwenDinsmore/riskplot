"""Drawdown risk analytics and charts.

A drawdown is the loss from the running peak of a wealth curve.  Volatility
says how bumpy the path is; drawdowns say how deep the hole gets, how long it
takes to climb out, and how likely a given loss limit is to be hit.

Conventions
-----------
Inputs are periodic **simple returns** (``0.01`` = +1%) unless
``kind="prices"`` is passed, in which case the series is a price / NAV / wealth
level.  Drawdowns are reported as **positive fractions** of the running peak
(``0.25`` = 25% below the high-water mark).  Wealth starts at 1 *before* the
first return, so a loss on day one is already a drawdown.

Measures (Chekhlov, Uryasev & Zabarankin 2005; Martin & McCann 1989)::

    D_t        = 1 - W_t / max_{s <= t} W_s
    MDD        = max_t D_t
    Ulcer      = sqrt(mean(D_t ** 2))
    Pain       = mean(D_t)
    DaR_a      = a-quantile of D_t
    CDaR_a     = mean of the worst (1 - a) share of D_t   (tail mean, interpolated)

Main entry points
-----------------
- :func:`drawdown_series` - wealth, high-water mark, drawdown and time
  underwater per period.
- :func:`drawdown_episodes` - one row per peak-to-recovery episode: depth,
  peak/trough/recovery dates, time to trough and to recovery.
- :func:`drawdown_stats` - MDD, Ulcer and Pain indices, DaR/CDaR, share of
  time underwater, longest drawdown, current drawdown (one column per series).
- :func:`simulate_drawdowns` - stationary (block) bootstrap or Gaussian
  simulation of future paths: max-drawdown and longest-underwater
  distributions, probability of breaching a loss limit, and where the
  observed drawdown sits among same-length simulated histories.
- Plots: :func:`underwater_plot`, :func:`drawdown_episodes_plot`,
  :func:`max_drawdown_distribution_plot`, :func:`drawdown_dashboard`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "DrawdownSimulation",
    "drawdown_dashboard",
    "drawdown_episodes",
    "drawdown_episodes_plot",
    "drawdown_series",
    "drawdown_stats",
    "max_drawdown_distribution_plot",
    "simulate_drawdowns",
    "underwater_plot",
]

_TOL = 1e-12
_PALETTE = ["#1f4e79", "#c0392b", "#27ae60", "#8e44ad", "#e67e22", "#16a085"]


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _check_kind(kind: str) -> str:
    if kind not in ("returns", "prices"):
        raise ValueError(f"kind must be 'returns' or 'prices', got {kind!r}")
    return kind


def _as_series(data, kind: str = "returns", name: str | None = None) -> pd.Series:
    """Single series of returns (NaNs dropped); prices are converted."""
    _check_kind(kind)
    if isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError(
                "pass a single series here; use drawdown_stats for a frame"
            )
        data = data.iloc[:, 0]
    if isinstance(data, pd.Series):
        s = data.astype(float)
    else:
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"expected a 1-D series, got shape {arr.shape}")
        s = pd.Series(arr)
    if name is not None:
        s = s.rename(name)
    s = s[np.isfinite(s.to_numpy())]
    if kind == "prices":
        if (s <= 0).any():
            raise ValueError("prices must be strictly positive")
        if s.size < 2:
            raise ValueError("need at least 2 prices")
        r = s.pct_change().iloc[1:]
        # a price series already includes its starting level: keep the first
        # date as the "time 0" peak by prepending it with a zero return.
        r = pd.concat([pd.Series([0.0], index=s.index[:1]), r])
        r.name = s.name
        return r
    if s.size < 1:
        raise ValueError("need at least 1 finite return")
    if (s <= -1).any():
        raise ValueError("returns of -100% or worse wipe out wealth; check units")
    return s


def _as_frame(data, kind: str = "returns") -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, pd.Series):
        return data.to_frame(data.name if data.name is not None else "series")
    arr = np.asarray(data, dtype=float)
    if arr.ndim == 1:
        return pd.DataFrame({"series": arr})
    if arr.ndim == 2:
        return pd.DataFrame(arr, columns=[f"series_{i}" for i in range(arr.shape[1])])
    raise ValueError(f"expected 1-D or 2-D data, got shape {arr.shape}")


def _check_prob(name: str, p: float) -> float:
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must lie in (0, 1), got {p}")
    return p


def _path_drawdowns(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drawdown and periods-since-peak for each row of a 2-D return array.

    Wealth starts at 1 before the first column, so column 0 is measured
    against the starting peak.
    """
    r = np.atleast_2d(returns)
    n_paths, n = r.shape
    wealth = np.cumprod(1.0 + r, axis=1)
    peak = np.maximum.accumulate(np.maximum(wealth, 1.0), axis=1)
    dd = 1.0 - wealth / peak
    at_peak = dd <= _TOL
    t = np.arange(1, n + 1)
    last_peak = np.maximum.accumulate(np.where(at_peak, t, 0), axis=1)
    since_peak = t - last_peak
    return np.where(at_peak, 0.0, dd), since_peak


def _tail_mean(x: np.ndarray, alpha: float) -> float:
    """Mean of the worst ``1 - alpha`` share of ``x`` (CVaR-style, interpolated).

    Uses the Rockafellar-Uryasev representation
    ``q + E[(x - q)+] / (1 - alpha)`` with ``q`` the alpha-quantile, which is
    exact for the empirical distribution and continuous in ``alpha``.
    """
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    # empirical (lower) alpha-quantile: smallest x with F(x) >= alpha
    k = int(np.ceil(alpha * n)) - 1
    q = x[min(max(k, 0), n - 1)]
    return float(q + np.mean(np.maximum(x - q, 0.0)) / (1.0 - alpha))


# ---------------------------------------------------------------------------
# analytics
# ---------------------------------------------------------------------------


def drawdown_series(data, kind: str = "returns") -> pd.DataFrame:
    """Per-period wealth, high-water mark, drawdown and periods underwater.

    Parameters
    ----------
    data : Series / array of returns (or prices with ``kind="prices"``).

    Returns
    -------
    DataFrame indexed like the input with columns ``wealth`` (growth of 1),
    ``peak`` (running high-water mark, starting at 1), ``drawdown`` (positive
    fraction below the peak) and ``underwater`` (periods since the last peak,
    0 at a new high).
    """
    r = _as_series(data, kind)
    dd, since = _path_drawdowns(r.to_numpy()[None, :])
    wealth = np.cumprod(1.0 + r.to_numpy())
    return pd.DataFrame(
        {
            "wealth": wealth,
            "peak": np.maximum.accumulate(np.maximum(wealth, 1.0)),
            "drawdown": dd[0],
            "underwater": since[0],
        },
        index=r.index,
    )


def drawdown_episodes(
    data,
    kind: str = "returns",
    top_n: int | None = None,
    min_depth: float = 0.0,
) -> pd.DataFrame:
    """One row per drawdown episode, deepest first.

    An episode starts at the last high-water mark before wealth dips, reaches
    its trough, and ends at the first period wealth gets back to that peak
    (``recovery``).  An episode still open at the end of the data has
    ``recovered=False`` and a missing ``recovery``.

    Columns: ``peak``, ``trough``, ``recovery`` (index labels; ``peak`` is
    missing - ``None``, or ``NaT`` for a datetime index - when the episode
    starts from the initial wealth before the first observation), ``depth``, ``to_trough`` and ``to_recovery`` (periods from
    peak), ``recovery_time`` (periods trough -> recovery), ``recovered``.
    """
    r = _as_series(data, kind)
    if min_depth < 0:
        raise ValueError("min_depth must be >= 0")
    dd = drawdown_series(r)["drawdown"].to_numpy()
    idx = r.index
    n = dd.size
    rows = []
    t = 0
    while t < n:
        if dd[t] <= 0:
            t += 1
            continue
        start = t  # first period underwater; peak is the period before
        end = start
        while end < n and dd[end] > 0:
            end += 1
        seg = dd[start:end]
        trough = start + int(np.argmax(seg))
        recovered = end < n
        peak_pos = start - 1
        rows.append(
            {
                "peak": idx[peak_pos] if peak_pos >= 0 else None,
                "trough": idx[trough],
                "recovery": idx[end] if recovered else None,
                "depth": float(seg.max()),
                "to_trough": trough - peak_pos,
                "to_recovery": (end - peak_pos) if recovered else np.nan,
                "recovery_time": (end - trough) if recovered else np.nan,
                "recovered": recovered,
            }
        )
        t = end
    cols = [
        "peak",
        "trough",
        "recovery",
        "depth",
        "to_trough",
        "to_recovery",
        "recovery_time",
        "recovered",
    ]
    out = pd.DataFrame(rows, columns=cols)
    for c in ("peak", "trough", "recovery"):
        # keep index labels as-is (no int -> float upcast around missing ones)
        out[c] = pd.Series([row[c] for row in rows], dtype=object)
    out = out[out["depth"] >= min_depth]
    out = out.sort_values("depth", ascending=False, kind="mergesort")
    if top_n is not None:
        out = out.head(int(top_n))
    if isinstance(idx, pd.DatetimeIndex):
        for c in ("peak", "trough", "recovery"):
            out[c] = pd.to_datetime(out[c])
    return out.reset_index(drop=True)


def _stats_one(r: pd.Series, alpha: float) -> dict:
    ds = drawdown_series(r)
    dd = ds["drawdown"].to_numpy()
    ep = drawdown_episodes(r)
    longest = float(ep["to_recovery"].max()) if ep["recovered"].any() else 0.0
    if len(ep) and not ep["recovered"].all():
        # an open episode has lasted from its peak to the last period
        longest = max(longest, float(ds["underwater"].iloc[-1]))
    return {
        "max_drawdown": float(dd.max()),
        "ulcer_index": float(np.sqrt(np.mean(dd**2))),
        "pain_index": float(dd.mean()),
        f"dar_{alpha:g}": float(np.quantile(dd, alpha, method="inverted_cdf")),
        f"cdar_{alpha:g}": _tail_mean(dd, alpha),
        "time_underwater": float(np.mean(dd > 0)),
        "n_episodes": int(len(ep)),
        "avg_episode_depth": float(ep["depth"].mean()) if len(ep) else 0.0,
        "longest_drawdown": longest,
        "longest_recovery": (
            float(ep["recovery_time"].max()) if ep["recovered"].any() else np.nan
        ),
        "current_drawdown": float(dd[-1]),
        "current_underwater": int(ds["underwater"].iloc[-1]),
    }


def drawdown_stats(data, kind: str = "returns", alpha: float = 0.95) -> pd.DataFrame:
    """Drawdown scorecard, one column per series.

    Rows: ``max_drawdown``, ``ulcer_index``, ``pain_index``, ``dar_<alpha>``,
    ``cdar_<alpha>`` (Conditional Drawdown-at-Risk: mean of the worst
    ``1 - alpha`` share of per-period drawdowns), ``time_underwater`` (share
    of periods below the peak), ``n_episodes``, ``avg_episode_depth``,
    ``longest_drawdown`` (periods peak -> recovery, or peak -> end for an
    open episode), ``longest_recovery`` (periods trough -> recovery),
    ``current_drawdown`` and ``current_underwater`` (periods since the last
    peak).
    """
    alpha = _check_prob("alpha", alpha)
    frame = _as_frame(data, kind)
    out = {}
    for col in frame.columns:
        out[col] = _stats_one(_as_series(frame[col], kind), alpha)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------


def _stationary_bootstrap_idx(
    n: int, horizon: int, n_sims: int, block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (geometric block lengths)."""
    new = rng.random((n_sims, horizon)) < 1.0 / block
    new[:, 0] = True
    starts = rng.integers(0, n, size=(n_sims, horizon))
    t = np.arange(horizon)
    last_new = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    origin = np.take_along_axis(starts, last_new, axis=1)
    return (origin + (t - last_new)) % n


@dataclass
class DrawdownSimulation:
    """Simulated drawdown distribution over a horizon.

    Attributes
    ----------
    max_drawdown : array of simulated maximum drawdowns (one per path).
    longest_underwater : array of the longest run of periods below the peak.
    final_drawdown : array of the drawdown at the horizon end.
    final_return : array of the cumulative return over the horizon.
    observed_max_drawdown : the history's own MDD (if same-length paths were
        simulated, see ``observed_percentile``).
    """

    max_drawdown: np.ndarray
    longest_underwater: np.ndarray
    final_drawdown: np.ndarray
    final_return: np.ndarray
    horizon: int
    method: str
    block: float | None
    observed_max_drawdown: float
    observed_longest_underwater: int
    n_obs: int
    _hist_mdd: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_sims(self) -> int:
        return int(self.max_drawdown.size)

    def prob_exceeds(self, limit: float) -> float:
        """P(max drawdown over the horizon > ``limit``)."""
        return float(np.mean(self.max_drawdown > float(limit)))

    def prob_exceeds_ci(self, limit: float, level: float = 0.95) -> tuple[float, float]:
        """Wilson interval for :meth:`prob_exceeds` (Monte Carlo error only)."""
        k = int(np.sum(self.max_drawdown > float(limit)))
        n = self.n_sims
        z = stats.norm.ppf(0.5 + level / 2)
        p = k / n
        den = 1 + z**2 / n
        mid = (p + z**2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
        return float(max(mid - half, 0.0)), float(min(mid + half, 1.0))

    def quantile(self, q) -> np.ndarray | float:
        """Quantile(s) of the simulated maximum drawdown."""
        out = np.quantile(self.max_drawdown, q)
        return float(out) if np.ndim(out) == 0 else out

    def limit_for_probability(self, p: float) -> float:
        """Drawdown limit breached with probability ``p`` (the 1-p quantile)."""
        return self.quantile(1.0 - _check_prob("p", p))

    @property
    def observed_percentile(self) -> float:
        """Share of same-length simulated histories with a smaller MDD.

        Near 1 means the realised drawdown is deeper than resampled returns
        explain (e.g. volatility clustering or regime shifts when
        ``method="iid"``).  NaN when no same-length histories were simulated.
        """
        if self._hist_mdd is None:
            return float("nan")
        h = self._hist_mdd
        obs = self.observed_max_drawdown
        return float((np.sum(h < obs) + 0.5 * np.sum(h == obs)) / h.size)

    def summary(self, limits=(0.1, 0.2, 0.3)) -> pd.Series:
        out = {
            "horizon": self.horizon,
            "n_sims": self.n_sims,
            "mean_max_drawdown": float(self.max_drawdown.mean()),
            "median_max_drawdown": self.quantile(0.5),
            "p95_max_drawdown": self.quantile(0.95),
            "p99_max_drawdown": self.quantile(0.99),
            "median_longest_underwater": float(np.median(self.longest_underwater)),
            "prob_underwater_at_end": float(np.mean(self.final_drawdown > 0)),
            "observed_max_drawdown": self.observed_max_drawdown,
            "observed_percentile": self.observed_percentile,
        }
        for lim in limits:
            out[f"prob_mdd_gt_{lim:g}"] = self.prob_exceeds(lim)
        return pd.Series(out)


def _simulate_paths(
    r: np.ndarray,
    horizon: int,
    n_sims: int,
    method: str,
    block: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    n = r.size
    if method == "normal":
        mu, sd = r.mean(), r.std(ddof=1)
        # match the mean and variance of simple returns via log-normal growth
        m2 = np.log1p(mu) - 0.5 * np.log1p(sd**2 / (1 + mu) ** 2)
        s2 = np.sqrt(np.log1p(sd**2 / (1 + mu) ** 2))
        return np.expm1(rng.normal(m2, s2, size=(n_sims, horizon)))
    if method == "iid":
        return r[rng.integers(0, n, size=(n_sims, horizon))]
    # stationary block bootstrap
    return r[_stationary_bootstrap_idx(n, horizon, n_sims, block, rng)]


def simulate_drawdowns(
    data,
    kind: str = "returns",
    horizon: int | None = None,
    n_sims: int = 5000,
    method: str = "block",
    block: float | None = None,
    compare_history: bool = True,
    seed=None,
) -> DrawdownSimulation:
    """Simulate future (or alternative) paths and their drawdowns.

    Parameters
    ----------
    horizon : periods per simulated path (default: the history's length).
    method : ``"block"`` (stationary bootstrap, keeps volatility clustering
        and autocorrelation), ``"iid"`` (bootstrap, independent periods) or
        ``"normal"`` (log-normal growth matching the sample mean/variance).
    block : mean block length for ``"block"`` (default ``n ** (1/3)``,
        at least 2).
    compare_history : also simulate paths as long as the history to place
        the realised MDD in its simulated distribution (``observed_percentile``).
        Reuses the main simulation when ``horizon`` equals the history length.
    seed : seed / Generator for reproducibility.
    """
    _check_kind(kind)
    if method not in ("block", "iid", "normal"):
        raise ValueError(f"method must be 'block', 'iid' or 'normal', got {method!r}")
    r = _as_series(data, kind)
    if kind == "prices":
        r = r.iloc[1:]
    x = r.to_numpy()
    n = x.size
    if n < 10:
        raise ValueError(f"need at least 10 returns to simulate, got {n}")
    horizon = n if horizon is None else int(horizon)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    n_sims = int(n_sims)
    if n_sims < 100:
        raise ValueError("n_sims must be >= 100")
    if method == "block":
        block = max(2.0, n ** (1 / 3)) if block is None else float(block)
        if block < 1:
            raise ValueError("block must be >= 1")
    else:
        block = None
    rng = np.random.default_rng(seed)

    def run(h):
        paths = _simulate_paths(x, h, n_sims, method, block, rng)
        dd, since = _path_drawdowns(paths)
        return paths, dd, since

    paths, dd, since = run(horizon)
    obs_dd, obs_since = _path_drawdowns(x[None, :])
    hist = None
    if compare_history:
        hist = dd.max(axis=1) if horizon == n else run(n)[1].max(axis=1)
    return DrawdownSimulation(
        max_drawdown=dd.max(axis=1),
        longest_underwater=since.max(axis=1),
        final_drawdown=dd[:, -1],
        final_return=np.prod(1.0 + paths, axis=1) - 1.0,
        horizon=horizon,
        method=method,
        block=block,
        observed_max_drawdown=float(obs_dd.max()),
        observed_longest_underwater=int(obs_since.max()),
        n_obs=n,
        _hist_mdd=hist,
    )


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def underwater_plot(
    data,
    kind: str = "returns",
    top_n: int = 3,
    show_wealth: bool = True,
    ax=None,
    figsize: tuple[float, float] = (10, 5),
    title: str = "Drawdowns",
):
    """Underwater chart: drawdown below the high-water mark over time.

    The ``top_n`` deepest episodes are shaded from peak to recovery (or to the
    end of the data when unrecovered) and their troughs annotated.  With
    ``show_wealth`` (and no ``ax``) a wealth panel with the high-water mark is
    drawn above.  Returns ``(fig, axes)`` where ``axes`` is the underwater
    axis, or a ``(wealth_ax, underwater_ax)`` tuple with ``show_wealth``.
    """
    r = _as_series(data, kind)
    ds = drawdown_series(r)
    ep = drawdown_episodes(r, top_n=top_n) if top_n else drawdown_episodes(r).head(0)
    if show_wealth and ax is None:
        fig, (ax_w, ax_d) = plt.subplots(
            2, 1, figsize=figsize, sharex=True, gridspec_kw={"height_ratios": [2, 1]}
        )
    else:
        fig, ax_d = _get_ax(ax, figsize)
        ax_w = None
    x = ds.index
    if ax_w is not None:
        ax_w.plot(x, ds["wealth"], color=_PALETTE[0], lw=1.2, label="wealth")
        ax_w.plot(x, ds["peak"], color="0.5", lw=0.8, ls="--", label="high-water mark")
        ax_w.set_ylabel("growth of 1")
        ax_w.legend(loc="best")
        ax_w.grid(alpha=0.3)
        ax_w.set_title(title)
    else:
        ax_d.set_title(title)
    ax_d.fill_between(x, -ds["drawdown"], 0, color=_PALETTE[1], alpha=0.35, lw=0)
    ax_d.plot(x, -ds["drawdown"], color=_PALETTE[1], lw=0.8)
    for i, row in ep.iterrows():
        lo = (
            row["peak"]
            if row["peak"] is not None and not pd.isna(row["peak"])
            else x[0]
        )
        hi = row["recovery"] if row["recovered"] else x[-1]
        for a in (ax_d, ax_w):
            if a is not None:
                a.axvspan(lo, hi, color=_PALETTE[1], alpha=0.08, lw=0)
        ax_d.annotate(
            f"#{i + 1} -{row['depth']:.1%}",
            (row["trough"], -row["depth"]),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax_d.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax_d.set_ylabel("drawdown")
    ax_d.grid(alpha=0.3)
    lo = float(ds["drawdown"].max())
    ax_d.set_ylim(-(lo * 1.25 + 1e-9), max(lo * 0.05, 1e-9))
    return fig, ((ax_w, ax_d) if ax_w is not None else ax_d)


def drawdown_episodes_plot(
    data,
    kind: str = "returns",
    top_n: int = 10,
    ax=None,
    figsize: tuple[float, float] = (9, 4.5),
    title: str = "Deepest drawdowns",
):
    """Horizontal bars of the ``top_n`` deepest episodes, labelled by duration.

    Bar length is depth; the label shows periods to trough / to recovery
    ("open" for an unrecovered episode, hatched).
    """
    ep = drawdown_episodes(data, kind=kind, top_n=top_n)
    fig, ax = _get_ax(ax, figsize)
    if ep.empty:
        ax.text(
            0.5, 0.5, "no drawdowns", ha="center", va="center", transform=ax.transAxes
        )
        ax.set_title(title)
        return fig, ax
    y = np.arange(len(ep))[::-1]
    colors = [_PALETTE[1] if rec else _PALETTE[4] for rec in ep["recovered"]]
    bars = ax.barh(y, ep["depth"], color=colors, alpha=0.8)
    for b, rec in zip(bars, ep["recovered"], strict=True):
        if not rec:
            b.set_hatch("//")
    labels = []
    for _, row in ep.iterrows():
        start = (
            row["peak"]
            if row["peak"] is not None and not pd.isna(row["peak"])
            else "start"
        )
        if isinstance(start, pd.Timestamp):
            start = start.date()
        labels.append(str(start))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    for yi, (_, row) in zip(y, ep.iterrows(), strict=True):
        rec = (
            f"{int(row['to_recovery'])} to recover"
            if row["recovered"]
            else "not recovered"
        )
        ax.text(
            row["depth"],
            yi,
            f"  {row['depth']:.1%}  ({int(row['to_trough'])} to trough, {rec})",
            va="center",
            fontsize=8,
        )
    ax.set_xlim(0, ep["depth"].max() * 1.9)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("depth")
    ax.set_ylabel("episode peak")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="x")
    return fig, ax


def max_drawdown_distribution_plot(
    sim: DrawdownSimulation,
    limit: float | None = None,
    bins: int = 50,
    ax=None,
    figsize: tuple[float, float] = (8, 4.5),
    title: str | None = None,
):
    """Histogram of simulated max drawdowns with quantiles and a loss limit.

    Marks the median and 95th percentile, the realised MDD (when the horizon
    equals the history length) and, if ``limit`` is given, shades the
    breach region with its probability.
    """
    fig, ax = _get_ax(ax, figsize)
    m = sim.max_drawdown
    ax.hist(m, bins=bins, color=_PALETTE[0], alpha=0.6, density=True)
    for q, ls in ((0.5, "-"), (0.95, "--")):
        v = sim.quantile(q)
        ax.axvline(v, color=_PALETTE[0], ls=ls, lw=1, label=f"p{int(q * 100)} {v:.1%}")
    if sim.horizon == sim.n_obs:
        ax.axvline(
            sim.observed_max_drawdown,
            color="k",
            lw=1.2,
            label=f"realised {sim.observed_max_drawdown:.1%}",
        )
    if limit is not None:
        p = sim.prob_exceeds(limit)
        ax.axvspan(limit, max(m.max(), limit) * 1.02, color=_PALETTE[1], alpha=0.12)
        ax.axvline(
            limit, color=_PALETTE[1], lw=1.2, label=f"limit {limit:.0%}: P={p:.1%}"
        )
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_xlabel("maximum drawdown")
    ax.set_ylabel("density")
    ax.set_title(title or f"Max drawdown over {sim.horizon} periods ({sim.method})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    return fig, ax


def drawdown_dashboard(
    data,
    kind: str = "returns",
    horizon: int | None = None,
    limit: float | None = None,
    n_sims: int = 5000,
    method: str = "block",
    seed=None,
    figsize: tuple[float, float] = (13, 8),
):
    """Underwater chart, deepest episodes and simulated MDD distribution.

    Returns ``(fig, sim)``.
    """
    r = _as_series(data, kind)
    sim = simulate_drawdowns(
        r, horizon=horizon, n_sims=n_sims, method=method, seed=seed
    )
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax_u = fig.add_subplot(gs[0, :])
    underwater_plot(r, ax=ax_u, show_wealth=False)
    drawdown_episodes_plot(r, ax=fig.add_subplot(gs[1, 0]), top_n=6)
    max_drawdown_distribution_plot(sim, limit=limit, ax=fig.add_subplot(gs[1, 1]))
    fig.tight_layout()
    return fig, sim
