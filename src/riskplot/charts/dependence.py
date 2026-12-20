"""Tail-dependence diagnostics: do two risks crash together more than correlation says?

A correlation coefficient summarises co-movement over the whole distribution.
Risk usually lives in the corners, in how often two assets, books or
counterparties suffer their worst days *together*. The Gaussian assumption
behind most correlation-based models says that joint extremes become rare
quickly in the tails: with a Gaussian copula the tail-dependence coefficient goes
to zero for any correlation below one. Real returns often keep dependence in the
tails ("correlations go to one in a crisis"). This module measures that gap.

* :func:`pseudo_observations` maps each margin to ranks in ``(0, 1)``, which
  is the empirical copula and does not depend on the marginal distributions.
* :func:`tail_dependence` returns the empirical lower and upper tail-dependence
  function ``lambda(q) = P(V <= q | U <= q)``, estimated as
  ``#{U <= q, V <= q} / (n q)``. Alongside it come the Gaussian-copula
  benchmark with the *same* Kendall's tau (``rho = sin(pi tau / 2)``,
  evaluated exactly through Plackett's identity), the independence level
  ``q``, the exceedance correlation of Longin and Solnik, and optional
  bootstrap intervals.
* :func:`tail_dependence_matrix` gives pairwise coefficients for many series
  at one ``q``, optionally as the excess over the Gaussian benchmark.
* Three plotters: :func:`copula_scatter` (rank scatter with the joint-tail
  corners shaded and counted), :func:`tail_dependence_plot` (``lambda(q)``
  curves against the Gaussian and independence benchmarks) and
  :func:`tail_dependence_heatmap`.

Inputs are returns or losses in any units. The ``"lower"`` tail is the
joint-small corner (joint crashes for returns). The ``"upper"`` tail is the
joint-large corner (joint large losses when the input is losses).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "pseudo_observations",
    "gaussian_tail_dependence",
    "tail_dependence",
    "tail_dependence_matrix",
    "copula_scatter",
    "tail_dependence_plot",
    "tail_dependence_heatmap",
]

_TAILS = ("lower", "upper")
_STD = NormalDist()


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _paired(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """Align two series, drop pairs with a missing value (with a warning)."""
    if isinstance(x, pd.Series) and isinstance(y, pd.Series):
        frame = pd.concat([x, y], axis=1, join="inner")
        a = frame.iloc[:, 0].to_numpy(dtype=float)
        b = frame.iloc[:, 1].to_numpy(dtype=float)
    else:
        a = np.asarray(x, dtype=float).ravel()
        b = np.asarray(y, dtype=float).ravel()
        if a.shape != b.shape:
            raise ValueError(
                f"x and y must have the same length, got {a.size} and {b.size}"
            )
    ok = np.isfinite(a) & np.isfinite(b)
    dropped = int((~ok).sum())
    if dropped:
        warnings.warn(
            f"dropped {dropped} pair(s) with a missing or infinite value",
            UserWarning,
            stacklevel=3,
        )
    a, b = a[ok], b[ok]
    if a.size < 10:
        raise ValueError(f"need at least 10 complete pairs, got {a.size}")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        raise ValueError("x and y must both vary (a constant series has no copula)")
    return a, b


def _check_quantiles(quantiles: Any) -> np.ndarray:
    q = np.atleast_1d(np.asarray(quantiles, dtype=float))
    if q.ndim != 1 or q.size == 0:
        raise ValueError("quantiles must be a non-empty 1-D sequence")
    if not np.all((q > 0) & (q <= 0.5)):
        raise ValueError("quantiles must lie in (0, 0.5]")
    return np.unique(q)


def _check_tail(tail: str) -> None:
    if tail not in _TAILS:
        raise ValueError(f"tail must be 'lower' or 'upper', got {tail!r}")


# --------------------------------------------------------------------------
# Core estimators
# --------------------------------------------------------------------------


def _ranks(a: np.ndarray) -> np.ndarray:
    """Average ranks scaled to (0, 1) as ``rank / (n + 1)``."""
    from scipy.stats import rankdata

    return rankdata(a, method="average") / (a.size + 1)


def pseudo_observations(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """Rank-transform two paired series into copula pseudo-observations.

    Parameters
    ----------
    x, y : array-like or pandas.Series
        Paired observations. Two Series are aligned on their index first.
        Pairs with a NaN or infinite value are dropped with a warning.

    Returns
    -------
    (u, v) : tuple of numpy.ndarray
        ``rank / (n + 1)`` for each margin (ties get the average rank).
    """
    a, b = _paired(x, y)
    return _ranks(a), _ranks(b)


def _kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import kendalltau

    tau = kendalltau(a, b).statistic
    return float(tau) if np.isfinite(tau) else 0.0


def gaussian_tail_dependence(rho: float, q: Any) -> np.ndarray:
    """Tail-dependence function of a Gaussian copula, ``P(V <= q | U <= q)``.

    Uses Plackett's identity ``dPhi2/drho = phi2(z, z; rho)``, so
    ``Phi2(z, z; rho) = Phi(z)^2 + integral_0^rho exp(-z^2/(1+r)) /
    (2 pi sqrt(1 - r^2)) dr`` with ``z = Phi^{-1}(q)``. This is deterministic
    and accurate to quadrature precision, unlike Monte-Carlo bivariate CDFs.
    By radial symmetry the upper tail has the same value.

    Parameters
    ----------
    rho : float
        Gaussian copula correlation in ``[-1, 1]``.
    q : float or array-like
        Tail probabilities in ``(0, 1)``.

    Returns
    -------
    numpy.ndarray
        ``Phi2(z, z; rho) / q`` for each ``q``.
    """
    from scipy.integrate import quad

    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must be in [-1, 1], got {rho!r}")
    qs = np.atleast_1d(np.asarray(q, dtype=float))
    out = np.empty_like(qs)
    for i, qi in enumerate(qs):
        if not 0.0 < qi < 1.0:
            raise ValueError("q must lie in (0, 1)")
        if rho >= 1.0:
            out[i] = 1.0
            continue
        if rho <= -1.0:
            out[i] = max(0.0, 2 * qi - 1) / qi
            continue
        z = _STD.inv_cdf(qi)
        integral, _ = quad(
            lambda r, z=z: math.exp(-(z * z) / (1.0 + r))
            / (2 * math.pi * math.sqrt(1 - r * r)),
            0.0,
            rho,
            limit=200,
        )
        out[i] = min(1.0, max(0.0, (qi * qi + integral) / qi))
    return out


def _lambda(
    u: np.ndarray, v: np.ndarray, q: np.ndarray, tail: str
) -> tuple[np.ndarray, np.ndarray]:
    """Empirical tail-dependence and joint counts for each q."""
    n = u.size
    if tail == "lower":
        joint = np.array([np.sum((u <= qi) & (v <= qi)) for qi in q])
    else:
        joint = np.array([np.sum((u > 1 - qi) & (v > 1 - qi)) for qi in q])
    return joint / (n * q), joint


def _exceedance_corr(a, b, u, v, qi, tail) -> float:
    mask = (u <= qi) & (v <= qi) if tail == "lower" else (u > 1 - qi) & (v > 1 - qi)
    if mask.sum() < 3:
        return float("nan")
    xa, xb = a[mask], b[mask]
    if np.ptp(xa) == 0 or np.ptp(xb) == 0:
        return float("nan")
    return float(np.corrcoef(xa, xb)[0, 1])


def tail_dependence(
    x: Any,
    y: Any,
    quantiles: Sequence[float] | float | None = None,
    *,
    tail: str = "both",
    n_bootstrap: int = 0,
    confidence: float = 0.9,
    seed: int | None = 0,
) -> pd.DataFrame:
    """Empirical tail-dependence function with Gaussian and independence benchmarks.

    Parameters
    ----------
    x, y : array-like or pandas.Series
        Paired observations (e.g. two return series). Two Series are aligned
        on their index first. Pairs with a missing value are dropped with a
        warning.
    quantiles : float or sequence of float, optional
        Tail probabilities ``q`` in ``(0, 0.5]``. Defaults to 1%–50% in
        steps of 1% for the first 10% and 2.5% after that.
    tail : {"both", "lower", "upper"}
        Which corner(s) to measure.
    n_bootstrap : int, default 0
        Pair-bootstrap resamples for percentile intervals on ``lambda`` (0 = off).
    confidence : float, default 0.9
        Coverage of the bootstrap interval.
    seed : int, optional
        Seed for the bootstrap.

    Returns
    -------
    pandas.DataFrame
        One row per ``(tail, q)`` with columns:

        - ``tail``, ``q``
        - ``lambda``: empirical ``P(V <= q | U <= q)`` (or the upper-tail analogue)
        - ``n_joint``: joint exceedances; ``n_expected_indep = n q^2``
        - ``gaussian``: the Gaussian-copula value with the same Kendall's tau
        - ``independence``: equal to ``q``
        - ``excess``: ``lambda - gaussian``
        - ``exceedance_corr``: Pearson correlation of the raw values inside
          the joint-tail corner
        - ``ci_low`` / ``ci_high``: bootstrap bounds when ``n_bootstrap > 0``

        ``df.attrs`` holds ``n``, ``kendall_tau`` and ``gaussian_rho``.

    Notes
    -----
    At small ``q`` the estimate rests on few joint exceedances (``n_joint``),
    so read the curve where ``n q`` is at least about 10.
    """
    a, b = _paired(x, y)
    if quantiles is None:
        quantiles = np.r_[np.arange(0.01, 0.10, 0.01), np.arange(0.10, 0.5001, 0.025)]
    q = _check_quantiles(quantiles)
    tails = _TAILS if tail == "both" else (tail,)
    if tail != "both":
        _check_tail(tail)
    if n_bootstrap < 0:
        raise ValueError("n_bootstrap must be >= 0")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")

    n = a.size
    u, v = _ranks(a), _ranks(b)
    tau = _kendall_tau(a, b)
    rho = math.sin(math.pi * tau / 2)
    gauss = gaussian_tail_dependence(rho, q)

    boot: dict[str, np.ndarray] = {}
    if n_bootstrap:
        rng = np.random.default_rng(seed)
        draws = {t: np.empty((n_bootstrap, q.size)) for t in tails}
        for r in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            ub, vb = _ranks(a[idx]), _ranks(b[idx])
            for t in tails:
                draws[t][r] = _lambda(ub, vb, q, t)[0]
        alpha = (1 - confidence) / 2
        for t in tails:
            boot[t] = np.quantile(draws[t], [alpha, 1 - alpha], axis=0)

    frames = []
    for t in tails:
        lam, joint = _lambda(u, v, q, t)
        frame = pd.DataFrame(
            {
                "tail": t,
                "q": q,
                "lambda": lam,
                "n_joint": joint.astype(int),
                "n_expected_indep": n * q * q,
                "gaussian": gauss,
                "independence": q,
                "excess": lam - gauss,
                "exceedance_corr": [_exceedance_corr(a, b, u, v, qi, t) for qi in q],
            }
        )
        if n_bootstrap:
            frame["ci_low"] = boot[t][0]
            frame["ci_high"] = boot[t][1]
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out.attrs.update({"n": int(n), "kendall_tau": tau, "gaussian_rho": rho})
    return out


def tail_dependence_matrix(
    data: pd.DataFrame,
    q: float = 0.05,
    *,
    tail: str = "lower",
    excess: bool = False,
    min_periods: int = 30,
) -> pd.DataFrame:
    """Pairwise empirical tail-dependence coefficients at one tail probability.

    Parameters
    ----------
    data : pandas.DataFrame
        One column per series (for example asset returns). Each pair uses its
        pairwise-complete rows.
    q : float, default 0.05
        Tail probability in ``(0, 0.5]``.
    tail : {"lower", "upper"}
        Which corner to measure.
    excess : bool, default False
        Return ``lambda - gaussian benchmark`` (positive = more joint extremes
        than a Gaussian copula with the same Kendall's tau) instead of ``lambda``.
    min_periods : int, default 30
        Pairs with fewer complete rows are NaN.

    Returns
    -------
    pandas.DataFrame
        Symmetric matrix. The diagonal is 1 (or 0 for ``excess``).
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame with one column per series")
    if data.columns.duplicated().any():
        raise ValueError("data has duplicate column names")
    if data.shape[1] < 2:
        raise ValueError("data needs at least two columns")
    _check_tail(tail)
    qq = _check_quantiles(q)
    if qq.size != 1:
        raise ValueError("q must be a single tail probability")
    qv = float(qq[0])
    cols = list(data.columns)
    values = data.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    out = np.full((len(cols), len(cols)), np.nan)
    for i in range(len(cols)):
        out[i, i] = 0.0 if excess else 1.0
        for j in range(i + 1, len(cols)):
            a, b = values[:, i], values[:, j]
            ok = np.isfinite(a) & np.isfinite(b)
            if (
                ok.sum() < max(min_periods, 10)
                or np.ptp(a[ok]) == 0
                or np.ptp(b[ok]) == 0
            ):
                continue
            u, v = _ranks(a[ok]), _ranks(b[ok])
            lam = float(_lambda(u, v, np.array([qv]), tail)[0][0])
            if excess:
                rho = math.sin(math.pi * _kendall_tau(a[ok], b[ok]) / 2)
                lam -= float(gaussian_tail_dependence(rho, qv)[0])
            out[i, j] = out[j, i] = lam
    return pd.DataFrame(out, index=cols, columns=cols)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _ensure_ax(ax: Any, figsize: tuple[float, float]):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _name(obj: Any, default: str) -> str:
    name = getattr(obj, "name", None)
    return str(name) if name is not None else default


def copula_scatter(
    x: Any,
    y: Any,
    q: float = 0.05,
    *,
    labels: tuple[str, str] | None = None,
    ax: Any = None,
    s: float = 8,
    alpha: float = 0.5,
):
    """Scatter of copula pseudo-observations with the joint-tail corners marked.

    Points are ranks in ``(0, 1)``, so the plot shows the dependence structure
    without the margins. The lower-left and upper-right ``q x q`` squares are
    shaded. Points inside them are highlighted and labelled with the empirical
    tail dependence and the Gaussian benchmark.

    Parameters
    ----------
    x, y : array-like or pandas.Series
        Paired observations.
    q : float, default 0.05
        Size of the corner squares (tail probability).
    labels : (str, str), optional
        Axis labels (default: Series names, else "x"/"y").
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    s, alpha : float
        Marker size and transparency for ordinary points.

    Returns
    -------
    matplotlib.axes.Axes
        ``ax.tail_dependence`` holds the :func:`tail_dependence` frame at ``q``.
    """
    from matplotlib.patches import Rectangle

    a, b = _paired(x, y)
    u, v = _ranks(a), _ranks(b)
    stats = tail_dependence(a, b, [q])
    qv = float(stats["q"].iat[0])

    ax = _ensure_ax(ax, (5.5, 5.5))
    corner = (u <= qv) & (v <= qv) | (u > 1 - qv) & (v > 1 - qv)
    ax.scatter(u[~corner], v[~corner], s=s, alpha=alpha, color="0.55", lw=0)
    ax.scatter(u[corner], v[corner], s=s * 2.2, color="#c0392b", lw=0, zorder=3)
    for x0, y0 in ((0.0, 0.0), (1 - qv, 1 - qv)):
        ax.add_patch(
            Rectangle(
                (x0, y0), qv, qv, facecolor="#c0392b", alpha=0.12, edgecolor="#c0392b"
            )
        )
    for t, (tx, ty, ha, va) in {
        "lower": (qv + 0.01, 0.01, "left", "bottom"),
        "upper": (1 - qv - 0.01, 0.99, "right", "top"),
    }.items():
        row = stats[stats["tail"] == t].iloc[0]
        ax.text(
            tx,
            ty,
            f"{t}: {int(row['n_joint'])} joint (indep. ≈ {row['n_expected_indep']:.1f})\n"
            f"λ={row['lambda']:.2f} vs Gaussian {row['gaussian']:.2f}",
            ha=ha,
            va=va,
            fontsize=8,
            color="#7b241c",
        )
    lx, ly = labels if labels is not None else (_name(x, "x"), _name(y, "y"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{lx} (rank)")
    ax.set_ylabel(f"{ly} (rank)")
    ax.set_title(f"Empirical copula (Kendall τ = {stats.attrs['kendall_tau']:.2f})")
    ax.tail_dependence = stats
    return ax


def tail_dependence_plot(
    x: Any,
    y: Any,
    quantiles: Sequence[float] | None = None,
    *,
    tail: str = "both",
    n_bootstrap: int = 200,
    confidence: float = 0.9,
    seed: int | None = 0,
    ax: Any = None,
):
    """Plot ``lambda(q)`` against the Gaussian-copula and independence benchmarks.

    A curve that stays above the dashed Gaussian line as ``q`` shrinks means the
    pair has more joint extremes than a correlation-matched Gaussian model
    allows. That is the risk correlation-based VaR and stress models miss.

    Parameters
    ----------
    x, y : array-like or pandas.Series
        Paired observations.
    quantiles : sequence of float, optional
        Tail probabilities (see :func:`tail_dependence`).
    tail : {"both", "lower", "upper"}
        Which corner(s) to draw.
    n_bootstrap : int, default 200
        Bootstrap resamples for the shaded band (0 = no band).
    confidence : float, default 0.9
        Band coverage.
    seed : int, optional
        Bootstrap seed.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
        ``ax.tail_dependence`` holds the :func:`tail_dependence` frame.
    """
    stats = tail_dependence(
        x,
        y,
        quantiles,
        tail=tail,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )
    ax = _ensure_ax(ax, (7.0, 4.5))
    colors = {"lower": "#c0392b", "upper": "#2471a3"}
    for t, frame in stats.groupby("tail", sort=False):
        ax.plot(
            frame["q"],
            frame["lambda"],
            marker="o",
            ms=3,
            lw=2,
            color=colors[t],
            label=f"{t} tail (empirical)",
        )
        if "ci_low" in frame:
            ax.fill_between(
                frame["q"],
                frame["ci_low"],
                frame["ci_high"],
                color=colors[t],
                alpha=0.15,
                lw=0,
            )
    first = stats[stats["tail"] == stats["tail"].iat[0]]
    ax.plot(
        first["q"],
        first["gaussian"],
        ls="--",
        color="0.25",
        lw=1.5,
        label=f"Gaussian copula (ρ={stats.attrs['gaussian_rho']:.2f})",
    )
    ax.plot(
        first["q"],
        first["independence"],
        ls=":",
        color="0.55",
        lw=1.5,
        label="independence",
    )
    ax.set_xlabel("Tail probability q")
    ax.set_ylabel("λ(q) = P(both in tail | one in tail)")
    ax.set_xlim(0, float(stats["q"].max()))
    ax.set_ylim(0, 1)
    ax.set_title(f"Tail dependence (n={stats.attrs['n']})")
    ax.legend(loc="best", frameon=False, fontsize=8)
    ax.tail_dependence = stats
    return ax


def tail_dependence_heatmap(
    data: pd.DataFrame,
    q: float = 0.05,
    *,
    tail: str = "lower",
    excess: bool = False,
    annotate: bool = True,
    min_periods: int = 30,
    ax: Any = None,
    cmap: str | None = None,
):
    """Heatmap of pairwise tail dependence (or its excess over Gaussian).

    Parameters
    ----------
    data : pandas.DataFrame
        One column per series.
    q : float, default 0.05
        Tail probability.
    tail : {"lower", "upper"}
        Which corner.
    excess : bool, default False
        Plot ``lambda - gaussian`` on a diverging, zero-centred scale.
    annotate : bool, default True
        Write values in cells (skipped above 15 series).
    min_periods : int, default 30
        Minimum pairwise-complete rows.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    cmap : str, optional
        Colormap (default ``"Reds"``, or ``"RdBu_r"`` for ``excess``).

    Returns
    -------
    matplotlib.axes.Axes
        ``ax.tail_dependence`` holds the matrix.
    """
    matrix = tail_dependence_matrix(
        data, q, tail=tail, excess=excess, min_periods=min_periods
    )
    k = matrix.shape[0]
    ax = _ensure_ax(ax, (1.0 + 0.6 * k, 0.8 + 0.5 * k))
    values = matrix.to_numpy()
    if excess:
        finite = np.abs(values[np.isfinite(values)])
        lim = float(finite.max()) if finite.size and finite.max() > 0 else 0.1
        vmin, vmax, cmap = -lim, lim, cmap or "RdBu_r"
    else:
        vmin, vmax, cmap = 0.0, 1.0, cmap or "Reds"
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels([str(c) for c in matrix.columns], rotation=45, ha="right")
    ax.set_yticklabels([str(c) for c in matrix.index])
    if annotate and k <= 15:
        for i in range(k):
            for j in range(k):
                val = values[i, j]
                if i == j or not np.isfinite(val):
                    continue
                shade = (
                    abs(val - vmin) / (vmax - vmin) if not excess else abs(val) / vmax
                )
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if shade > 0.6 else "black",
                )
    label = "λ − Gaussian λ" if excess else "λ"
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label=label)
    ax.set_title(
        f"{tail.capitalize()} tail dependence at q={q:g}"
        + (" (excess)" if excess else "")
    )
    ax.tail_dependence = matrix
    return ax
