"""Actuarial loss reserving from claims development triangles.

How much will the claims already incurred still cost, and how uncertain is
that number?  This module takes a run-off triangle (accident/origin periods
down the rows, development periods across the columns) and estimates the
outstanding reserve with the chain ladder, puts Mack (1993) standard errors
on it per origin period and in total, simulates a full predictive
distribution with the England-Verrall over-dispersed Poisson (ODP) bootstrap,
offers the Bornhuetter-Ferguson alternative for immature years, and checks
the chain-ladder assumptions (Mack's development-factor correlation and
calendar-year effect tests, standardised residuals, actual vs expected).

Conventions
-----------
A triangle is a square ``pandas.DataFrame`` of *cumulative* amounts (paid or
incurred) with origin periods as the index and development periods
``1..n`` (or any labels) as columns; cells after the latest diagonal are NaN.
Use :func:`triangle_from_long` to build one from a long claims table and
:func:`to_cumulative` / :func:`to_incremental` to convert.  Origin period
``i`` (0-based) has ``n - i`` observed development periods.

Chain ladder
------------
Volume-weighted age-to-age factors ``f_j = sum_i C[i, j+1] / sum_i C[i, j]``
over the origins with both cells observed; ultimate
``U_i = C[i, latest] * prod_{k >= latest} f_k * tail``.  ``tail`` is ``1``,
a user factor, or ``"exponential"`` (log-linear fit of ``f_j - 1`` on ``j``
extrapolated until the factor is negligible).

Mack standard errors
--------------------
Mack's distribution-free model ``E[C_{i,j+1} | C_ij] = f_j C_ij``,
``Var = sigma_j^2 C_ij``.  ``sigma_j^2`` is estimated from the weighted
squared deviations of the individual factors; the last one (a single
observation) by Mack's extrapolation
``min(s_{n-2}^4 / s_{n-3}^2, s_{n-3}^2, s_{n-2}^2)``.  Prediction errors per
origin period and for the total (with the covariance term) follow Mack
(1993), eqs. (7) and (9); a tail factor scales reserves but its own
uncertainty is not included in the standard errors.

ODP bootstrap
-------------
England & Verrall (1999, 2002): fitted incrementals from back-projecting the
latest diagonal with the chain-ladder factors (the ODP GLM and chain ladder
give identical reserves), adjusted Pearson residuals
``r * sqrt(N / (N - p))``, scale ``phi = sum r^2 / (N - p)`` with
``p = 2n - 1``; each replicate resamples residuals, re-fits the chain ladder
to the pseudo triangle and adds process variance by drawing each future
incremental from a gamma with mean ``m`` and variance ``phi * m``.

Bornhuetter-Ferguson
--------------------
``R_i = prior_ultimate_i * (1 - 1 / CDF_i)``, where the prior is an expected
loss ratio times premium (or any a-priori ultimate).  With the chain-ladder
ultimate as prior it reproduces the chain ladder exactly; it is far more
stable for the latest (immature) origins.

Plots
-----
:func:`triangle_heatmap`, :func:`development_plot`,
:func:`reserve_distribution_plot`, :func:`residual_plot`,
:func:`reserve_summary_plot` and the 2x2 :func:`reserving_dashboard`.  All
return ``(fig, ax)`` (``(fig, axes)`` for the multi-panel ones).

References
----------
Mack, T. (1993). Distribution-free calculation of the standard error of
chain ladder reserve estimates. ASTIN Bulletin 23(2).
Mack, T. (1994). Measuring the variability of chain ladder reserve
estimates. CAS Forum.
England, P. & Verrall, R. (2002). Stochastic claims reserving in general
insurance. British Actuarial Journal 8(3).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "BootstrapResult",
    "ChainLadder",
    "actual_vs_expected",
    "bootstrap_odp",
    "bornhuetter_ferguson",
    "calendar_year_test",
    "chain_ladder",
    "development_correlation_test",
    "development_plot",
    "mack_residuals",
    "reserve_distribution_plot",
    "reserve_summary_plot",
    "reserving_dashboard",
    "residual_plot",
    "taylor_ashe",
    "to_cumulative",
    "to_incremental",
    "triangle_from_long",
    "triangle_heatmap",
]


# --------------------------------------------------------------------------
# Data helpers
# --------------------------------------------------------------------------

_TAYLOR_ASHE_INCREMENTAL = [
    [357848, 766940, 610542, 482940, 527326, 574398, 146342, 139950, 227229, 67948],
    [352118, 884021, 933894, 1183289, 445745, 320996, 527804, 266172, 425046],
    [290507, 1001799, 926219, 1016654, 750816, 146923, 495992, 280405],
    [310608, 1108250, 776189, 1562400, 272482, 352053, 206286],
    [443160, 693190, 991983, 769488, 504851, 470639],
    [396132, 937085, 847498, 805037, 705960],
    [440832, 847631, 1131398, 1063269],
    [359480, 1061648, 1443370],
    [376686, 986608],
    [344014],
]


def taylor_ashe() -> pd.DataFrame:
    """The Taylor & Ashe (1983) cumulative triangle used by Mack (1993).

    Ten accident years of general-insurance incurred claims; the standard
    benchmark for chain-ladder, Mack and bootstrap implementations.
    """
    n = len(_TAYLOR_ASHE_INCREMENTAL)
    arr = np.full((n, n), np.nan)
    for i, row in enumerate(_TAYLOR_ASHE_INCREMENTAL):
        arr[i, : len(row)] = np.cumsum(row)
    return pd.DataFrame(
        arr, index=pd.Index(range(1, n + 1), name="origin"), columns=range(1, n + 1)
    )


def triangle_from_long(
    data: pd.DataFrame,
    origin: str = "origin",
    dev: str = "dev",
    value: str = "value",
    cumulative: bool = False,
) -> pd.DataFrame:
    """Pivot a long claims table into a cumulative triangle.

    ``data`` has one row per (origin, development period) amount; rows for
    the same cell are summed.  With ``cumulative=False`` the amounts are
    treated as incremental payments and accumulated.  Development periods
    are sorted; a missing interior cell of an incremental table counts as 0.
    """
    tri = data.pivot_table(index=origin, columns=dev, values=value, aggfunc="sum")
    tri = tri.sort_index().sort_index(axis=1)
    n_o, n_d = tri.shape
    if n_o != n_d:
        raise ValueError(
            f"triangle must be square (got {n_o} origins x {n_d} development periods)"
        )
    mask = _observed_mask(n_o)
    arr = tri.to_numpy(dtype=float)
    if not cumulative:
        arr = np.where(mask, np.nan_to_num(arr), np.nan)
        arr = np.where(mask, np.nancumsum(arr, axis=1), np.nan)
    else:
        arr = np.where(mask, arr, np.nan)
        if np.isnan(arr[mask]).any():
            raise ValueError("cumulative triangle has missing observed cells")
    tri = pd.DataFrame(arr, index=tri.index, columns=tri.columns)
    tri.index.name = "origin"
    return tri


def to_incremental(triangle: pd.DataFrame) -> pd.DataFrame:
    """Cumulative to incremental (first column unchanged)."""
    arr = triangle.to_numpy(dtype=float)
    inc = arr.copy()
    inc[:, 1:] = arr[:, 1:] - arr[:, :-1]
    return pd.DataFrame(inc, index=triangle.index, columns=triangle.columns)


def to_cumulative(triangle: pd.DataFrame) -> pd.DataFrame:
    """Incremental to cumulative, keeping cells after the diagonal NaN."""
    arr = triangle.to_numpy(dtype=float)
    mask = ~np.isnan(arr)
    cum = np.where(mask, np.nancumsum(arr, axis=1), np.nan)
    return pd.DataFrame(cum, index=triangle.index, columns=triangle.columns)


def _observed_mask(n: int) -> np.ndarray:
    i, j = np.indices((n, n))
    return i + j <= n - 1


def _validate(triangle: pd.DataFrame) -> np.ndarray:
    if not isinstance(triangle, pd.DataFrame):
        raise TypeError("triangle must be a pandas DataFrame")
    arr = triangle.to_numpy(dtype=float)
    n, m = arr.shape
    if n != m:
        raise ValueError(f"triangle must be square (got {n}x{m})")
    if n < 3:
        raise ValueError("triangle needs at least 3 origin periods")
    mask = _observed_mask(n)
    if np.isnan(arr[mask]).any():
        raise ValueError(
            "triangle has missing cells on or above the latest diagonal; "
            "origins must be in chronological order"
        )
    if not np.isnan(arr[~mask]).all():
        raise ValueError("triangle has values below the latest diagonal")
    if arr[:, 0].min() <= 0:
        raise ValueError("first development period must be positive")
    return arr


def _ata_factors(arr: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    f = np.empty(n - 1)
    for j in range(n - 1):
        rows = n - 1 - j
        den = arr[:rows, j].sum()
        f[j] = arr[:rows, j + 1].sum() / den
    return f


def _project(arr: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Fill the lower triangle by applying factors to the latest diagonal."""
    n = arr.shape[0]
    full = arr.copy()
    for i in range(1, n):
        for j in range(n - i, n):
            full[i, j] = full[i, j - 1] * f[j - 1]
    return full


def _exponential_tail(f: np.ndarray, threshold: float = 1e-6) -> float:
    j = np.arange(len(f))
    ok = f > 1.0
    if ok.sum() < 2:
        return 1.0
    slope, intercept = np.polyfit(j[ok], np.log(f[ok] - 1.0), 1)
    if slope >= 0:
        warnings.warn(
            "development factors are not decaying; exponential tail set to 1",
            stacklevel=3,
        )
        return 1.0
    tail = 1.0
    k = len(f)
    while True:
        g = np.exp(intercept + slope * k)
        if g < threshold or k > len(f) + 1000:
            break
        tail *= 1.0 + g
        k += 1
    return float(tail)


# --------------------------------------------------------------------------
# Chain ladder + Mack
# --------------------------------------------------------------------------


@dataclass
class ChainLadder:
    """Fitted chain ladder with Mack standard errors.

    Attributes
    ----------
    triangle : the cumulative input triangle.
    factors : volume-weighted age-to-age factors (length ``n - 1``).
    tail : tail factor applied after the last development period.
    sigma2 : Mack variance parameters ``sigma_j^2`` (length ``n - 1``).
    full : completed (projected) cumulative triangle, before the tail.
    """

    triangle: pd.DataFrame
    factors: np.ndarray
    tail: float
    sigma2: np.ndarray
    full: np.ndarray

    @property
    def n(self) -> int:
        return self.triangle.shape[0]

    @property
    def latest(self) -> np.ndarray:
        arr = self.triangle.to_numpy(dtype=float)
        return np.array([arr[i, self.n - 1 - i] for i in range(self.n)])

    @property
    def cdf(self) -> np.ndarray:
        """Cumulative development factor to ultimate for each origin."""
        out = np.empty(self.n)
        for i in range(self.n):
            out[i] = np.prod(self.factors[self.n - 1 - i :]) * self.tail
        return out

    @property
    def ultimate(self) -> np.ndarray:
        return self.full[:, -1] * self.tail

    @property
    def reserve(self) -> np.ndarray:
        return self.ultimate - self.latest

    def mack_se(self) -> tuple[np.ndarray, float]:
        """Mack (1993) prediction errors: per origin and for the total."""
        n = self.n
        arr = self.triangle.to_numpy(dtype=float)
        f, s2, full = self.factors, self.sigma2, self.full
        col_sums = np.array([arr[: n - 1 - k, k].sum() for k in range(n - 1)])
        term = s2 / f**2
        mse = np.zeros(n)
        for i in range(1, n):
            acc = 0.0
            for k in range(n - 1 - i, n - 1):
                acc += term[k] * (1.0 / full[i, k] + 1.0 / col_sums[k])
            mse[i] = full[i, -1] ** 2 * acc
        se = np.sqrt(mse)
        total_mse = mse.sum()
        for i in range(1, n):
            cov = 0.0
            for k in range(n - 1 - i, n - 1):
                cov += 2.0 * term[k] / col_sums[k]
            total_mse += full[i, -1] * full[i + 1 :, -1].sum() * cov
        # tail scales the reserve uncertainty proportionally to ultimate
        return se * self.tail, float(np.sqrt(total_mse)) * self.tail

    def summary(self) -> pd.DataFrame:
        """Per-origin table: latest, CDF, ultimate, reserve, Mack SE and CV."""
        se, total_se = self.mack_se()
        res = self.reserve
        with np.errstate(divide="ignore", invalid="ignore"):
            cv = np.where(res > 0, se / res, np.nan)
        df = pd.DataFrame(
            {
                "latest": self.latest,
                "dev_to_date": np.arange(self.n, 0, -1),
                "cdf": self.cdf,
                "ultimate": self.ultimate,
                "reserve": res,
                "mack_se": se,
                "cv": cv,
            },
            index=self.triangle.index,
        )
        total = pd.DataFrame(
            {
                "latest": [df["latest"].sum()],
                "dev_to_date": [np.nan],
                "cdf": [df["ultimate"].sum() / df["latest"].sum()],
                "ultimate": [df["ultimate"].sum()],
                "reserve": [df["reserve"].sum()],
                "mack_se": [total_se],
                "cv": [total_se / df["reserve"].sum()],
            },
            index=["Total"],
        )
        return pd.concat([df, total])

    def factor_table(self) -> pd.DataFrame:
        """Individual age-to-age factors with the selected average and sigma."""
        arr = self.triangle.to_numpy(dtype=float)
        cols = self.triangle.columns
        labels = [f"{cols[j]}-{cols[j + 1]}" for j in range(self.n - 1)]
        with np.errstate(divide="ignore", invalid="ignore"):
            ind = arr[:, 1:] / arr[:, :-1]
        df = pd.DataFrame(ind, index=self.triangle.index, columns=labels)
        df.loc["volume-weighted"] = self.factors
        df.loc["cdf"] = np.cumprod(self.factors[::-1])[::-1] * self.tail
        df.loc["sigma"] = np.sqrt(self.sigma2)
        return df

    def expected_incremental(self) -> np.ndarray:
        """Fitted incrementals ``m_ij`` by back-projecting the latest diagonal.

        These are the ODP-GLM fitted values (observed cells) and the future
        expected payments (unobserved cells), before any tail.
        """
        n = self.n
        fitted = np.empty((n, n))
        for i in range(n):
            last = n - 1 - i
            fitted[i, last] = self.latest[i]
            for j in range(last - 1, -1, -1):
                fitted[i, j] = fitted[i, j + 1] / self.factors[j]
            for j in range(last + 1, n):
                fitted[i, j] = self.full[i, j]
        inc = fitted.copy()
        inc[:, 1:] = fitted[:, 1:] - fitted[:, :-1]
        return inc

    def to_markdown(self, digits: int = 0) -> str:
        s = self.summary()
        lines = [
            "| origin | latest | CDF | ultimate | reserve | Mack SE | CV |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for idx, r in s.iterrows():
            cv = "" if np.isnan(r["cv"]) else f"{r['cv']:.1%}"
            lines.append(
                f"| {idx} | {r['latest']:,.{digits}f} | {r['cdf']:.4f} | "
                f"{r['ultimate']:,.{digits}f} | {r['reserve']:,.{digits}f} | "
                f"{r['mack_se']:,.{digits}f} | {cv} |"
            )
        if self.tail != 1.0:
            lines.append(
                f"\nTail factor {self.tail:.4f} (its uncertainty is not in Mack SE)."
            )
        return "\n".join(lines)


def chain_ladder(
    triangle: pd.DataFrame, tail: float | str | None = None
) -> ChainLadder:
    """Fit the volume-weighted chain ladder with Mack variance parameters.

    Parameters
    ----------
    triangle : square cumulative triangle (see module docstring).
    tail : ``None`` (no tail), a factor ``>= 1``, or ``"exponential"``.
    """
    arr = _validate(triangle)
    n = arr.shape[0]
    f = _ata_factors(arr)
    if tail is None:
        tail_f = 1.0
    elif isinstance(tail, str):
        if tail != "exponential":
            raise ValueError("tail must be None, a number, or 'exponential'")
        tail_f = _exponential_tail(f)
    else:
        tail_f = float(tail)
        if not np.isfinite(tail_f) or tail_f <= 0:
            raise ValueError("tail factor must be positive")

    s2 = np.full(n - 1, np.nan)
    for j in range(n - 2):
        rows = n - 1 - j
        c = arr[:rows, j]
        ind = arr[:rows, j + 1] / c
        s2[j] = (c * (ind - f[j]) ** 2).sum() / (rows - 1)
    if n - 1 >= 3:
        a, b = s2[n - 3], s2[n - 4]
        s2[n - 2] = min(a**2 / b if b > 0 else a, b, a)
    else:
        s2[n - 2] = s2[n - 3]
    full = _project(arr, f)
    return ChainLadder(
        triangle=triangle.copy(), factors=f, tail=tail_f, sigma2=s2, full=full
    )


# --------------------------------------------------------------------------
# Bornhuetter-Ferguson
# --------------------------------------------------------------------------


def bornhuetter_ferguson(
    triangle: pd.DataFrame,
    premium: float | np.ndarray | pd.Series | None = None,
    elr: float | np.ndarray | None = None,
    prior_ultimate: np.ndarray | pd.Series | None = None,
    tail: float | str | None = None,
) -> pd.DataFrame:
    """Bornhuetter-Ferguson reserves with chain-ladder development pattern.

    Give either ``prior_ultimate`` or ``premium`` and ``elr`` (expected loss
    ratio).  Returns a per-origin table with the % reported, BF and CL
    reserves/ultimates and the credibility-free blend weight ``1/CDF`` that
    BF puts on the chain ladder (Benktander view).
    """
    cl = chain_ladder(triangle, tail=tail)
    n = cl.n
    if prior_ultimate is None:
        if premium is None or elr is None:
            raise ValueError("give prior_ultimate, or premium and elr")
        prior = np.broadcast_to(
            np.asarray(premium, dtype=float) * np.asarray(elr, dtype=float), (n,)
        ).astype(float)
    else:
        prior = np.asarray(prior_ultimate, dtype=float)
        if prior.shape != (n,):
            raise ValueError(f"prior_ultimate must have length {n}")
    pct = 1.0 / cl.cdf
    bf_res = prior * (1.0 - pct)
    out = pd.DataFrame(
        {
            "latest": cl.latest,
            "pct_reported": pct,
            "prior_ultimate": prior,
            "bf_reserve": bf_res,
            "bf_ultimate": cl.latest + bf_res,
            "cl_reserve": cl.reserve,
            "cl_ultimate": cl.ultimate,
        },
        index=triangle.index,
    )
    out.loc["Total"] = out.sum()
    out.loc["Total", "pct_reported"] = out["latest"].iloc[:-1].sum() / (
        out["bf_ultimate"].iloc[:-1].sum()
    )
    return out


# --------------------------------------------------------------------------
# ODP bootstrap
# --------------------------------------------------------------------------


@dataclass
class BootstrapResult:
    """ODP bootstrap predictive distribution of reserves.

    ``total`` has one simulated total reserve per replicate; ``by_origin``
    is ``(n_sims, n)``.  ``phi`` is the ODP scale parameter.
    """

    total: np.ndarray
    by_origin: np.ndarray
    phi: float
    point: np.ndarray
    origins: pd.Index
    process: bool

    def summary(self, quantiles=(0.5, 0.75, 0.9, 0.95, 0.99, 0.995)) -> pd.DataFrame:
        """Mean, SD, CV and quantiles per origin and for the total."""
        data = np.column_stack([self.by_origin, self.total])
        idx = list(self.origins) + ["Total"]
        point = np.append(self.point, self.point.sum())
        df = pd.DataFrame(
            {
                "cl_reserve": point,
                "mean": data.mean(axis=0),
                "sd": data.std(axis=0, ddof=1),
            },
            index=idx,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            df["cv"] = np.where(df["mean"] > 0, df["sd"] / df["mean"], np.nan)
        for q in quantiles:
            df[f"q{q * 100:g}"] = np.quantile(data, q, axis=0)
        return df

    def percentile_of(self, value: float) -> float:
        """Share of simulated total reserves at or below ``value``."""
        return float(np.mean(self.total <= value))


def _pearson(inc: np.ndarray, fit: np.ndarray, mask: np.ndarray) -> np.ndarray:
    r = np.full(inc.shape, np.nan)
    m = fit[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        r[mask] = (inc[mask] - m) / np.sqrt(np.abs(m))
    return r


def bootstrap_odp(
    triangle: pd.DataFrame,
    n_sims: int = 2000,
    seed: int | None = 0,
    process: bool = True,
    exclude_corners: bool = True,
) -> BootstrapResult:
    """England-Verrall ODP bootstrap of the chain-ladder reserve.

    Parameters
    ----------
    n_sims : number of bootstrap replicates.
    seed : random seed (``None`` for unseeded).
    process : add gamma process variance (``False`` gives the
        estimation-error-only distribution).
    exclude_corners : drop the two zero residuals (cells ``(0, n-1)`` and
        ``(n-1, 0)`` are fitted exactly) from the resampling pool.
    """
    cl = chain_ladder(triangle)
    n = cl.n
    mask = _observed_mask(n)
    inc = to_incremental(triangle).to_numpy(dtype=float)
    fit = cl.expected_incremental()
    r = _pearson(inc, fit, mask)
    n_obs = int(mask.sum())
    p = 2 * n - 1
    dof = n_obs - p
    if n < 4 or dof <= 0:
        raise ValueError("triangle too small for the ODP bootstrap")
    phi = float(np.nansum(r[mask] ** 2) / dof)
    adj = r * np.sqrt(n_obs / dof)
    pool_mask = mask.copy()
    if exclude_corners:
        pool_mask[0, n - 1] = False
        pool_mask[n - 1, 0] = False
    pool = adj[pool_mask]
    rng = np.random.default_rng(seed)
    m_obs = fit[mask]
    sq = np.sqrt(np.abs(m_obs))
    totals = np.empty(n_sims)
    by_origin = np.empty((n_sims, n))
    future = ~mask
    for s in range(n_sims):
        pseudo = np.full((n, n), np.nan)
        for _ in range(20):
            pseudo[mask] = m_obs + rng.choice(pool, size=m_obs.size) * sq
            cum = np.where(
                mask, np.nancumsum(np.where(mask, pseudo, 0.0), axis=1), np.nan
            )
            # a non-positive cumulative cell makes the factors undefined; redraw
            if (cum[mask] > 0).all():
                break
        else:
            raise RuntimeError(
                "bootstrap kept drawing non-positive cumulative cells; the "
                "triangle is too volatile for the ODP bootstrap"
            )
        f = _ata_factors(cum)
        full = _project(cum, f)
        fut_inc = np.diff(full, axis=1, prepend=0.0)
        fut = np.where(future, fut_inc, 0.0)
        if process:
            mean = fut[future]
            sign = np.sign(mean)
            a = np.abs(mean)
            draw = np.zeros_like(a)
            pos = a > 0
            draw[pos] = rng.gamma(a[pos] / phi, phi)
            fut[future] = sign * draw
        by_origin[s] = fut.sum(axis=1)
        totals[s] = by_origin[s].sum()
    return BootstrapResult(
        total=totals,
        by_origin=by_origin,
        phi=phi,
        point=cl.reserve,
        origins=triangle.index,
        process=process,
    )


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def mack_residuals(triangle: pd.DataFrame) -> pd.DataFrame:
    """Standardised Mack residuals of the individual development factors.

    ``(C_{i,j+1} / C_ij - f_j) * sqrt(C_ij) / sigma_j`` in long form with
    origin, development and calendar period, and the fitted value
    ``f_j C_ij``.  Under the chain-ladder assumptions they should show no
    pattern against any of the three directions.
    """
    cl = chain_ladder(triangle)
    arr = triangle.to_numpy(dtype=float)
    n = cl.n
    rows = []
    for j in range(n - 2):
        sig = np.sqrt(cl.sigma2[j])
        for i in range(n - 1 - j):
            c = arr[i, j]
            ind = arr[i, j + 1] / c
            res = (ind - cl.factors[j]) * np.sqrt(c) / sig if sig > 0 else 0.0
            rows.append(
                {
                    "origin": triangle.index[i],
                    "origin_pos": i,
                    "dev": j,
                    "calendar": i + j + 1,
                    "fitted": cl.factors[j] * c,
                    "residual": res,
                }
            )
    return pd.DataFrame(rows)


def development_correlation_test(triangle: pd.DataFrame, level: float = 0.5) -> dict:
    """Mack (1994) test for correlation between successive development factors.

    Weighted average of Spearman rank correlations of adjacent columns of
    individual factors; under independence ``T ~ N(0, 1 / ((I-2)(I-3)/2))``.
    Mack recommends a 50% two-sided interval (``level=0.5``) because the test
    is meant to flag only material correlation.
    """
    arr = _validate(triangle)
    n = arr.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ind = arr[:, 1:] / arr[:, :-1]
    num = 0.0
    den = 0.0
    for k in range(1, n - 2):
        # factors of column k (to k+1) vs the preceding column (k-1 to k)
        rows = n - 1 - k
        if rows < 2:
            continue
        x = ind[:rows, k - 1]
        y = ind[:rows, k]
        rx = stats.rankdata(x)
        ry = stats.rankdata(y)
        tk = 1.0 - 6.0 * ((rx - ry) ** 2).sum() / (rows**3 - rows)
        num += (rows - 1) * tk
        den += rows - 1
    t = num / den
    var = 1.0 / ((n - 2) * (n - 3) / 2.0)
    z = stats.norm.ppf(0.5 + level / 2.0)
    half = z * np.sqrt(var)
    return {
        "T": float(t),
        "var": float(var),
        "lower": float(-half),
        "upper": float(half),
        "correlated": bool(abs(t) > half),
        "p_value": float(2 * stats.norm.sf(abs(t) / np.sqrt(var))),
    }


def calendar_year_test(triangle: pd.DataFrame, level: float = 0.95) -> dict:
    """Mack (1994) calendar-year effect test.

    In each column of individual factors, factors above the median are
    "large" (L) and below "small" (S) (the median itself is dropped).  For
    each calendar diagonal ``Z = min(#S, #L)``; under no calendar effect
    ``E[Z]`` and ``Var[Z]`` follow from the binomial(m, 1/2) and the total
    ``Z`` is compared against a normal interval.
    """
    arr = _validate(triangle)
    n = arr.shape[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        ind = arr[:, 1:] / arr[:, :-1]
    lab = np.zeros_like(ind)  # +1 large, -1 small, 0 dropped / unobserved
    for j in range(n - 1):
        rows = n - 1 - j
        col = ind[:rows, j]
        if rows < 2:
            continue
        med = np.median(col)
        lab[:rows, j] = np.where(col > med, 1, np.where(col < med, -1, 0))
    z_tot = 0.0
    ez = 0.0
    vz = 0.0
    details = []
    for d in range(1, n - 1):
        # diagonal d: cells (i, j) of the factor matrix with i + j = d,
        # i.e. factors ending in calendar period d + 1 (two or more cells)
        cells = [lab[i, d - i] for i in range(d + 1) if d - i < n - 1]
        cells = np.array(cells)
        n_s = int((cells == -1).sum())
        n_l = int((cells == 1).sum())
        m = n_s + n_l
        if m < 2:
            continue
        zj = min(n_s, n_l)
        mm = (m - 1) // 2
        e = m / 2.0 - comb(m - 1, mm) * m / 2.0**m
        v = m * (m - 1) / 4.0 - comb(m - 1, mm) * m * (m - 1) / 2.0**m + e - e**2
        z_tot += zj
        ez += e
        vz += v
        details.append({"diagonal": d, "S": n_s, "L": n_l, "Z": zj, "E": e, "Var": v})
    q = stats.norm.ppf(0.5 + level / 2.0)
    lo, hi = ez - q * np.sqrt(vz), ez + q * np.sqrt(vz)
    return {
        "Z": float(z_tot),
        "E": float(ez),
        "Var": float(vz),
        "lower": float(lo),
        "upper": float(hi),
        "calendar_effect": bool(z_tot < lo or z_tot > hi),
        "diagonals": pd.DataFrame(details),
    }


def actual_vs_expected(
    previous: pd.DataFrame, current: pd.DataFrame, tail: float | str | None = None
) -> pd.DataFrame:
    """Compare the newest calendar period against the previous chain ladder.

    ``previous`` is the triangle one period ago; ``current`` adds one
    diagonal (and one origin).  For each origin present in both, the
    expected emergence is ``C_prev * (f_j - 1)`` using the previous fit and
    the actual emergence the change in cumulative amount.  ``z`` scales the
    difference by the Mack process SD ``sigma_j sqrt(C_prev)``; ``|z| > 2``
    means the last period emerged unusually.
    """
    cl = chain_ladder(previous, tail=tail)
    prev = previous.to_numpy(dtype=float)
    n = cl.n
    cur = current.reindex(index=previous.index)
    rows = []
    for i in range(n):
        j = n - 1 - i
        c_prev = prev[i, j]
        if j + 1 < n:
            f_next, s2 = cl.factors[j], cl.sigma2[j]
        else:
            # oldest origin: emergence beyond the triangle is the tail
            f_next, s2 = cl.tail, np.nan
        if j + 1 >= cur.shape[1]:
            continue
        actual_c = cur.iloc[i, j + 1]
        if pd.isna(actual_c):
            continue
        expected = c_prev * (f_next - 1.0)
        actual = float(actual_c) - c_prev
        sd = np.sqrt(s2 * c_prev) if np.isfinite(s2) else np.nan
        rows.append(
            {
                "origin": previous.index[i],
                "expected": expected,
                "actual": actual,
                "difference": actual - expected,
                "ratio": actual / expected if expected != 0 else np.nan,
                "z": (actual - expected) / sd if sd and np.isfinite(sd) else np.nan,
            }
        )
    out = pd.DataFrame(rows).set_index("origin")
    if len(out):
        tot = out[["expected", "actual", "difference"]].sum()
        out.loc["Total"] = [
            tot["expected"],
            tot["actual"],
            tot["difference"],
            tot["actual"] / tot["expected"] if tot["expected"] else np.nan,
            np.nan,
        ]
    return out


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def _ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def triangle_heatmap(
    triangle: pd.DataFrame,
    values: str = "factors",
    ax=None,
    cmap: str = "RdYlGn_r",
    annotate: bool = True,
    fmt: str | None = None,
):
    """Heatmap of the triangle.

    ``values``: ``"factors"`` (individual age-to-age factors relative to the
    column's volume-weighted average, the usual outlier screen),
    ``"incremental"``, ``"cumulative"`` or ``"residuals"`` (standardised
    Mack residuals, diverging colours).  Projected cells are left blank.
    """
    arr = _validate(triangle)
    n = arr.shape[0]
    cl = chain_ladder(triangle)
    if values == "factors":
        with np.errstate(divide="ignore", invalid="ignore"):
            data = arr[:, 1:] / arr[:, :-1]
        color = data / cl.factors[None, :] - 1.0
        cols = [
            f"{triangle.columns[j]}-{triangle.columns[j + 1]}" for j in range(n - 1)
        ]
        fmt = fmt or ".3f"
        center = 0.0
    elif values == "incremental":
        data = to_incremental(triangle).to_numpy(dtype=float)
        color = data
        cols = list(triangle.columns)
        fmt = fmt or ",.0f"
        center = None
    elif values == "cumulative":
        data = arr
        color = data
        cols = list(triangle.columns)
        fmt = fmt or ",.0f"
        center = None
    elif values == "residuals":
        res = mack_residuals(triangle)
        data = np.full((n, n - 1), np.nan)
        for _, r in res.iterrows():
            data[int(r["origin_pos"]), int(r["dev"])] = r["residual"]
        color = data
        cols = [
            f"{triangle.columns[j]}-{triangle.columns[j + 1]}" for j in range(n - 1)
        ]
        fmt = fmt or ".2f"
        center = 0.0
        cmap = "RdBu_r" if cmap == "RdYlGn_r" else cmap
    else:
        raise ValueError(
            "values must be 'factors', 'incremental', 'cumulative' or 'residuals'"
        )
    fig, ax = _ax(ax, figsize=(1.0 + 0.9 * len(cols), 0.9 + 0.5 * n))
    masked = np.ma.masked_invalid(color)
    if center is not None:
        lim = np.nanmax(np.abs(color)) if np.isfinite(color).any() else 1.0
        im = ax.imshow(masked, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    else:
        im = ax.imshow(masked, cmap=cmap, aspect="auto")
    if annotate:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                if np.isfinite(data[i, j]):
                    ax.text(
                        j,
                        i,
                        format(data[i, j], fmt),
                        ha="center",
                        va="center",
                        fontsize=7,
                    )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels([str(x) for x in triangle.index], fontsize=8)
    ax.set_xlabel("development period")
    ax.set_ylabel("origin period")
    label = {
        "factors": "factor vs volume-weighted average",
        "incremental": "incremental",
        "cumulative": "cumulative",
        "residuals": "standardised residual",
    }[values]
    fig.colorbar(im, ax=ax, label=label, shrink=0.8)
    ax.set_title(f"Claims triangle: {values}")
    return fig, ax


def development_plot(
    triangle: pd.DataFrame, ax=None, tail: float | str | None = None, cmap="viridis"
):
    """Cumulative development by origin: observed solid, projected dashed."""
    cl = chain_ladder(triangle, tail=tail)
    n = cl.n
    fig, ax = _ax(ax)
    colors = plt.get_cmap(cmap)(np.linspace(0, 0.9, n))
    x = np.arange(1, n + 1)
    for i in range(n):
        last = n - i
        ax.plot(
            x[:last],
            cl.full[i, :last],
            color=colors[i],
            lw=1.5,
            label=str(triangle.index[i]),
        )
        if last < n:
            ax.plot(
                x[last - 1 :], cl.full[i, last - 1 :], color=colors[i], lw=1.2, ls="--"
            )
        if cl.tail != 1.0:
            ax.plot(
                [n, n + 1],
                [cl.full[i, -1], cl.ultimate[i]],
                color=colors[i],
                lw=1,
                ls=":",
            )
    ax.set_xlabel("development period")
    ax.set_ylabel("cumulative amount")
    ax.set_title("Development by origin (dashed = chain-ladder projection)")
    ax.legend(fontsize=7, ncol=2, title="origin", title_fontsize=8)
    ax.grid(alpha=0.3)
    return fig, ax


def reserve_distribution_plot(
    boot: BootstrapResult,
    ax=None,
    mack_se: float | None = None,
    quantiles=(0.75, 0.95, 0.995),
    bins: int = 60,
):
    """Histogram of bootstrap total reserves with the CL point and quantiles.

    Pass ``mack_se`` (e.g. ``chain_ladder(tri).mack_se()[1]``) to overlay a
    lognormal with the chain-ladder mean and Mack SE for comparison.
    """
    fig, ax = _ax(ax)
    tot = boot.total
    ax.hist(
        tot,
        bins=bins,
        density=True,
        color="#4c72b0",
        alpha=0.6,
        label=f"ODP bootstrap ({len(tot):,} sims)",
    )
    point = boot.point.sum()
    ax.axvline(point, color="k", lw=1.5, label=f"chain ladder {point:,.0f}")
    for q in quantiles:
        v = np.quantile(tot, q)
        ax.axvline(v, color="#c44e52", lw=1, ls="--")
        ax.text(
            v,
            ax.get_ylim()[1] * 0.95,
            f"{q:.1%}",
            rotation=90,
            va="top",
            ha="right",
            fontsize=7,
            color="#c44e52",
        )
    if mack_se is not None and mack_se > 0 and point > 0:
        s2 = np.log(1 + (mack_se / point) ** 2)
        mu = np.log(point) - s2 / 2
        xs = np.linspace(tot.min(), tot.max(), 300)
        ax.plot(
            xs,
            stats.lognorm.pdf(xs, np.sqrt(s2), scale=np.exp(mu)),
            color="#55a868",
            lw=1.5,
            label=f"lognormal (Mack SE {mack_se:,.0f})",
        )
    ax.set_xlabel("total reserve")
    ax.set_ylabel("density")
    ax.set_title("Predictive distribution of the total reserve")
    ax.legend(fontsize=8)
    return fig, ax


def residual_plot(triangle: pd.DataFrame, axes=None):
    """Standardised Mack residuals against fitted, origin, development and
    calendar period (2x2).  Trends or funnels indicate the chain ladder's
    assumptions are violated."""
    res = mack_residuals(triangle)
    if axes is None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    else:
        fig = np.asarray(axes).flat[0].figure
    axes = np.asarray(axes)
    panels = [
        ("fitted", "fitted value"),
        ("origin_pos", "origin period"),
        ("dev", "development period"),
        ("calendar", "calendar period"),
    ]
    for ax, (col, label) in zip(axes.flat, panels):
        ax.scatter(res[col], res["residual"], s=14, color="#4c72b0", alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        if col != "fitted":
            m = res.groupby(col)["residual"].mean()
            ax.plot(m.index, m.values, color="#c44e52", lw=1.2, label="mean")
        ax.set_xlabel(label)
        ax.set_ylabel("std. residual")
        ax.grid(alpha=0.3)
    fig.suptitle("Mack standardised residuals")
    fig.tight_layout()
    return fig, axes


def reserve_summary_plot(cl: ChainLadder, ax=None, bf: pd.DataFrame | None = None):
    """Reserve by origin with +/- 2 Mack SE bars (and BF reserves if given)."""
    fig, ax = _ax(ax)
    se, _ = cl.mack_se()
    x = np.arange(cl.n)
    w = 0.38 if bf is not None else 0.7
    ax.bar(
        x - (w / 2 if bf is not None else 0),
        cl.reserve,
        width=w,
        color="#4c72b0",
        label="chain ladder",
        yerr=2 * se,
        capsize=3,
        error_kw={"lw": 1},
    )
    if bf is not None:
        ax.bar(
            x + w / 2,
            bf["bf_reserve"].iloc[: cl.n].to_numpy(),
            width=w,
            color="#dd8452",
            label="Bornhuetter-Ferguson",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(o) for o in cl.triangle.index], fontsize=8)
    ax.set_xlabel("origin period")
    ax.set_ylabel("reserve")
    ax.set_title("Reserve by origin (bars: +/- 2 Mack SE)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    return fig, ax


def reserving_dashboard(
    triangle: pd.DataFrame,
    n_sims: int = 1000,
    seed: int | None = 0,
    bf: pd.DataFrame | None = None,
):
    """2x2 overview: factor heatmap, development, reserves by origin with
    Mack SE, and the bootstrap total-reserve distribution."""
    cl = chain_ladder(triangle)
    boot = bootstrap_odp(triangle, n_sims=n_sims, seed=seed)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    triangle_heatmap(triangle, ax=axes[0, 0], annotate=triangle.shape[0] <= 12)
    development_plot(triangle, ax=axes[0, 1])
    reserve_summary_plot(cl, ax=axes[1, 0], bf=bf)
    reserve_distribution_plot(boot, ax=axes[1, 1], mack_se=cl.mack_se()[1])
    fig.tight_layout()
    return fig, axes
