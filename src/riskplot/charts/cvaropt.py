"""Mean-CVaR portfolio optimisation.

Minimum-variance portfolios treat a crash and a rally as equally bad.  Mean-CVaR
optimisation instead minimises the expected loss in the worst ``1 - alpha`` of
scenarios, so assets with fat left tails (short-volatility carry, credit,
illiquid strategies) are penalised even when their volatility looks low.

Risk measures
    :func:`historical_var_cvar` - scenario VaR and CVaR (expected shortfall) of
    a portfolio with the exact fractional-tail definition, so that ``alpha * T``
    need not be an integer and CVaR equals the Rockafellar-Uryasev objective.

Optimisation (Rockafellar and Uryasev, 2000)
    :func:`min_cvar_portfolio` - the linear programme

    ``min  zeta + 1 / ((1 - alpha) T) * sum_t u_t``
    ``s.t. u_t >= -r_t' w - zeta,  u_t >= 0,  sum w = budget,``
    ``     mu' w >= target,  lower <= w <= upper``

    solved with HiGHS; at the optimum ``zeta`` is the portfolio VaR and the
    objective its CVaR.
    :func:`min_variance_portfolio` - the bounded minimum-variance benchmark
    (optionally with the same return target).
    :func:`cvar_frontier` - the mean-CVaR efficient frontier together with the
    mean-variance frontier evaluated in CVaR space, so the CVaR cost of using
    variance as the risk measure is visible at each return level.
    :func:`compare_portfolios` - mean, volatility, VaR, CVaR, skewness and
    worst loss for any set of weight vectors on the same scenarios.

Estimation error
    :func:`backtest_cvar` - point-in-time rolling re-optimisation: weights
    chosen on the trailing ``window`` rows only, held over the next ``step``
    rows.  Reports realised CVaR / volatility / drawdown / turnover per rule,
    the in-sample optimism (estimated CVaR vs realised CVaR) and a moving-block
    bootstrap CI and p-value for the realised-CVaR difference to min-CVaR.
    :func:`weight_stability` - block-bootstrap distribution of the min-CVaR
    weights, and how much worse each resampled optimum is on the full sample.

Plots
    :func:`frontier_plot`, :func:`frontier_weights_plot`,
    :func:`loss_distribution_plot`, :func:`backtest_plot`,
    :func:`weight_stability_plot`, :func:`cvaropt_dashboard`.

References: Rockafellar and Uryasev (2000, 2002); Krokhmal, Palmquist and
Uryasev (2002); Acerbi and Tasche (2002) on the fractional-tail expected
shortfall; Kunsch (1989) on the moving-block bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats

__all__ = [
    "CVaRPortfolio",
    "BacktestResult",
    "StabilityResult",
    "historical_var_cvar",
    "min_cvar_portfolio",
    "min_variance_portfolio",
    "max_return_portfolio",
    "cvar_frontier",
    "compare_portfolios",
    "backtest_cvar",
    "weight_stability",
    "frontier_plot",
    "frontier_weights_plot",
    "loss_distribution_plot",
    "backtest_plot",
    "weight_stability_plot",
    "cvaropt_dashboard",
]

_TOL = 1e-9


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def _as_frame(returns) -> pd.DataFrame:
    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    if isinstance(returns, pd.DataFrame):
        df = returns.astype(float)
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError("returns must be a 2-D (scenarios x assets) array")
        df = pd.DataFrame(arr, columns=[f"asset_{i}" for i in range(arr.shape[1])])
    if df.shape[0] < 2 or df.shape[1] < 1:
        raise ValueError("returns needs at least 2 scenarios and 1 asset")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("returns contains NaN or infinite values; clean them first")
    return df


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1), e.g. 0.95")
    return alpha


def _bounds(n: int, lower, upper) -> tuple[np.ndarray, np.ndarray]:
    lo = np.broadcast_to(np.asarray(lower, dtype=float), (n,)).copy()
    hi = np.broadcast_to(np.asarray(upper, dtype=float), (n,)).copy()
    if np.any(lo > hi + _TOL):
        raise ValueError("lower bound exceeds upper bound for some asset")
    return lo, hi


def _check_feasible(lo: np.ndarray, hi: np.ndarray, budget: float) -> None:
    if lo.sum() > budget + 1e-9 or hi.sum() < budget - 1e-9:
        raise ValueError(
            f"bounds cannot sum to the budget {budget}: "
            f"sum(lower)={lo.sum():.4g}, sum(upper)={hi.sum():.4g}"
        )


# --------------------------------------------------------------------------- #
# Risk measures
# --------------------------------------------------------------------------- #
def _var_cvar_losses(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    """Exact scenario VaR / CVaR of equally likely ``losses``.

    VaR is the lower alpha-quantile (smallest ``l`` with ``P(L <= l) >= alpha``)
    and ``CVaR = VaR + E[(L - VaR)^+] / (1 - alpha)``, which is the
    Rockafellar-Uryasev / Acerbi-Tasche expected shortfall: the probability
    mass of the atom at VaR is split so the tail has mass exactly
    ``1 - alpha``.
    """
    losses = np.sort(np.asarray(losses, dtype=float))
    t = losses.size
    k = max(1, math.ceil(alpha * t - 1e-9))
    var = float(losses[k - 1])
    cvar = var + float(np.maximum(losses - var, 0.0).sum()) / ((1.0 - alpha) * t)
    return var, cvar


def historical_var_cvar(
    returns, weights=None, alpha: float = 0.95
) -> tuple[float, float]:
    """Scenario VaR and CVaR (both as positive losses) of a portfolio.

    ``returns`` is a ``T x n`` scenario matrix (or a single return series when
    ``weights`` is None); each row is equally likely.
    """
    alpha = _check_alpha(alpha)
    if weights is None:
        r = np.asarray(returns, dtype=float)
        if r.ndim != 1:
            raise ValueError("pass weights for a multi-asset return matrix")
        port = r
    else:
        df = _as_frame(returns)
        w = np.asarray(weights, dtype=float)
        if w.shape != (df.shape[1],):
            raise ValueError("weights length must match the number of assets")
        port = df.to_numpy() @ w
    if not np.isfinite(port).all():
        raise ValueError("returns contains NaN or infinite values")
    return _var_cvar_losses(-port, alpha)


# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
@dataclass
class CVaRPortfolio:
    """An optimised portfolio and its scenario risk statistics."""

    weights: pd.Series
    alpha: float
    expected_return: float
    volatility: float
    var: float
    cvar: float
    method: str
    target_return: float | None = None
    status: str = "optimal"

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "alpha": self.alpha,
            "target_return": self.target_return,
            "expected_return": self.expected_return,
            "volatility": self.volatility,
            "var": self.var,
            "cvar": self.cvar,
            "status": self.status,
            "weights": self.weights.to_dict(),
        }

    def to_markdown(self) -> str:
        lines = [
            f"**{self.method}** (alpha = {self.alpha:.3g})",
            "",
            "| statistic | value |",
            "|---|---|",
            f"| expected return | {self.expected_return:.6g} |",
            f"| volatility | {self.volatility:.6g} |",
            f"| VaR | {self.var:.6g} |",
            f"| CVaR | {self.cvar:.6g} |",
            "",
            "| asset | weight |",
            "|---|---|",
        ]
        lines += [f"| {k} | {v:.4f} |" for k, v in self.weights.items()]
        return "\n".join(lines)


def _summarise(df: pd.DataFrame, w: np.ndarray, alpha: float, method: str, **kw):
    port = df.to_numpy() @ w
    var, cvar = _var_cvar_losses(-port, alpha)
    return CVaRPortfolio(
        weights=pd.Series(w, index=df.columns, name="weight"),
        alpha=alpha,
        expected_return=float(port.mean()),
        volatility=float(port.std(ddof=1)),
        var=var,
        cvar=cvar,
        method=method,
        **kw,
    )


def _clean_weights(w: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    w = np.clip(w, lo, hi)
    w[np.abs(w) < 1e-12] = 0.0
    return w


def min_cvar_portfolio(
    returns,
    alpha: float = 0.95,
    target_return: float | None = None,
    lower=0.0,
    upper=1.0,
    budget: float = 1.0,
) -> CVaRPortfolio:
    """Minimum-CVaR portfolio by the Rockafellar-Uryasev linear programme.

    Parameters
    ----------
    returns : (T, n) array or DataFrame of equally likely return scenarios.
    alpha : confidence level; CVaR is the mean loss beyond the alpha-quantile.
    target_return : optional lower bound on the scenario mean return.
    lower, upper : scalar or per-asset weight bounds (``lower=-1`` allows
        shorting).
    budget : sum of the weights.

    Raises ``ValueError`` if the constraints are infeasible.
    """
    alpha = _check_alpha(alpha)
    df = _as_frame(returns)
    r = df.to_numpy()
    t, n = r.shape
    lo, hi = _bounds(n, lower, upper)
    _check_feasible(lo, hi, budget)

    # variables x = [w (n), zeta (1), u (T)]
    c = np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / ((1.0 - alpha) * t))])
    # -r w - zeta - u <= 0
    a_ub = sparse.hstack(
        [
            sparse.csr_matrix(-r),
            sparse.csr_matrix(-np.ones((t, 1))),
            -sparse.identity(t, format="csr"),
        ],
        format="csr",
    )
    b_ub = np.zeros(t)
    if target_return is not None:
        mu = r.mean(axis=0)
        row = sparse.csr_matrix(np.concatenate([-mu, [0.0], np.zeros(t)])[None, :])
        a_ub = sparse.vstack([a_ub, row], format="csr")
        b_ub = np.append(b_ub, -float(target_return))
    a_eq = sparse.csr_matrix(np.concatenate([np.ones(n), [0.0], np.zeros(t)])[None, :])
    bounds = list(zip(lo, hi, strict=True)) + [(None, None)] + [(0.0, None)] * t
    res = optimize.linprog(
        c,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=[budget],
        bounds=bounds,
        method="highs",
    )
    if res.status != 0:
        raise ValueError(f"min-CVaR programme failed: {res.message}")
    w = _clean_weights(res.x[:n].copy(), lo, hi)
    return _summarise(df, w, alpha, "min_cvar", target_return=target_return)


def min_variance_portfolio(
    returns,
    alpha: float = 0.95,
    target_return: float | None = None,
    lower=0.0,
    upper=1.0,
    budget: float = 1.0,
) -> CVaRPortfolio:
    """Bounded minimum-variance portfolio (sample covariance), SLSQP.

    ``alpha`` only sets the level at which the result's VaR / CVaR are
    reported, so it can be compared with :func:`min_cvar_portfolio`.
    """
    alpha = _check_alpha(alpha)
    df = _as_frame(returns)
    r = df.to_numpy()
    n = r.shape[1]
    lo, hi = _bounds(n, lower, upper)
    _check_feasible(lo, hi, budget)
    cov = np.atleast_2d(np.cov(r, rowvar=False))
    mu = r.mean(axis=0)
    scale = float(np.trace(cov)) / n or 1.0
    cov_s = cov / scale

    cons = [
        {"type": "eq", "fun": lambda w: w.sum() - budget, "jac": lambda w: np.ones(n)}
    ]
    if target_return is not None:
        cons.append(
            {
                "type": "ineq",
                "fun": lambda w: mu @ w - target_return,
                "jac": lambda w: mu,
            }
        )
    x0 = np.clip(np.full(n, budget / n), lo, hi)
    res = optimize.minimize(
        lambda w: w @ cov_s @ w,
        x0,
        jac=lambda w: 2.0 * cov_s @ w,
        bounds=list(zip(lo, hi, strict=True)),
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = res.x
    feasible = abs(w.sum() - budget) < 1e-6 and (
        target_return is None or mu @ w >= target_return - 1e-7
    )
    if not feasible:
        raise ValueError(f"min-variance programme failed: {res.message}")
    w = _clean_weights(w.copy(), lo, hi)
    return _summarise(
        df,
        w,
        alpha,
        "min_variance",
        target_return=target_return,
        status="optimal" if res.success else str(res.message),
    )


def max_return_portfolio(
    returns, alpha: float = 0.95, lower=0.0, upper=1.0, budget: float = 1.0
) -> CVaRPortfolio:
    """Highest scenario-mean portfolio within the bounds (frontier end point)."""
    alpha = _check_alpha(alpha)
    df = _as_frame(returns)
    n = df.shape[1]
    lo, hi = _bounds(n, lower, upper)
    _check_feasible(lo, hi, budget)
    mu = df.to_numpy().mean(axis=0)
    res = optimize.linprog(
        -mu,
        A_eq=np.ones((1, n)),
        b_eq=[budget],
        bounds=list(zip(lo, hi, strict=True)),
        method="highs",
    )
    if res.status != 0:
        raise ValueError(f"max-return programme failed: {res.message}")
    w = _clean_weights(res.x.copy(), lo, hi)
    return _summarise(df, w, alpha, "max_return")


def cvar_frontier(
    returns,
    alpha: float = 0.95,
    n_points: int = 15,
    lower=0.0,
    upper=1.0,
    budget: float = 1.0,
    include_mean_variance: bool = True,
) -> pd.DataFrame:
    """Mean-CVaR efficient frontier (and mean-variance frontier in CVaR space).

    Targets run from the minimum-CVaR portfolio's mean to the maximum
    attainable mean.  Returns a long DataFrame with columns ``method``
    (``min_cvar`` / ``min_variance``), ``target``, ``expected_return``,
    ``volatility``, ``var``, ``cvar`` and one ``w_<asset>`` column per asset.
    The ``cvar_gap`` column (mean-variance rows) is how much more CVaR the
    variance-optimal portfolio carries at the same return target.
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2")
    df = _as_frame(returns)
    kw = dict(alpha=alpha, lower=lower, upper=upper, budget=budget)
    lo_end = min_cvar_portfolio(df, **kw).expected_return
    hi_end = max_return_portfolio(df, **kw).expected_return
    if hi_end < lo_end:
        hi_end = lo_end
    # shrink the top end a hair so the target stays feasible numerically
    targets = np.linspace(lo_end, hi_end - 1e-10 * max(1.0, abs(hi_end)), n_points)
    rows = []
    cvar_at: dict[int, float] = {}
    for i, tgt in enumerate(targets):
        p = min_cvar_portfolio(df, target_return=float(tgt), **kw)
        cvar_at[i] = p.cvar
        rows.append(_frontier_row(p, float(tgt)))
        if include_mean_variance:
            try:
                q = min_variance_portfolio(df, target_return=float(tgt), **kw)
            except ValueError:
                continue
            row = _frontier_row(q, float(tgt))
            row["cvar_gap"] = q.cvar - p.cvar
            rows.append(row)
    out = pd.DataFrame(rows)
    if "cvar_gap" not in out:
        out["cvar_gap"] = np.nan
    return out


def _frontier_row(p: CVaRPortfolio, target: float) -> dict:
    row = {
        "method": p.method,
        "target": target,
        "expected_return": p.expected_return,
        "volatility": p.volatility,
        "var": p.var,
        "cvar": p.cvar,
    }
    row.update({f"w_{k}": float(v) for k, v in p.weights.items()})
    return row


def compare_portfolios(
    returns, weights: Mapping[str, object], alpha: float = 0.95
) -> pd.DataFrame:
    """Scenario statistics for several weight vectors on the same returns."""
    alpha = _check_alpha(alpha)
    df = _as_frame(returns)
    rows = []
    for name, w in weights.items():
        if isinstance(w, CVaRPortfolio):
            w = w.weights
        if isinstance(w, pd.Series):
            w = w.reindex(df.columns).fillna(0.0).to_numpy()
        w = np.asarray(w, dtype=float)
        port = df.to_numpy() @ w
        var, cvar = _var_cvar_losses(-port, alpha)
        rows.append(
            {
                "portfolio": name,
                "expected_return": float(port.mean()),
                "volatility": float(port.std(ddof=1)),
                "var": var,
                "cvar": cvar,
                "cvar_to_vol": cvar / port.std(ddof=1) if port.std() > 0 else np.nan,
                "skewness": float(stats.skew(port)) if port.std() > 0 else np.nan,
                "worst_loss": float(-port.min()),
            }
        )
    return pd.DataFrame(rows).set_index("portfolio")


# --------------------------------------------------------------------------- #
# Point-in-time backtest
# --------------------------------------------------------------------------- #
Strategy = Callable[[pd.DataFrame], object]


def _default_strategies(alpha, lower, upper, budget) -> dict[str, Strategy]:
    kw = dict(alpha=alpha, lower=lower, upper=upper, budget=budget)
    return {
        "min_cvar": lambda est: min_cvar_portfolio(est, **kw).weights.to_numpy(),
        "min_variance": lambda est: min_variance_portfolio(
            est, **kw
        ).weights.to_numpy(),
        "equal_weight": lambda est: np.full(est.shape[1], budget / est.shape[1]),
    }


@dataclass
class BacktestResult:
    """Out-of-sample results of a rolling re-optimisation backtest."""

    returns: pd.DataFrame  # realised portfolio returns, one column per rule
    weights: dict[str, pd.DataFrame]  # weights at each rebalance date
    summary: pd.DataFrame
    differences: pd.DataFrame  # realised CVaR(rule) - CVaR(reference) w/ CI
    alpha: float
    window: int
    step: int
    reference: str
    findings: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        cols = [
            "mean",
            "volatility",
            "realised_cvar",
            "estimated_cvar",
            "optimism",
            "max_drawdown",
            "turnover",
        ]
        s = self.summary[cols]
        lines = [
            f"Rolling backtest: window {self.window}, step {self.step}, "
            f"alpha {self.alpha:.3g}, {len(self.returns)} out-of-sample periods",
            "",
            "| rule | " + " | ".join(cols) + " |",
            "|---|" + "---|" * len(cols),
        ]
        for name, row in s.iterrows():
            lines.append(
                f"| {name} | " + " | ".join(f"{v:.4g}" for v in row.to_numpy()) + " |"
            )
        if not self.differences.empty:
            lines += [
                "",
                f"Realised CVaR difference vs {self.reference} (block bootstrap):",
                "",
                "| rule | diff | ci_low | ci_high | p_value |",
                "|---|---|---|---|---|",
            ]
            for name, row in self.differences.iterrows():
                lines.append(
                    f"| {name} | {row['diff']:.4g} | {row['ci_low']:.4g} | "
                    f"{row['ci_high']:.4g} | {row['p_value']:.3g} |"
                )
        if self.findings:
            lines += ["", *[f"- {f}" for f in self.findings]]
        return "\n".join(lines)


def _max_drawdown(r: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float(np.max(1.0 - wealth / peak)) if r.size else 0.0


def _block_indices(t: int, block: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = math.ceil(t / block)
    starts = rng.integers(0, t - block + 1, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
    return idx[:t]


def backtest_cvar(
    returns,
    window: int = 250,
    step: int = 21,
    alpha: float = 0.95,
    strategies: Mapping[str, Strategy] | None = None,
    lower=0.0,
    upper=1.0,
    budget: float = 1.0,
    reference: str = "min_cvar",
    n_boot: int = 1000,
    block: int | None = None,
    seed: int | None = 0,
) -> BacktestResult:
    """Point-in-time rolling re-optimisation backtest.

    At each rebalance row ``i`` (``window, window + step, ...``) every rule
    sees only rows ``[i - window, i)`` and its weights are held (rebalanced to
    constant weights) over rows ``[i, i + step)``.  Nothing after ``i - 1`` is
    used to choose the weights applied at ``i``.

    ``strategies`` maps names to callables ``f(estimation_frame) -> weights``;
    the default compares min-CVaR, min-variance and equal weight under the
    given bounds.  The realised CVaR of each rule is compared with
    ``reference`` by a moving-block bootstrap of the out-of-sample periods
    (paired: the same resampled periods for both rules).
    """
    alpha = _check_alpha(alpha)
    df = _as_frame(returns)
    t, n = df.shape
    if window < 2 or step < 1:
        raise ValueError("window must be >= 2 and step >= 1")
    if t <= window:
        raise ValueError(f"need more than window={window} rows, got {t}")
    strategies = dict(strategies or _default_strategies(alpha, lower, upper, budget))
    if reference not in strategies:
        reference = next(iter(strategies))
    r = df.to_numpy()

    rebal = list(range(window, t, step))
    realised = {k: np.empty(t - window) for k in strategies}
    w_hist = {k: [] for k in strategies}
    est_cvar = {k: [] for k in strategies}
    for i in rebal:
        est = df.iloc[i - window : i]
        hold = r[i : min(i + step, t)]
        for name, fn in strategies.items():
            w = fn(est)
            if isinstance(w, CVaRPortfolio):
                w = w.weights
            if isinstance(w, pd.Series):
                w = w.reindex(df.columns).fillna(0.0).to_numpy()
            w = np.asarray(w, dtype=float)
            if w.shape != (n,):
                raise ValueError(f"strategy {name!r} returned {w.shape} weights")
            w_hist[name].append(w)
            est_cvar[name].append(_var_cvar_losses(-(est.to_numpy() @ w), alpha)[1])
            realised[name][i - window : i - window + hold.shape[0]] = hold @ w

    idx = df.index[window:]
    port = pd.DataFrame(realised, index=idx)
    weights = {
        k: pd.DataFrame(v, index=df.index[rebal], columns=df.columns)
        for k, v in w_hist.items()
    }

    rows = {}
    for name in strategies:
        x = port[name].to_numpy()
        wd = weights[name].to_numpy()
        turnover = (
            float(np.abs(np.diff(wd, axis=0)).sum(axis=1).mean())
            if len(wd) > 1
            else 0.0
        )
        var, cvar = _var_cvar_losses(-x, alpha)
        e_cvar = float(np.mean(est_cvar[name]))
        rows[name] = {
            "mean": float(x.mean()),
            "volatility": float(x.std(ddof=1)),
            "realised_var": var,
            "realised_cvar": cvar,
            "estimated_cvar": e_cvar,
            "optimism": cvar - e_cvar,
            "max_drawdown": _max_drawdown(x),
            "turnover": turnover,
            "worst_loss": float(-x.min()),
        }
    summary = pd.DataFrame(rows).T

    # paired block bootstrap of the realised CVaR difference
    m = len(port)
    block = block or max(1, int(round(m ** (1.0 / 3.0))))
    block = min(block, m)
    rng = np.random.default_rng(seed)
    ref = port[reference].to_numpy()
    diffs_rows = {}
    boot_idx = [_block_indices(m, block, rng) for _ in range(n_boot)] if n_boot else []
    for name in strategies:
        if name == reference:
            continue
        x = port[name].to_numpy()
        d0 = _var_cvar_losses(-x, alpha)[1] - _var_cvar_losses(-ref, alpha)[1]
        if boot_idx:
            bd = np.array(
                [
                    _var_cvar_losses(-x[b], alpha)[1]
                    - _var_cvar_losses(-ref[b], alpha)[1]
                    for b in boot_idx
                ]
            )
            lo_ci, hi_ci = np.quantile(bd, [0.025, 0.975])
            # two-sided p: how often the centred bootstrap is beyond |d0|
            p = float(np.mean(np.abs(bd - bd.mean()) >= abs(d0)))
        else:
            lo_ci = hi_ci = p = np.nan
        diffs_rows[name] = {
            "diff": d0,
            "ci_low": float(lo_ci),
            "ci_high": float(hi_ci),
            "p_value": p,
        }
    differences = pd.DataFrame(
        diffs_rows, index=["diff", "ci_low", "ci_high", "p_value"]
    ).T

    findings = []
    for name, row in summary.iterrows():
        if row["estimated_cvar"] > 0 and row["optimism"] > 0.25 * row["estimated_cvar"]:
            findings.append(
                f"{name}: realised CVaR {row['realised_cvar']:.4g} is "
                f"{row['optimism'] / row['estimated_cvar']:.0%} above the in-sample "
                "estimate (estimation error / regime change)"
            )
    for name, row in differences.iterrows():
        if np.isfinite(row["p_value"]) and row["p_value"] < 0.05:
            better = "higher" if row["diff"] > 0 else "lower"
            findings.append(
                f"{name} has significantly {better} realised CVaR than {reference} "
                f"({row['diff']:+.4g}, p = {row['p_value']:.3g})"
            )
        elif np.isfinite(row["p_value"]):
            findings.append(
                f"{name} vs {reference}: realised CVaR difference {row['diff']:+.4g} "
                f"is not significant (p = {row['p_value']:.3g})"
            )
    return BacktestResult(
        returns=port,
        weights=weights,
        summary=summary,
        differences=differences,
        alpha=alpha,
        window=window,
        step=step,
        reference=reference,
        findings=findings,
    )


# --------------------------------------------------------------------------- #
# Weight stability
# --------------------------------------------------------------------------- #
@dataclass
class StabilityResult:
    """Block-bootstrap distribution of the minimum-CVaR weights."""

    full_sample: CVaRPortfolio
    boot_weights: pd.DataFrame
    summary: pd.DataFrame  # per asset: weight, boot mean/sd/quantiles, P(w>0)
    full_sample_cvar: np.ndarray  # each resampled optimum evaluated on all data
    boot_cvar: np.ndarray  # each resampled optimum on its own resample

    @property
    def cvar_penalty(self) -> float:
        """Mean extra full-sample CVaR of a resampled optimum vs the true one."""
        return float(np.mean(self.full_sample_cvar) - self.full_sample.cvar)

    @property
    def in_sample_optimism(self) -> float:
        """Mean (resample CVaR - full-sample CVaR) of the resampled optima."""
        return float(np.mean(self.boot_cvar - self.full_sample_cvar))


def weight_stability(
    returns,
    alpha: float = 0.95,
    n_boot: int = 200,
    block: int | None = None,
    lower=0.0,
    upper=1.0,
    budget: float = 1.0,
    target_return: float | None = None,
    seed: int | None = 0,
) -> StabilityResult:
    """How much do the min-CVaR weights move under resampling of the scenarios?

    Each replicate re-solves the programme on a moving-block resample
    (preserving volatility clustering).  The result reports per-asset bootstrap
    mean, standard deviation, 5/95% quantiles and the share of replicates
    holding the asset, plus the CVaR that each resampled optimum would have
    had on the full sample (always >= the full-sample optimum).
    """
    df = _as_frame(returns)
    kw = dict(alpha=alpha, lower=lower, upper=upper, budget=budget)
    full = min_cvar_portfolio(df, target_return=target_return, **kw)
    t = df.shape[0]
    block = block or max(1, int(round(t ** (1.0 / 3.0))))
    block = min(block, t)
    rng = np.random.default_rng(seed)
    r = df.to_numpy()
    ws, full_c, own_c = [], [], []
    for _ in range(n_boot):
        b = _block_indices(t, block, rng)
        sample = df.iloc[b]
        try:
            p = min_cvar_portfolio(sample, target_return=target_return, **kw)
        except ValueError:
            continue
        w = p.weights.to_numpy()
        ws.append(w)
        own_c.append(p.cvar)
        full_c.append(_var_cvar_losses(-(r @ w), alpha)[1])
    if not ws:
        raise ValueError("every bootstrap replicate was infeasible")
    bw = pd.DataFrame(ws, columns=df.columns)
    summary = pd.DataFrame(
        {
            "weight": full.weights,
            "boot_mean": bw.mean(),
            "boot_sd": bw.std(ddof=1) if len(bw) > 1 else 0.0,
            "q05": bw.quantile(0.05),
            "q95": bw.quantile(0.95),
            "p_held": (bw.abs() > 1e-6).mean(),
        }
    )
    return StabilityResult(
        full_sample=full,
        boot_weights=bw,
        summary=summary,
        full_sample_cvar=np.asarray(full_c),
        boot_cvar=np.asarray(own_c),
    )


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _ax(ax, figsize=(7, 4.5)):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def frontier_plot(frontier: pd.DataFrame, ax=None, show_assets=None, alpha=None):
    """Expected return vs CVaR for the mean-CVaR and mean-variance frontiers.

    ``show_assets`` may be the return matrix, in which case single-asset points
    are added (``alpha`` defaults to 0.95).
    """
    ax = _ax(ax)
    styles = {
        "min_cvar": ("C0", "-", "mean-CVaR"),
        "min_variance": ("C3", "--", "mean-variance"),
    }
    for method, g in frontier.groupby("method", sort=False):
        c, ls, label = styles.get(method, ("C2", ":", method))
        ax.plot(
            g["cvar"],
            g["expected_return"],
            color=c,
            ls=ls,
            marker="o",
            ms=3,
            label=label,
        )
    if show_assets is not None:
        df = _as_frame(show_assets)
        a = 0.95 if alpha is None else alpha
        for col in df.columns:
            _, cv = _var_cvar_losses(-df[col].to_numpy(), a)
            ax.scatter(cv, df[col].mean(), color="0.4", s=18, zorder=3)
            ax.annotate(
                str(col),
                (cv, df[col].mean()),
                fontsize=8,
                xytext=(3, 3),
                textcoords="offset points",
            )
    ax.set_xlabel("CVaR (expected tail loss)")
    ax.set_ylabel("expected return")
    ax.set_title("Mean-CVaR efficient frontier")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return ax


def frontier_weights_plot(frontier: pd.DataFrame, method: str = "min_cvar", ax=None):
    """Stacked weights along a frontier (transition map)."""
    ax = _ax(ax)
    g = frontier[frontier["method"] == method]
    wcols = [c for c in frontier.columns if c.startswith("w_")]
    x = g["cvar"].to_numpy()
    w = g[wcols].to_numpy().T
    pos = np.clip(w, 0, None)
    ax.stackplot(x, pos, labels=[c[2:] for c in wcols], alpha=0.85)
    if (w < -1e-9).any():
        ax.stackplot(x, np.clip(w, None, 0), alpha=0.85)
    ax.set_xlabel("CVaR")
    ax.set_ylabel("weight")
    ax.set_title(f"Weights along the {method.replace('_', '-')} frontier")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=2)
    return ax


def loss_distribution_plot(
    returns, portfolios: Mapping[str, object], alpha: float = 0.95, ax=None, bins=50
):
    """Overlaid portfolio loss histograms with VaR and CVaR markers."""
    ax = _ax(ax)
    df = _as_frame(returns)
    for i, (name, w) in enumerate(portfolios.items()):
        if isinstance(w, CVaRPortfolio):
            w = w.weights
        if isinstance(w, pd.Series):
            w = w.reindex(df.columns).fillna(0.0).to_numpy()
        loss = -(df.to_numpy() @ np.asarray(w, dtype=float))
        var, cvar = _var_cvar_losses(loss, alpha)
        c = f"C{i}"
        ax.hist(loss, bins=bins, histtype="step", density=True, color=c, label=name)
        ax.axvline(var, color=c, ls=":", lw=1)
        ax.axvline(cvar, color=c, ls="--", lw=1.2)
    ax.set_xlabel("loss")
    ax.set_ylabel("density")
    ax.set_title(f"Loss distributions (dotted VaR, dashed CVaR, alpha={alpha:.3g})")
    ax.legend(frameon=False)
    return ax


def backtest_plot(result: BacktestResult, ax=None):
    """Realised vs estimated CVaR per rule, with cumulative wealth inset."""
    ax = _ax(ax)
    s = result.summary
    x = np.arange(len(s))
    ax.bar(
        x - 0.2, s["estimated_cvar"], 0.4, label="estimated (in-sample)", color="0.7"
    )
    ax.bar(
        x + 0.2, s["realised_cvar"], 0.4, label="realised (out-of-sample)", color="C0"
    )
    for name, row in result.differences.iterrows():
        j = list(s.index).index(name)
        ref = s.loc[result.reference, "realised_cvar"]
        ax.errorbar(
            j + 0.2,
            row["diff"] + ref,
            yerr=[[row["diff"] - row["ci_low"]], [row["ci_high"] - row["diff"]]],
            color="k",
            capsize=3,
            lw=1,
        )
    ax.set_xticks(x, s.index, rotation=15)
    ax.set_ylabel("CVaR")
    ax.set_title("Point-in-time backtest: estimated vs realised CVaR")
    top = float(np.nanmax(s[["estimated_cvar", "realised_cvar"]].to_numpy()))
    if not result.differences.empty:
        top = max(
            top,
            float(
                result.differences["ci_high"].max()
                + s.loc[result.reference, "realised_cvar"]
            ),
        )
    ax.set_ylim(0, top * 1.75)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    inset = ax.inset_axes([0.58, 0.66, 0.4, 0.3])
    (1.0 + result.returns).cumprod().plot(ax=inset, lw=0.8, legend=False)
    inset.legend(fontsize=5, frameon=False, loc="upper left")
    inset.set_title("wealth", fontsize=7)
    inset.tick_params(labelsize=6)
    inset.set_xlabel("")
    return ax


def weight_stability_plot(result: StabilityResult, ax=None):
    """Full-sample min-CVaR weights with bootstrap 5-95% ranges."""
    ax = _ax(ax)
    s = result.summary
    x = np.arange(len(s))
    ax.bar(x, s["weight"], color="C0", alpha=0.7, label="full sample")
    ax.errorbar(
        x,
        s["boot_mean"],
        yerr=[s["boot_mean"] - s["q05"], s["q95"] - s["boot_mean"]],
        fmt="o",
        color="k",
        capsize=3,
        label="bootstrap mean, 5-95%",
    )
    ax.set_xticks(x, s.index, rotation=30, ha="right")
    ax.set_ylabel("weight")
    ax.set_title(f"Min-CVaR weight stability (CVaR penalty {result.cvar_penalty:.3g})")
    ax.legend(frameon=False, fontsize=8)
    return ax


def cvaropt_dashboard(
    returns,
    alpha: float = 0.95,
    window: int | None = None,
    step: int = 21,
    n_points: int = 12,
    n_boot: int = 100,
    lower=0.0,
    upper=1.0,
    seed: int | None = 0,
):
    """Frontier, weight map, loss distributions and backtest on one figure."""
    df = _as_frame(returns)
    window = window or max(20, df.shape[0] // 3)
    kw = dict(alpha=alpha, lower=lower, upper=upper)
    front = cvar_frontier(df, n_points=n_points, **kw)
    mc = min_cvar_portfolio(df, **kw)
    mv = min_variance_portfolio(df, **kw)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    frontier_plot(front, ax=axes[0, 0], show_assets=df, alpha=alpha)
    frontier_weights_plot(front, ax=axes[0, 1])
    loss_distribution_plot(
        df, {"min CVaR": mc, "min variance": mv}, alpha=alpha, ax=axes[1, 0]
    )
    bt = backtest_cvar(df, window=window, step=step, n_boot=n_boot, seed=seed, **kw)
    backtest_plot(bt, ax=axes[1, 1])
    fig.tight_layout()
    return fig, axes
