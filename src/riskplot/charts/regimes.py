"""Markov-switching volatility regimes and charts.

A single volatility number hides the fact that markets alternate between calm
stretches and turbulent ones.  This module fits a hidden Markov model with
Gaussian emissions (a Hamilton 1989 Markov-switching model) to a return series
and answers: which regime are we in *now*, how persistent is it, what does
risk look like inside each regime, and what does the regime mix imply for
next period's VaR?

Model
-----
Returns ``r_t`` are drawn from regime ``s_t in {0..K-1}``::

    r_t | s_t = k  ~  N(mu_k, sigma_k^2)
    P(s_t = j | s_{t-1} = i) = P_ij

Parameters are estimated by maximum likelihood with the EM (Baum-Welch)
algorithm from several starts.  Regimes are **labelled by volatility**, so
regime 0 is always the calmest and regime K-1 the most turbulent; this keeps
labels stable across refits.

Filtered vs smoothed
--------------------
- *Filtered* probabilities ``P(s_t | r_1..r_t)`` use only data up to ``t``.
  With fixed parameters they are point in time: appending future returns
  never changes them.
- *Smoothed* probabilities ``P(s_t | r_1..r_T)`` use the whole sample.  They
  are better for describing history but look ahead, so never trade on them.
- :func:`point_in_time_regimes` goes one step further and re-estimates the
  parameters on an expanding window, so neither the probabilities nor the
  parameters behind them see the future.

Main entry points
-----------------
- :func:`fit_regimes` -> :class:`RegimeFit` (parameters, filtered/smoothed/
  predicted probabilities, summary table, expected durations, stationary
  mix, h-step regime forecast, one-step mixture VaR/ES).
- :func:`regime_probabilities` - filter/smooth new data with fixed parameters.
- :func:`select_n_regimes` - log-likelihood / AIC / BIC for K = 1..max.
- :func:`regime_episodes` - one row per classified regime spell.
- :func:`regime_conditional_stats` - probability-weighted mean, volatility
  and correlation of other assets inside each regime.
- :func:`point_in_time_regimes` - expanding-window refits, no look-ahead.
- :func:`simulate_regimes` - simulate a Markov-switching return series.
- Plots: :func:`regime_probability_plot`, :func:`regime_shaded_plot`,
  :func:`regime_density_plot`, :func:`regime_dashboard`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "PointInTimeRegimes",
    "RegimeFit",
    "fit_regimes",
    "point_in_time_regimes",
    "regime_conditional_stats",
    "regime_dashboard",
    "regime_density_plot",
    "regime_episodes",
    "regime_probabilities",
    "regime_probability_plot",
    "regime_shaded_plot",
    "select_n_regimes",
    "simulate_regimes",
]

_LOG_2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _as_series(returns) -> pd.Series:
    """Coerce input to a float Series, dropping missing values."""
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError(
                "returns must be one series; got a DataFrame with several columns"
            )
        returns = returns.iloc[:, 0]
    if isinstance(returns, pd.Series):
        s = pd.to_numeric(returns, errors="coerce").astype(float)
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim != 1:
            raise ValueError("returns must be one-dimensional")
        s = pd.Series(arr)
    if np.isinf(s.to_numpy()).any():
        raise ValueError("returns contain infinite values")
    return s.dropna()


def _regime_names(k: int) -> list[str]:
    if k == 1:
        return ["regime 0"]
    if k == 2:
        return ["calm", "turbulent"]
    if k == 3:
        return ["calm", "normal", "turbulent"]
    return [f"regime {i}" for i in range(k)]


# ---------------------------------------------------------------------------
# core HMM recursions
# ---------------------------------------------------------------------------


def _log_emissions(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    z = (x[:, None] - mu[None, :]) / sigma[None, :]
    return -0.5 * (_LOG_2PI + z * z) - np.log(sigma)[None, :]


def _forward(logb: np.ndarray, P: np.ndarray, pi: np.ndarray):
    """Scaled forward pass.

    Returns filtered probs, predicted (prior) probs, per-step scale factors
    of the row-normalised emissions, and the log-likelihood.
    """
    T, K = logb.shape
    m = logb.max(axis=1)
    b = np.exp(logb - m[:, None])
    filt = np.empty((T, K))
    pred = np.empty((T, K))
    c = np.empty(T)
    prior = pi
    for t in range(T):
        pred[t] = prior
        a = prior * b[t]
        c[t] = a.sum()
        if c[t] <= 0 or not np.isfinite(c[t]):
            # every regime gives zero density (extreme outlier): fall back to
            # the prior rather than dividing by zero
            a = prior.copy()
            c[t] = np.finfo(float).tiny
        filt[t] = a / a.sum()
        prior = filt[t] @ P
    loglik = float(np.sum(np.log(c) + m))
    return filt, pred, b, c, loglik


def _backward(b: np.ndarray, c: np.ndarray, P: np.ndarray, filt: np.ndarray):
    T, K = b.shape
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        beta[t] = P @ (b[t + 1] * beta[t + 1]) / c[t + 1]
        s = beta[t].sum()
        if s > 0 and np.isfinite(s):
            # renormalise for numerical safety; gamma is renormalised anyway
            beta[t] /= s / K
    gamma = filt * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    return beta, gamma


def _expected_transitions(filt, b, beta, P):
    # xi_t(i, j) proportional to filt_t(i) P_ij b_{t+1}(j) beta_{t+1}(j)
    w = b[1:] * beta[1:]  # (T-1, K)
    xi = filt[:-1, :, None] * P[None, :, :] * w[:, None, :]
    xi /= xi.sum(axis=(1, 2), keepdims=True)
    return xi.sum(axis=0)


def _stationary(P: np.ndarray) -> np.ndarray:
    K = P.shape[0]
    if K == 1:
        return np.ones(1)
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    rhs = np.zeros(K + 1)
    rhs[-1] = 1.0
    v, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    v = np.clip(v, 0.0, None)
    return v / v.sum()


def _em(x, mu, sigma, P, pi, *, switching_mean, max_iter, tol, var_floor):
    prev = -np.inf
    history = []
    converged = False
    n_iter = 0
    K = len(mu)
    for n_iter in range(1, max_iter + 1):
        logb = _log_emissions(x, mu, sigma)
        filt, _, b, c, ll = _forward(logb, P, pi)
        history.append(ll)
        beta, gamma = _backward(b, c, P, filt)
        # M step
        pi = np.clip(gamma[0], 1e-12, None)
        pi = pi / pi.sum()
        if K > 1:
            n_ij = _expected_transitions(filt, b, beta, P)
            P = n_ij + 1e-12
            P = P / P.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0) + 1e-300
        if switching_mean:
            mu = (gamma * x[:, None]).sum(axis=0) / w
        else:
            mu = np.full(K, x.mean())
        var = (gamma * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / w
        sigma = np.sqrt(np.maximum(var, var_floor))
        if abs(ll - prev) < tol * (1.0 + abs(ll)):
            converged = True
            break
        prev = ll
    logb = _log_emissions(x, mu, sigma)
    *_, ll = _forward(logb, P, pi)
    return mu, sigma, P, pi, ll, converged, n_iter, history


# ---------------------------------------------------------------------------
# result object
# ---------------------------------------------------------------------------


@dataclass
class RegimeFit:
    """A fitted Gaussian Markov-switching model.

    Regimes are ordered by volatility (``sigma[0]`` smallest).  Probability
    frames have one column per regime name and the input's index.
    """

    means: np.ndarray
    sigmas: np.ndarray
    transition: np.ndarray
    initial: np.ndarray
    loglik: float
    n_obs: int
    n_params: int
    converged: bool
    n_iter: int
    filtered: pd.DataFrame
    smoothed: pd.DataFrame
    predicted: pd.DataFrame
    returns: pd.Series
    periods_per_year: int = 252
    switching_mean: bool = True
    loglik_history: list = field(default_factory=list, repr=False)

    # -- basic quantities --------------------------------------------------

    @property
    def n_regimes(self) -> int:
        return len(self.means)

    @property
    def names(self) -> list[str]:
        return list(self.filtered.columns)

    @property
    def aic(self) -> float:
        return -2.0 * self.loglik + 2.0 * self.n_params

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + np.log(self.n_obs) * self.n_params

    @property
    def stationary(self) -> pd.Series:
        """Long-run share of time in each regime implied by ``transition``."""
        return pd.Series(_stationary(self.transition), index=self.names)

    @property
    def expected_durations(self) -> pd.Series:
        """Expected spell length in periods, ``1 / (1 - P_kk)``."""
        stay = np.diag(self.transition)
        with np.errstate(divide="ignore"):
            d = np.where(stay < 1.0, 1.0 / (1.0 - stay), np.inf)
        return pd.Series(d, index=self.names)

    @property
    def current_regime(self) -> str:
        """Most likely regime at the last observation (filtered, point in time)."""
        return str(self.filtered.iloc[-1].idxmax())

    @property
    def current_probabilities(self) -> pd.Series:
        return self.filtered.iloc[-1].copy()

    def classify(self, prob: str = "smoothed") -> pd.Series:
        """Most likely regime per period from filtered or smoothed probabilities."""
        return _prob_frame(self, prob).idxmax(axis=1)

    def transition_frame(self) -> pd.DataFrame:
        """Transition matrix labelled ``from`` (rows) x ``to`` (columns)."""
        df = pd.DataFrame(self.transition, index=self.names, columns=self.names)
        df.index.name = "from"
        df.columns.name = "to"
        return df

    def summary(self) -> pd.DataFrame:
        """One row per regime: per-period and annualised mean/vol, persistence,
        expected duration, long-run share and realised share of time."""
        ppy = self.periods_per_year
        cls = self.classify("smoothed")
        share = cls.value_counts(normalize=True).reindex(self.names).fillna(0.0)
        df = pd.DataFrame(
            {
                "mean": self.means,
                "vol": self.sigmas,
                "ann_mean": self.means * ppy,
                "ann_vol": self.sigmas * np.sqrt(ppy),
                "persistence": np.diag(self.transition),
                "expected_duration": self.expected_durations.to_numpy(),
                "stationary_share": self.stationary.to_numpy(),
                "smoothed_share": share.to_numpy(),
                "current_prob": self.current_probabilities.to_numpy(),
            },
            index=self.names,
        )
        df.index.name = "regime"
        return df

    # -- forecasting -------------------------------------------------------

    def forecast(self, horizon: int = 21) -> pd.DataFrame:
        """Regime probabilities 1..``horizon`` steps ahead from the last filtered
        state, with the implied mixture mean and volatility per step."""
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        p = self.filtered.iloc[-1].to_numpy()
        rows = []
        for _h in range(horizon):
            p = p @ self.transition
            m = float(p @ self.means)
            v = float(p @ (self.sigmas**2 + self.means**2) - m * m)
            rows.append(np.concatenate([p, [m, np.sqrt(max(v, 0.0))]]))
        df = pd.DataFrame(rows, columns=self.names + ["mean", "vol"])
        df.index = pd.RangeIndex(1, horizon + 1, name="horizon")
        return df

    def mixture_var(self, alpha: float = 0.99, probabilities=None) -> dict:
        """One-step-ahead VaR and ES of the Gaussian mixture implied by the
        regime probabilities for next period (losses positive).

        By default uses the one-step forecast from the last filtered state.
        """
        if not 0.5 < alpha < 1.0:
            raise ValueError("alpha must be in (0.5, 1)")
        if probabilities is None:
            w = self.filtered.iloc[-1].to_numpy() @ self.transition
        else:
            w = np.asarray(probabilities, dtype=float)
            w = w / w.sum()
        return _mixture_var_es(w, self.means, self.sigmas, alpha)


def _mixture_var_es(w, mu, sigma, alpha):
    q = 1.0 - alpha

    def cdf(x):
        return float(np.sum(w * stats.norm.cdf((x - mu) / sigma))) - q

    lo = float(np.min(mu - 12 * sigma))
    hi = float(np.max(mu + 12 * sigma))
    x_q = optimize.brentq(cdf, lo, hi, xtol=1e-14)
    # E[r | r <= x_q] for each component, weighted by its tail mass
    z = (x_q - mu) / sigma
    tail_mass = w * stats.norm.cdf(z)
    partial = w * (mu * stats.norm.cdf(z) - sigma * stats.norm.pdf(z))
    es = -float(partial.sum() / tail_mass.sum())
    gauss_mean = float(w @ mu)
    gauss_sd = float(np.sqrt(w @ (sigma**2 + mu**2) - gauss_mean**2))
    gauss_var = -float(gauss_mean + gauss_sd * stats.norm.ppf(q))
    return {
        "alpha": alpha,
        "var": -x_q,
        "es": es,
        "gaussian_var": gauss_var,
        "weights": dict(zip(_regime_names(len(w)), map(float, w))),
    }


def _prob_frame(fit: RegimeFit, prob: str) -> pd.DataFrame:
    if prob == "smoothed":
        return fit.smoothed
    if prob == "filtered":
        return fit.filtered
    if prob == "predicted":
        return fit.predicted
    raise ValueError("prob must be 'filtered', 'smoothed' or 'predicted'")


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------


def _n_params(k: int, switching_mean: bool) -> int:
    return k * (k - 1) + k + (k if switching_mean else 1) + (k - 1)


def _starts(x, k, n_init, rng):
    sd = x.std()
    mean = x.mean()
    out = []
    # deterministic start: spread vols around the sample sd, sticky regimes
    sig = sd * np.linspace(0.5, 1.8, k) if k > 1 else np.array([sd])
    P = np.full((k, k), 0.05 / max(k - 1, 1)) if k > 1 else np.ones((1, 1))
    if k > 1:
        np.fill_diagonal(P, 0.95)
    out.append((np.full(k, mean), sig, P, np.full(k, 1.0 / k)))
    # quantile start on |x|: rolling-vol buckets
    if k > 1:
        roll = pd.Series(x).rolling(min(21, max(len(x) // 10, 2)), min_periods=1).std()
        roll = roll.bfill().fillna(sd).to_numpy()
        edges = np.quantile(roll, np.linspace(0, 1, k + 1))
        lab = np.clip(np.searchsorted(edges, roll, side="right") - 1, 0, k - 1)
        mu0 = np.array(
            [x[lab == i].mean() if (lab == i).sum() > 1 else mean for i in range(k)]
        )
        sg0 = np.array(
            [x[lab == i].std() if (lab == i).sum() > 1 else sd for i in range(k)]
        )
        sg0 = np.where(np.isfinite(sg0) & (sg0 > 0), sg0, sd)
        out.append((mu0, sg0, P.copy(), np.full(k, 1.0 / k)))
    for _ in range(max(n_init - len(out), 0)):
        sg = np.sort(sd * np.exp(rng.uniform(-1.0, 1.0, k)))
        mu_r = mean + rng.normal(0, 0.5, k) * sd / np.sqrt(max(len(x), 1)) * 5
        if k > 1:
            stay = rng.uniform(0.7, 0.995, k)
            Pr = np.empty((k, k))
            for i in range(k):
                off = rng.dirichlet(np.ones(k - 1)) * (1 - stay[i])
                Pr[i] = np.insert(off, i, stay[i])
        else:
            Pr = np.ones((1, 1))
        out.append((mu_r, sg, Pr, rng.dirichlet(np.ones(k))))
    return out


def fit_regimes(
    returns,
    n_regimes: int = 2,
    *,
    switching_mean: bool = True,
    n_init: int = 8,
    max_iter: int = 500,
    tol: float = 1e-9,
    random_state=0,
    periods_per_year: int = 252,
    init: RegimeFit | dict | None = None,
) -> RegimeFit:
    """Fit a Gaussian Markov-switching (hidden Markov) model by EM.

    Parameters
    ----------
    returns:
        Periodic returns (Series, 1-column DataFrame or array).  NaNs are
        dropped.
    n_regimes:
        Number of hidden regimes ``K`` (1 gives a plain normal fit).
    switching_mean:
        If False, all regimes share one mean (pure volatility switching).
    n_init:
        Number of EM starts; the highest likelihood wins.
    init:
        Optional warm start: a previous :class:`RegimeFit` or a dict with
        ``means``, ``sigmas``, ``transition`` (and optionally ``initial``).
        It is tried in addition to the ``n_init`` starts.
    """
    s = _as_series(returns)
    k = int(n_regimes)
    if k < 1:
        raise ValueError("n_regimes must be >= 1")
    x = s.to_numpy()
    min_obs = max(10 * k, 20)
    if len(x) < min_obs:
        raise ValueError(
            f"need at least {min_obs} non-missing returns for {k} regimes; got {len(x)}"
        )
    if not np.isfinite(x.std()) or x.std() == 0:
        raise ValueError("returns have zero variance; regimes are not identified")
    rng = np.random.default_rng(random_state)
    starts = _starts(x, k, n_init, rng)
    if init is not None:
        if isinstance(init, RegimeFit):
            init = {
                "means": init.means,
                "sigmas": init.sigmas,
                "transition": init.transition,
                "initial": init.initial,
            }
        if len(init["means"]) != k:
            raise ValueError("init has a different number of regimes")
        starts.insert(
            0,
            (
                np.asarray(init["means"], float),
                np.asarray(init["sigmas"], float),
                np.asarray(init["transition"], float),
                np.asarray(init.get("initial", np.full(k, 1.0 / k)), float),
            ),
        )
    var_floor = max(x.var() * 1e-4, 1e-16)
    best = None
    for mu, sg, P, pi in starts:
        res = _em(
            x,
            mu.copy(),
            sg.copy(),
            P.copy(),
            pi.copy(),
            switching_mean=switching_mean,
            max_iter=max_iter,
            tol=tol,
            var_floor=var_floor,
        )
        if best is None or res[4] > best[4] + 1e-10:
            best = res
    mu, sigma, P, pi, ll, converged, n_iter, history = best
    order = np.argsort(sigma, kind="stable")
    mu, sigma, pi = mu[order], sigma[order], pi[order]
    P = P[np.ix_(order, order)]
    names = _regime_names(k)
    filt, pred, smooth, ll = _filter_smooth(x, mu, sigma, P, pi)
    idx = s.index
    return RegimeFit(
        means=mu,
        sigmas=sigma,
        transition=P,
        initial=pi,
        loglik=ll,
        n_obs=len(x),
        n_params=_n_params(k, switching_mean),
        converged=bool(converged),
        n_iter=int(n_iter),
        filtered=pd.DataFrame(filt, index=idx, columns=names),
        smoothed=pd.DataFrame(smooth, index=idx, columns=names),
        predicted=pd.DataFrame(pred, index=idx, columns=names),
        returns=s,
        periods_per_year=periods_per_year,
        switching_mean=switching_mean,
        loglik_history=history,
    )


def _filter_smooth(x, mu, sigma, P, pi):
    logb = _log_emissions(x, mu, sigma)
    filt, pred, b, c, ll = _forward(logb, P, pi)
    _, gamma = _backward(b, c, P, filt)
    return filt, pred, gamma, ll


def regime_probabilities(returns, fit: RegimeFit, *, initial=None) -> dict:
    """Run the filter and smoother on ``returns`` with ``fit``'s parameters fixed.

    Useful to apply a model estimated on one window to new data.  The filter
    starts from ``initial`` (default: the fit's stationary distribution).
    Returns ``{"filtered", "smoothed", "predicted", "loglik"}``.
    """
    s = _as_series(returns)
    if len(s) == 0:
        raise ValueError("returns are empty")
    pi = _stationary(fit.transition) if initial is None else np.asarray(initial, float)
    filt, pred, smooth, ll = _filter_smooth(
        s.to_numpy(), fit.means, fit.sigmas, fit.transition, pi
    )
    names = fit.names
    return {
        "filtered": pd.DataFrame(filt, index=s.index, columns=names),
        "smoothed": pd.DataFrame(smooth, index=s.index, columns=names),
        "predicted": pd.DataFrame(pred, index=s.index, columns=names),
        "loglik": ll,
    }


def select_n_regimes(returns, max_regimes: int = 3, **fit_kw) -> pd.DataFrame:
    """Fit K = 1..``max_regimes`` and tabulate log-likelihood, AIC and BIC.

    The ``best_bic`` column marks the lowest-BIC model.  BIC is the usual
    choice: likelihood-ratio tests are non-standard for regime counts because
    the extra regime's parameters are unidentified under the null.
    """
    rows = []
    for k in range(1, int(max_regimes) + 1):
        f = fit_regimes(returns, k, **fit_kw)
        rows.append(
            {
                "n_regimes": k,
                "loglik": f.loglik,
                "n_params": f.n_params,
                "aic": f.aic,
                "bic": f.bic,
                "converged": f.converged,
                "min_expected_duration": float(f.expected_durations.min()),
            }
        )
    df = pd.DataFrame(rows).set_index("n_regimes")
    df["best_bic"] = df["bic"] == df["bic"].min()
    return df


# ---------------------------------------------------------------------------
# derived tables
# ---------------------------------------------------------------------------


def regime_episodes(
    fit: RegimeFit, prob: str = "smoothed", min_length: int = 1
) -> pd.DataFrame:
    """One row per spell of consecutive periods classified into the same regime.

    Columns: ``regime``, ``start``, ``end``, ``length``, ``mean_prob``,
    ``cum_return`` (compounded simple return over the spell), ``ann_vol``
    (realised), ``ongoing`` (spell still open at the last observation).
    """
    probs = _prob_frame(fit, prob)
    lab = probs.to_numpy().argmax(axis=1)
    r = fit.returns.to_numpy()
    idx = probs.index
    names = fit.names
    rows = []
    start = 0
    n = len(lab)
    for t in range(1, n + 1):
        if t == n or lab[t] != lab[start]:
            seg = slice(start, t)
            k = lab[start]
            length = t - start
            if length >= min_length:
                rr = r[seg]
                rows.append(
                    {
                        "regime": names[k],
                        "start": idx[start],
                        "end": idx[t - 1],
                        "length": length,
                        "mean_prob": float(probs.iloc[seg, k].mean()),
                        "cum_return": float(np.prod(1.0 + rr) - 1.0),
                        "ann_vol": (
                            float(rr.std(ddof=1) * np.sqrt(fit.periods_per_year))
                            if length > 1
                            else np.nan
                        ),
                        "ongoing": t == n,
                    }
                )
            start = t
    return pd.DataFrame(
        rows,
        columns=[
            "regime",
            "start",
            "end",
            "length",
            "mean_prob",
            "cum_return",
            "ann_vol",
            "ongoing",
        ],
    )


def regime_conditional_stats(fit: RegimeFit, assets, prob: str = "smoothed") -> dict:
    """Probability-weighted statistics of other assets inside each regime.

    ``assets`` is a DataFrame of returns aligned to the fit's index (rows
    missing from it are ignored).  Each period counts towards regime ``k``
    with weight ``P(s_t = k)``, so uncertain periods are split rather than
    forced into one regime.

    Returns ``{"mean", "vol", "corr", "effective_n"}``: annualised mean and
    vol frames (regime x asset), a dict of correlation matrices per regime,
    and the effective number of periods per regime (sum of weights).
    """
    if not isinstance(assets, pd.DataFrame):
        assets = pd.DataFrame(assets)
    probs = _prob_frame(fit, prob)
    joined = assets.join(probs, how="inner", rsuffix="__p")
    joined = joined.dropna()
    if joined.empty:
        raise ValueError("assets share no non-missing dates with the regime fit")
    X = joined[assets.columns].to_numpy(dtype=float)
    W = joined[
        [c if c not in assets.columns else c + "__p" for c in probs.columns]
    ].to_numpy()
    ppy = fit.periods_per_year
    means, vols, corrs, eff = {}, {}, {}, {}
    for j, name in enumerate(fit.names):
        w = W[:, j]
        sw = w.sum()
        eff[name] = float(sw)
        if sw <= 1e-12:
            means[name] = pd.Series(np.nan, index=assets.columns)
            vols[name] = pd.Series(np.nan, index=assets.columns)
            corrs[name] = pd.DataFrame(
                np.nan, index=assets.columns, columns=assets.columns
            )
            continue
        m = (w[:, None] * X).sum(axis=0) / sw
        D = X - m
        # reliability-weights unbiased covariance
        denom = sw - (w**2).sum() / sw
        cov = (w[:, None] * D).T @ D / (denom if denom > 0 else sw)
        sd = np.sqrt(np.diag(cov))
        with np.errstate(invalid="ignore", divide="ignore"):
            cr = cov / np.outer(sd, sd)
        means[name] = pd.Series(m * ppy, index=assets.columns)
        vols[name] = pd.Series(sd * np.sqrt(ppy), index=assets.columns)
        corrs[name] = pd.DataFrame(cr, index=assets.columns, columns=assets.columns)
    mean_df = pd.DataFrame(means).T
    vol_df = pd.DataFrame(vols).T
    mean_df.index.name = vol_df.index.name = "regime"
    return {
        "mean": mean_df,
        "vol": vol_df,
        "corr": corrs,
        "effective_n": pd.Series(eff),
    }


# ---------------------------------------------------------------------------
# point in time
# ---------------------------------------------------------------------------


@dataclass
class PointInTimeRegimes:
    """Expanding-window regime estimates with no look-ahead.

    ``probabilities`` holds, for each date, the filtered regime probabilities
    computed with parameters estimated only from data up to the most recent
    refit date at or before it.  ``params`` has one row per refit.
    """

    probabilities: pd.DataFrame
    params: pd.DataFrame
    min_obs: int
    refit_every: int

    def classify(self) -> pd.Series:
        return self.probabilities.dropna().idxmax(axis=1)


def point_in_time_regimes(
    returns,
    n_regimes: int = 2,
    *,
    min_obs: int = 252,
    refit_every: int = 21,
    **fit_kw,
) -> PointInTimeRegimes:
    """Re-estimate the regime model on an expanding window.

    The model is refit every ``refit_every`` observations once ``min_obs``
    returns are available.  Between refits, the filter keeps running with the
    last parameters, so each date's probability uses only returns and
    parameter estimates available at that date.  Each refit warm-starts from
    the previous parameters (and still tries ``n_init`` fresh starts).
    """
    s = _as_series(returns)
    n = len(s)
    if min_obs > n:
        raise ValueError(f"min_obs={min_obs} exceeds the {n} available returns")
    if refit_every < 1:
        raise ValueError("refit_every must be >= 1")
    fit_kw.setdefault("n_init", 3)
    names = _regime_names(n_regimes)
    out = np.full((n, n_regimes), np.nan)
    rows = []
    x = s.to_numpy()
    prev = None
    for end in range(min_obs, n + 1, refit_every):
        f = fit_regimes(s.iloc[:end], n_regimes, init=prev, **fit_kw)
        prev = f
        stop = min(end + refit_every, n + 1)
        # filter through the next block with these parameters, starting from
        # the fit's own initial state so in-sample filtered values match
        filt, *_ = _filter_smooth(
            x[: stop - 1], f.means, f.sigmas, f.transition, f.initial
        )
        out[end - 1 : stop - 1] = filt[end - 1 : stop - 1]
        row = {"date": s.index[end - 1], "n_obs": end, "loglik": f.loglik}
        for i, nm in enumerate(names):
            row[f"mean_{nm}"] = f.means[i]
            row[f"vol_{nm}"] = f.sigmas[i]
            row[f"stay_{nm}"] = f.transition[i, i]
        rows.append(row)
    probs = pd.DataFrame(out, index=s.index, columns=names)
    params = pd.DataFrame(rows).set_index("date")
    return PointInTimeRegimes(probs, params, int(min_obs), int(refit_every))


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------


def simulate_regimes(
    n: int,
    means,
    sigmas,
    transition,
    *,
    initial=None,
    random_state=None,
    index=None,
) -> pd.DataFrame:
    """Simulate a Markov-switching Gaussian return series.

    Returns a DataFrame with ``returns`` and the true ``regime`` (int).
    """
    mu = np.asarray(means, float)
    sg = np.asarray(sigmas, float)
    P = np.asarray(transition, float)
    k = len(mu)
    if sg.shape != (k,) or P.shape != (k, k):
        raise ValueError("means, sigmas and transition shapes disagree")
    if np.any(sg <= 0):
        raise ValueError("sigmas must be positive")
    if not np.allclose(P.sum(axis=1), 1.0) or np.any(P < 0):
        raise ValueError("transition rows must be probabilities summing to 1")
    rng = np.random.default_rng(random_state)
    p0 = _stationary(P) if initial is None else np.asarray(initial, float)
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(k, p=p0)
    u = rng.random(n)
    cum = np.cumsum(P, axis=1)
    for t in range(1, n):
        states[t] = min(
            int(np.searchsorted(cum[states[t - 1]], u[t], side="right")), k - 1
        )
    r = mu[states] + sg[states] * rng.standard_normal(n)
    return pd.DataFrame({"returns": r, "regime": states}, index=index)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

_REGIME_COLORS = ["#2a9d8f", "#e9c46a", "#e76f51", "#6d597a", "#264653"]


def _colors(k: int) -> list[str]:
    if k == 2:
        return [_REGIME_COLORS[0], _REGIME_COLORS[2]]
    return [_REGIME_COLORS[i % len(_REGIME_COLORS)] for i in range(k)]


def regime_probability_plot(
    fit: RegimeFit, *, ax=None, show_filtered: bool = True, title=None
):
    """Stacked smoothed regime probabilities, with filtered (point-in-time)
    probability of the most turbulent regime overlaid as a line."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 3.5))
    sm = fit.smoothed
    cols = _colors(fit.n_regimes)
    x = sm.index
    ax.stackplot(
        x,
        *[sm[c].to_numpy() for c in sm.columns],
        labels=[f"{c} (smoothed)" for c in sm.columns],
        colors=cols,
        alpha=0.55,
        linewidth=0,
    )
    if show_filtered and fit.n_regimes > 1:
        top = fit.names[-1]
        ax.plot(
            x,
            fit.filtered[top].to_numpy(),
            color="black",
            lw=0.9,
            label=f"P({top}) filtered",
        )
    ax.set_ylim(0, 1)
    ax.set_ylabel("probability")
    ax.set_title(title or "Regime probabilities")
    ax.legend(loc="upper left", fontsize=8, ncol=fit.n_regimes + 1, framealpha=0.9)
    ax.margins(x=0)
    return ax


def regime_shaded_plot(
    fit: RegimeFit, *, prob: str = "smoothed", ax=None, log=False, title=None
):
    """Cumulative wealth (from the fitted returns) with the background shaded
    by the most likely regime."""
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 4))
    r = fit.returns
    wealth = (1.0 + r).cumprod()
    x = np.arange(len(r)) if not isinstance(r.index, pd.DatetimeIndex) else r.index
    ax.plot(x, wealth.to_numpy(), color="black", lw=1.0, label="wealth")
    eps = regime_episodes(fit, prob)
    cols = dict(zip(fit.names, _colors(fit.n_regimes)))
    pos = {v: i for i, v in enumerate(r.index)}
    seen = set()
    for _, e in eps.iterrows():
        a, b = pos[e["start"]], pos[e["end"]]
        xa = x[a]
        xb = x[min(b + 1, len(x) - 1)]
        lab = e["regime"] if e["regime"] not in seen else None
        seen.add(e["regime"])
        ax.axvspan(xa, xb, color=cols[e["regime"]], alpha=0.25, lw=0, label=lab)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel("wealth")
    ax.set_title(title or f"Wealth by regime ({prob})")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.margins(x=0)
    return ax


def regime_density_plot(fit: RegimeFit, *, ax=None, bins: int = 60, title=None):
    """Histogram of returns with each regime's weighted normal density and
    the mixture density overlaid."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    r = fit.returns.to_numpy()
    ax.hist(
        r, bins=bins, density=True, color="#cccccc", edgecolor="white", label="returns"
    )
    grid = np.linspace(r.min(), r.max(), 400)
    w = fit.stationary.to_numpy()
    total = np.zeros_like(grid)
    for i, (nm, c) in enumerate(zip(fit.names, _colors(fit.n_regimes))):
        d = w[i] * stats.norm.pdf(grid, fit.means[i], fit.sigmas[i])
        total += d
        ax.plot(grid, d, color=c, lw=1.5, label=f"{nm} (w={w[i]:.2f})")
    ax.plot(grid, total, color="black", lw=1.2, ls="--", label="mixture")
    norm = stats.norm.pdf(grid, r.mean(), r.std())
    ax.plot(grid, norm, color="grey", lw=1.0, ls=":", label="single normal")
    ax.set_title(title or "Return density by regime")
    ax.legend(fontsize=8, frameon=False)
    return ax


def regime_dashboard(fit: RegimeFit, *, figsize=(13, 9), alpha: float = 0.99):
    """Four-panel summary: wealth shaded by regime, probabilities, density
    and a text table with regime stats, durations and next-period VaR."""
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 0.8, 1.1])
    regime_shaded_plot(fit, ax=fig.add_subplot(gs[0, :]))
    regime_probability_plot(fit, ax=fig.add_subplot(gs[1, :]))
    regime_density_plot(fit, ax=fig.add_subplot(gs[2, 0]))
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    summ = fit.summary()
    cells = [
        [
            f"{row.ann_mean:+.1%}",
            f"{row.ann_vol:.1%}",
            f"{row.persistence:.3f}",
            f"{row.expected_duration:.0f}",
            f"{row.stationary_share:.0%}",
            f"{row.current_prob:.0%}",
        ]
        for row in summ.itertuples()
    ]
    tbl = ax.table(
        cellText=cells,
        rowLabels=list(summ.index),
        colLabels=["ann mean", "ann vol", "stay", "dur", "long-run", "now"],
        loc="upper center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.4)
    mv = fit.mixture_var(alpha)
    ax.text(
        0.0,
        0.25,
        f"current regime: {fit.current_regime}\n"
        f"next-period {alpha:.0%} VaR: {mv['var']:.2%} (single normal {mv['gaussian_var']:.2%})\n"
        f"next-period {alpha:.0%} ES:  {mv['es']:.2%}\n"
        f"logL {fit.loglik:.1f}  BIC {fit.bic:.1f}  n={fit.n_obs}",
        transform=ax.transAxes,
        fontsize=9,
        family="monospace",
        va="top",
    )
    fig.tight_layout()
    return fig
