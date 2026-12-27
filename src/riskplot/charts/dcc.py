"""Dynamic conditional correlation (DCC-GARCH).

How correlated are the assets *today*, given what the market has done
recently, and how wrong would a constant or rolling correlation be?  This
module fits Engle's (2002) DCC(1,1) model by two-step quasi-maximum
likelihood, filters the conditional correlation path, tests it against
constant conditional correlation (CCC), compares it with rolling-window and
EWMA correlations, and forecasts the covariance matrix and portfolio
volatility.

Model
-----
Step 1, per asset ``i``: GARCH(1,1) on the demeaned return
``e_it = r_it - mu_i``::

    s2_it = omega_i + alpha_i * e2_i,t-1 + beta_i * s2_i,t-1

fitted by Gaussian QML with ``omega > 0``, ``alpha, beta >= 0`` and
``alpha + beta < 1``; the standardised residuals are ``z_it = e_it / s_it``.

Step 2, on the standardised residuals::

    Q_t = (1 - a - b) * S + a * z_t-1 z_t-1' + b * Q_t-1,   Q_0 = S
    R_t = diag(Q_t)^-1/2  Q_t  diag(Q_t)^-1/2

with ``S`` the sample correlation of ``z`` (correlation targeting), ``a, b >=
0`` and ``a + b < 1``, maximising the correlation part of the Gaussian
likelihood ``-1/2 sum_t (log|R_t| + z_t' R_t^-1 z_t - z_t' z_t)``.

Point in time
-------------
``R_t`` and ``s_t`` are one-step-ahead quantities: they use returns up to
``t - 1`` only.  The *parameters* of :func:`dcc_fit`, however, are estimated
on the whole sample.  :func:`dcc_point_in_time` removes that look-ahead too:
it refits both steps on an expanding window every ``refit_every`` rows and
filters the following block with the frozen parameters, so every reported
correlation could have been computed on the day before.

CCC test
--------
CCC (Bollerslev 1990) is DCC with ``a = b = 0`` (``R_t = S``).  The likelihood
ratio ``2 (L_dcc - L_ccc)`` is reported against chi-square(2), but under the
null ``a`` sits on the boundary and ``b`` is unidentified, so that p-value is
only approximate; ``n_boot`` adds a parametric-bootstrap p-value that refits
DCC on i.i.d. ``N(0, S)`` residuals simulated under the null.

Comparison
----------
:func:`compare_correlation_models` scores DCC (in-sample and point-in-time
parameters), CCC, an EWMA (RiskMetrics) correlation and a rolling-window
correlation on the same standardised residuals and the same rows, all lagged
one day: mean correlation log-likelihood (higher is better) and QLIKE of the
portfolio variance forecast ``w' D_t R_t D_t w`` (lower is better), with a
Newey-West t-statistic of each model's per-row log-likelihood gain over CCC.

Plots
-----
:func:`correlation_path_plot`, :func:`correlation_matrix_plot`,
:func:`portfolio_vol_plot`, :func:`dcc_dashboard`.  All return ``(fig, ax)``
(``(fig, axes)`` for the dashboard).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.signal import lfilter

__all__ = [
    "garch11_fit",
    "dcc_fit",
    "dcc_point_in_time",
    "compare_correlation_models",
    "simulate_dcc",
    "DCCResult",
    "DCCPointInTime",
    "correlation_path_plot",
    "correlation_matrix_plot",
    "portfolio_vol_plot",
    "dcc_dashboard",
]

_LOG2PI = np.log(2.0 * np.pi)
_PMAX = 0.9999


# --------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------


def _as_frame(returns) -> pd.DataFrame:
    if isinstance(returns, pd.DataFrame):
        df = returns.copy()
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim != 2:
            raise ValueError("returns must be 2-D (rows = periods, columns = assets)")
        df = pd.DataFrame(arr, columns=[f"asset_{i}" for i in range(arr.shape[1])])
    df = df.apply(pd.to_numeric, errors="coerce").astype(float)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if df.shape[1] < 2:
        raise ValueError("DCC needs at least two assets")
    if df.columns.duplicated().any():
        raise ValueError("asset column names must be unique")
    if len(df) < 50:
        raise ValueError(f"need at least 50 complete rows, got {len(df)}")
    sd = df.std(ddof=0)
    flat = sd.index[~(sd > 0)].tolist()
    if flat:
        raise ValueError(f"constant return series: {flat}")
    return df


def _sigmoid(u):
    return special.expit(u)


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------
# univariate GARCH(1,1)
# --------------------------------------------------------------------------


def _garch_var(e: np.ndarray, omega: float, alpha: float, beta: float, s2_0: float):
    """Conditional variances for t = 0..n (row n is the one-step forecast)."""
    x = np.empty(len(e) + 1)
    x[0] = s2_0
    x[1:] = omega + alpha * e**2
    return lfilter([1.0], [1.0, -beta], x)


def _garch_unpack(u):
    p = _PMAX * _sigmoid(u[1])
    alpha = p * _sigmoid(u[2])
    return np.exp(u[0]), alpha, p - alpha


def _garch_nll(u, e, s2_0):
    omega, alpha, beta = _garch_unpack(u)
    s2 = _garch_var(e, omega, alpha, beta, s2_0)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e300
    return 0.5 * np.sum(_LOG2PI + np.log(s2) + e**2 / s2)


def garch11_fit(e) -> dict:
    """Gaussian QML GARCH(1,1) on a mean-zero series.

    Returns a dict with ``omega, alpha, beta, persistence, half_life``
    (periods for a variance shock to halve), ``uncond_vol``, ``loglik``,
    ``s2_0`` (backcast start) and ``variance`` (length ``n + 1``: the last
    entry is the one-step-ahead forecast).
    """
    e = np.asarray(e, dtype=float)
    if e.ndim != 1 or len(e) < 20:
        raise ValueError("need a 1-D series of at least 20 observations")
    scale = float(np.std(e))
    if not scale > 0:
        raise ValueError("constant series")
    x = e / scale
    s2_0 = float(np.mean(x**2))
    best = None
    for p0, a0 in ((0.95, 0.06), (0.8, 0.15), (0.5, 0.2)):
        omega0 = s2_0 * (1 - p0)
        u0 = np.array([np.log(omega0), _logit(p0 / _PMAX), _logit(a0 / p0)])
        res = optimize.minimize(
            _garch_nll,
            u0,
            args=(x, s2_0),
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000},
        )
        if best is None or res.fun < best.fun:
            best = res
    omega, alpha, beta = _garch_unpack(best.x)
    omega *= scale**2
    s2_0 *= scale**2
    var = _garch_var(e, omega, alpha, beta, s2_0)
    p = alpha + beta
    s2 = var[:-1]
    loglik = -0.5 * float(np.sum(_LOG2PI + np.log(s2) + e**2 / s2))
    return {
        "omega": float(omega),
        "alpha": float(alpha),
        "beta": float(beta),
        "persistence": float(p),
        "half_life": float(np.log(0.5) / np.log(p)) if 0 < p < 1 else np.inf,
        "uncond_vol": float(np.sqrt(omega / (1 - p))),
        "loglik": loglik,
        "s2_0": float(s2_0),
        "variance": var,
    }


# --------------------------------------------------------------------------
# DCC correlation step
# --------------------------------------------------------------------------


def _outer(z: np.ndarray) -> np.ndarray:
    return z[:, :, None] * z[:, None, :]


def _q_path(z: np.ndarray, S: np.ndarray, a: float, b: float) -> np.ndarray:
    """Q_t for t = 0..n (row n is the one-step forecast)."""
    n, k = z.shape
    x = np.empty((n + 1, k, k))
    x[0] = S
    x[1:] = (1.0 - a - b) * S + a * _outer(z)
    return lfilter([1.0], [1.0, -b], x.reshape(n + 1, k * k), axis=0).reshape(
        n + 1, k, k
    )


def _normalize(Q: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.einsum("...ii->...i", Q))
    R = Q / (d[..., :, None] * d[..., None, :])
    idx = np.arange(Q.shape[-1])
    R[..., idx, idx] = 1.0
    return R


def _corr_loglik_rows(z: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Per-row correlation part of the Gaussian log-likelihood."""
    sign, logdet = np.linalg.slogdet(R)
    quad = np.einsum("ti,ti->t", z, np.linalg.solve(R, z[..., None])[..., 0])
    out = -0.5 * (logdet + quad - np.einsum("ti,ti->t", z, z))
    out[sign <= 0] = -np.inf
    return out


def _dcc_unpack(u):
    p = _PMAX * _sigmoid(u[0])
    a = p * _sigmoid(u[1])
    return a, p - a


def _dcc_loglik(a, b, z, S):
    R = _normalize(_q_path(z, S, a, b)[:-1])
    ll = _corr_loglik_rows(z, R)
    return float(np.sum(ll))


def _fit_dcc_step(z: np.ndarray, S: np.ndarray) -> tuple[float, float, float]:
    def nll(u):
        a, b = _dcc_unpack(u)
        val = _dcc_loglik(a, b, z, S)
        return -val if np.isfinite(val) else 1e300

    best = None
    for p0, a0 in ((0.97, 0.03), (0.9, 0.08), (0.5, 0.05)):
        u0 = np.array([_logit(p0 / _PMAX), _logit(a0 / p0)])
        res = optimize.minimize(
            nll,
            u0,
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 2000},
        )
        if best is None or res.fun < best.fun:
            best = res
    a, b = _dcc_unpack(best.x)
    return float(a), float(b), -float(best.fun)


def _dcc_se(a: float, b: float, z: np.ndarray, S: np.ndarray) -> tuple[float, float]:
    """Second-step Hessian standard errors (ignore first-step uncertainty)."""
    h = 1e-4
    if a < 2 * h or b < 2 * h or a + b > _PMAX - 2 * h:
        return np.nan, np.nan
    x0 = np.array([a, b])

    def f(x):
        return _dcc_loglik(x[0], x[1], z, S)

    H = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            ei = np.eye(2)[i] * h
            ej = np.eye(2)[j] * h
            H[i, j] = (
                f(x0 + ei + ej) - f(x0 + ei - ej) - f(x0 - ei + ej) + f(x0 - ei - ej)
            ) / (4 * h * h)
    try:
        cov = np.linalg.inv(-H)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    d = np.diag(cov)
    return tuple(float(np.sqrt(v)) if v > 0 else np.nan for v in d)


def _sample_corr(z: np.ndarray) -> np.ndarray:
    S = np.corrcoef(z, rowvar=False)
    return (S + S.T) / 2


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------


@dataclass
class DCCResult:
    """Fitted DCC(1,1)-GARCH(1,1) model (see :func:`dcc_fit`)."""

    returns: pd.DataFrame
    mu: pd.Series
    garch: pd.DataFrame
    a: float
    b: float
    se_a: float
    se_b: float
    loglik_corr: float
    loglik_ccc: float
    loglik: float
    Rbar: pd.DataFrame
    sigma: pd.DataFrame
    z: pd.DataFrame
    R: np.ndarray
    R_next: np.ndarray
    sigma_next: pd.Series
    ccc_test: dict = field(default_factory=dict)

    @property
    def assets(self) -> list:
        return list(self.returns.columns)

    @property
    def persistence(self) -> float:
        return self.a + self.b

    @property
    def half_life(self) -> float:
        p = self.persistence
        return float(np.log(0.5) / np.log(p)) if 0 < p < 1 else np.inf

    def correlation(self, i, j) -> pd.Series:
        """Conditional correlation path of one pair (one-step-ahead)."""
        ci, cj = self.assets.index(i), self.assets.index(j)
        return pd.Series(self.R[:, ci, cj], index=self.returns.index, name=f"{i}~{j}")

    def correlations(self) -> pd.DataFrame:
        """All pairwise conditional correlation paths."""
        return _pairs_frame(self.R, self.assets, self.returns.index)

    def covariance(self) -> np.ndarray:
        """Conditional covariance matrices ``H_t = D_t R_t D_t`` (n, k, k)."""
        s = self.sigma.to_numpy()
        return self.R * s[:, :, None] * s[:, None, :]

    def portfolio_vol(self, weights=None) -> pd.Series:
        """One-step-ahead conditional portfolio volatility path."""
        w = _weights(weights, self.assets)
        var = np.einsum("i,tij,j->t", w, self.covariance(), w)
        return pd.Series(np.sqrt(var), index=self.returns.index, name="portfolio_vol")

    def forecast(self, horizon: int = 10, weights=None) -> dict:
        """Covariance forecast for steps ``1..horizon`` past the sample.

        GARCH variances mean-revert as ``s2bar + p^(h-1) (s2_T+1 - s2bar)``
        and correlations follow Engle-Sheppard's approximation
        ``R_T+h = (1 - (a+b)^(h-1)) Rbar + (a+b)^(h-1) R_T+1``.  Returns the
        per-step ``covariance`` (h, k, k) and ``correlation`` arrays, the
        ``horizon_covariance`` (sum over steps, i.e. the covariance of the
        h-period return, assuming no autocorrelation), and for ``weights``
        the per-step and horizon ``portfolio_vol``.
        """
        if int(horizon) < 1:
            raise ValueError("horizon must be >= 1")
        horizon = int(horizon)
        g = self.garch
        s2bar = (g["omega"] / (1 - g["persistence"])).to_numpy()
        p = g["persistence"].to_numpy()
        s2n = self.sigma_next.to_numpy() ** 2
        steps = np.arange(horizon)
        s2 = s2bar + p[None, :] ** steps[:, None] * (s2n - s2bar)[None, :]
        decay = self.persistence**steps
        Rbar = self.Rbar.to_numpy()
        Rh = (1 - decay)[:, None, None] * Rbar + decay[:, None, None] * self.R_next
        Rh = _normalize(Rh)
        s = np.sqrt(s2)
        H = Rh * s[:, :, None] * s[:, None, :]
        out = {
            "correlation": Rh,
            "covariance": H,
            "variance": pd.DataFrame(s2, index=steps + 1, columns=self.assets),
            "horizon_covariance": pd.DataFrame(
                H.sum(axis=0), index=self.assets, columns=self.assets
            ),
        }
        w = _weights(weights, self.assets)
        pv = np.einsum("i,tij,j->t", w, H, w)
        out["portfolio_vol"] = pd.Series(np.sqrt(pv), index=steps + 1)
        out["horizon_portfolio_vol"] = float(np.sqrt(pv.sum()))
        return out

    def summary(self) -> dict:
        pairs = self.correlations()
        last = pairs.iloc[-1]
        rb = pd.Series(
            {f"{i}~{j}": self.Rbar.loc[i, j] for i, j in combinations(self.assets, 2)}
        )
        return {
            "n_obs": len(self.returns),
            "n_assets": len(self.assets),
            "a": self.a,
            "b": self.b,
            "se_a": self.se_a,
            "se_b": self.se_b,
            "persistence": self.persistence,
            "half_life": self.half_life,
            "loglik": self.loglik,
            "ccc_lr": self.ccc_test.get("lr"),
            "ccc_p": self.ccc_test.get("p_boot", self.ccc_test.get("p")),
            "ccc_rejected": bool(
                self.ccc_test.get("p_boot", self.ccc_test.get("p", 1.0)) < 0.05
            ),
            "latest_correlation": last.to_dict(),
            "unconditional_correlation": rb.to_dict(),
            "correlation_range": {
                c: (float(pairs[c].min()), float(pairs[c].max())) for c in pairs
            },
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            "## DCC(1,1)-GARCH(1,1)",
            "",
            f"- {s['n_obs']} rows, {s['n_assets']} assets",
            f"- a = {self.a:.4f} (se {self.se_a:.4f}), b = {self.b:.4f} "
            f"(se {self.se_b:.4f}), persistence {self.persistence:.4f}, "
            f"half-life {self.half_life:.1f} periods",
        ]
        t = self.ccc_test
        if t:
            pb = f", bootstrap p {t['p_boot']:.3f}" if "p_boot" in t else ""
            verdict = "rejected" if s["ccc_rejected"] else "not rejected"
            lines.append(
                f"- constant correlation {verdict}: LR {t['lr']:.2f}, "
                f"chi2(2) p {t['p']:.3g}{pb}"
            )
        lines += [
            "",
            "| asset | omega | alpha | beta | persistence | half-life | uncond vol |",
            "|---|---|---|---|---|---|---|",
        ]
        for a, r in self.garch.iterrows():
            lines.append(
                f"| {a} | {r['omega']:.3g} | {r['alpha']:.3f} | {r['beta']:.3f} | "
                f"{r['persistence']:.3f} | {r['half_life']:.1f} | {r['uncond_vol']:.4g} |"
            )
        lines += [
            "",
            "| pair | latest | unconditional | min | max |",
            "|---|---|---|---|---|",
        ]
        for c, v in s["latest_correlation"].items():
            lo, hi = s["correlation_range"][c]
            lines.append(
                f"| {c} | {v:.3f} | {s['unconditional_correlation'][c]:.3f} | "
                f"{lo:.3f} | {hi:.3f} |"
            )
        return "\n".join(lines)


@dataclass
class DCCPointInTime:
    """Expanding-window DCC with no parameter look-ahead (see :func:`dcc_point_in_time`)."""

    index: pd.Index
    assets: list
    R: np.ndarray
    sigma: pd.DataFrame
    z: pd.DataFrame
    params: pd.DataFrame

    def correlation(self, i, j) -> pd.Series:
        ci, cj = self.assets.index(i), self.assets.index(j)
        return pd.Series(self.R[:, ci, cj], index=self.index, name=f"{i}~{j}")

    def correlations(self) -> pd.DataFrame:
        return _pairs_frame(self.R, self.assets, self.index)


def _pairs_frame(R, assets, index) -> pd.DataFrame:
    cols = {}
    for i, j in combinations(range(len(assets)), 2):
        cols[f"{assets[i]}~{assets[j]}"] = R[:, i, j]
    return pd.DataFrame(cols, index=index)


def _weights(weights, assets) -> np.ndarray:
    k = len(assets)
    if weights is None:
        return np.full(k, 1.0 / k)
    if isinstance(weights, (pd.Series, dict)):
        w = pd.Series(weights, dtype=float)
        missing = set(assets) - set(w.index)
        if missing:
            raise ValueError(f"weights missing assets: {sorted(missing)}")
        return w.reindex(assets).to_numpy()
    w = np.asarray(weights, dtype=float)
    if w.shape != (k,):
        raise ValueError(f"weights must have length {k}")
    return w


# --------------------------------------------------------------------------
# fitting
# --------------------------------------------------------------------------


def _fit_arrays(x: np.ndarray, mean: str):
    mu = x.mean(axis=0) if mean == "constant" else np.zeros(x.shape[1])
    e = x - mu
    fits = [garch11_fit(e[:, i]) for i in range(x.shape[1])]
    var = np.column_stack([f["variance"] for f in fits])
    z = e / np.sqrt(var[:-1])
    S = _sample_corr(z)
    a, b, ll = _fit_dcc_step(z, S)
    return mu, fits, var, z, S, a, b, ll


def _check_mean(mean):
    if mean not in ("constant", "zero"):
        raise ValueError("mean must be 'constant' or 'zero'")


def dcc_fit(
    returns, *, mean: str = "constant", n_boot: int = 0, seed=None
) -> DCCResult:
    """Fit DCC(1,1)-GARCH(1,1) by two-step Gaussian QML.

    Parameters
    ----------
    returns
        DataFrame (rows = periods, columns = assets) or 2-D array.  Rows with
        any missing or infinite value are dropped.
    mean
        ``"constant"`` (demean by the sample mean) or ``"zero"``.
    n_boot
        Parametric-bootstrap replications for the CCC test p-value (0 = off).
    seed
        Seed for the bootstrap.
    """
    _check_mean(mean)
    df = _as_frame(returns)
    x = df.to_numpy()
    mu, fits, var, z, S, a, b, ll = _fit_arrays(x, mean)
    k = x.shape[1]
    Q = _q_path(z, S, a, b)
    R_all = _normalize(Q)
    ll_ccc = float(np.sum(_corr_loglik_rows(z, np.broadcast_to(S, (len(z), k, k)))))
    se_a, se_b = _dcc_se(a, b, z, S)
    ll_vol = sum(f["loglik"] for f in fits)

    lr = max(0.0, 2 * (ll - ll_ccc))
    test = {"lr": lr, "df": 2, "p": float(stats.chi2.sf(lr, 2))}
    if n_boot:
        rng = np.random.default_rng(seed)
        L = np.linalg.cholesky(S)
        sims = np.empty(int(n_boot))
        for s in range(int(n_boot)):
            zs = rng.standard_normal(z.shape) @ L.T
            Ss = _sample_corr(zs)
            _, _, lls = _fit_dcc_step(zs, Ss)
            l0 = float(
                np.sum(_corr_loglik_rows(zs, np.broadcast_to(Ss, (len(zs), k, k))))
            )
            sims[s] = max(0.0, 2 * (lls - l0))
        test["p_boot"] = float((1 + np.sum(sims >= lr - 1e-9)) / (1 + len(sims)))
        test["n_boot"] = int(n_boot)

    cols = df.columns
    garch = pd.DataFrame(
        [
            {
                kk: f[kk]
                for kk in (
                    "omega",
                    "alpha",
                    "beta",
                    "persistence",
                    "half_life",
                    "uncond_vol",
                    "loglik",
                )
            }
            for f in fits
        ],
        index=cols,
    )
    return DCCResult(
        returns=df,
        mu=pd.Series(mu, index=cols),
        garch=garch,
        a=a,
        b=b,
        se_a=se_a,
        se_b=se_b,
        loglik_corr=ll,
        loglik_ccc=ll_ccc,
        loglik=float(ll_vol + ll),
        Rbar=pd.DataFrame(S, index=cols, columns=cols),
        sigma=pd.DataFrame(np.sqrt(var[:-1]), index=df.index, columns=cols),
        z=pd.DataFrame(z, index=df.index, columns=cols),
        R=R_all[:-1],
        R_next=R_all[-1],
        sigma_next=pd.Series(np.sqrt(var[-1]), index=cols),
        ccc_test=test,
    )


def dcc_point_in_time(
    returns, *, min_train: int = 500, refit_every: int = 250, mean: str = "constant"
) -> DCCPointInTime:
    """DCC correlations with no look-ahead in data *or* parameters.

    At each refit row ``k`` (``min_train, min_train + refit_every, ...``) both
    estimation steps are run on rows ``0..k-1`` only; the GARCH variances and
    ``Q`` recursion are then run forward with those frozen parameters (and
    the training mean and ``S``) through rows ``k..k + refit_every - 1``.
    Rows before ``min_train`` are not reported.
    """
    _check_mean(mean)
    df = _as_frame(returns)
    x = df.to_numpy()
    n, k = x.shape
    if min_train < 50 or min_train >= n:
        raise ValueError("min_train must be >= 50 and smaller than the sample")
    if refit_every < 1:
        raise ValueError("refit_every must be >= 1")
    R_out, s_out, z_out, rows = [], [], [], []
    for start in range(min_train, n, refit_every):
        end = min(n, start + refit_every)
        mu, fits, _, _, S, a, b, _ = _fit_arrays(x[:start], mean)
        e = x[:end] - mu
        var = np.column_stack(
            [
                _garch_var(e[:, i], f["omega"], f["alpha"], f["beta"], f["s2_0"])
                for i, f in enumerate(fits)
            ]
        )[:-1]
        z = e / np.sqrt(var)
        R = _normalize(_q_path(z, S, a, b)[:-1])
        R_out.append(R[start:end])
        s_out.append(np.sqrt(var[start:end]))
        z_out.append(z[start:end])
        rows.append(
            {
                "refit_at": df.index[start],
                "train_rows": start,
                "a": a,
                "b": b,
                **{
                    f"persistence_{c}": f["persistence"]
                    for c, f in zip(df.columns, fits)
                },
            }
        )
    idx = df.index[min_train:]
    return DCCPointInTime(
        index=idx,
        assets=list(df.columns),
        R=np.concatenate(R_out),
        sigma=pd.DataFrame(np.concatenate(s_out), index=idx, columns=df.columns),
        z=pd.DataFrame(np.concatenate(z_out), index=idx, columns=df.columns),
        params=pd.DataFrame(rows).set_index("refit_at"),
    )


# --------------------------------------------------------------------------
# comparison with simpler correlation estimators
# --------------------------------------------------------------------------


def _ewma_R(z: np.ndarray, lam: float, S: np.ndarray) -> np.ndarray:
    n, k = z.shape
    x = np.empty((n + 1, k, k))
    x[0] = S
    x[1:] = (1 - lam) * _outer(z)
    Q = lfilter([1.0], [1.0, -lam], x.reshape(n + 1, k * k), axis=0).reshape(
        n + 1, k, k
    )
    return _normalize(Q[:-1])


def _rolling_R(z: np.ndarray, window: int) -> np.ndarray:
    """Correlation of rows t-window..t-1 (NaN for t < window)."""
    n, k = z.shape
    P = _outer(z)
    C = np.concatenate([np.zeros((1, k, k)), np.cumsum(P, axis=0)])
    m = np.concatenate([np.zeros((1, k)), np.cumsum(z, axis=0)])
    R = np.full((n, k, k), np.nan)
    t = np.arange(window, n)
    sxy = (C[t] - C[t - window]) / window
    mx = (m[t] - m[t - window]) / window
    cov = sxy - mx[:, :, None] * mx[:, None, :]
    R[t] = _normalize(cov)
    return R


def _nw_var(d: np.ndarray, lags: int | None = None) -> float:
    d = d - d.mean() if len(d) else d
    n = len(d)
    if n < 3:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    v = np.dot(d, d) / n
    for L in range(1, lags + 1):
        v += 2 * (1 - L / (lags + 1)) * np.dot(d[L:], d[:-L]) / n
    return v


def compare_correlation_models(
    result: DCCResult,
    *,
    pit: DCCPointInTime | None = None,
    weights=None,
    window: int = 60,
    lam: float = 0.94,
) -> pd.DataFrame:
    """Score DCC against CCC, EWMA and rolling correlations on the same rows.

    Every model is evaluated on ``result.z`` (the DCC step-1 standardised
    residuals), all one-step-ahead.  Rows are those where every model has a
    value (the first ``window`` rows, and rows before the point-in-time
    start if ``pit`` is given, are dropped).  Columns: ``mean_loglik``
    (correlation log-likelihood per row, higher is better), ``gain_vs_ccc``,
    ``t_vs_ccc`` (Newey-West), ``qlike`` (portfolio variance QLIKE
    ``log h + r_p^2 / h``, lower is better) and ``mean_abs_corr_change``
    (average daily movement of the correlations, a turnover proxy).
    """
    if not 0 < lam < 1:
        raise ValueError("lam must be in (0, 1)")
    z = result.z.to_numpy()
    n, k = z.shape
    if not 2 <= window < n:
        raise ValueError("window must be >= 2 and smaller than the sample")
    S = result.Rbar.to_numpy()
    models = {
        "dcc": result.R,
        "ccc": np.broadcast_to(S, (n, k, k)),
        f"ewma_{lam:g}": _ewma_R(z, lam, S),
        f"rolling_{window}": _rolling_R(z, window),
    }
    sigma = result.sigma.to_numpy()
    mask = np.zeros(n, dtype=bool)
    mask[window:] = True
    if pit is not None:
        if list(pit.assets) != result.assets:
            raise ValueError("pit was fitted on different assets")
        pos = result.returns.index.get_indexer(pit.index)
        if np.any(pos < 0):
            raise ValueError("pit index is not contained in the result index")
        Rp = np.full((n, k, k), np.nan)
        Rp[pos] = pit.R
        models["dcc_point_in_time"] = Rp
        pm = np.zeros(n, dtype=bool)
        pm[pos] = True
        mask &= pm
    if mask.sum() < 10:
        raise ValueError("fewer than 10 common evaluation rows")
    w = _weights(weights, result.assets)
    e = (result.returns - result.mu).to_numpy()
    rp = e @ w
    ll_rows = {m: _corr_loglik_rows(z[mask], R[mask]) for m, R in models.items()}
    out = []
    for m, R in models.items():
        H = R[mask] * sigma[mask][:, :, None] * sigma[mask][:, None, :]
        h = np.einsum("i,tij,j->t", w, H, w)
        d = ll_rows[m] - ll_rows["ccc"]
        v = _nw_var(d)
        dr = np.abs(np.diff(R[mask], axis=0))
        iu = np.triu_indices(k, 1)
        out.append(
            {
                "model": m,
                "mean_loglik": float(ll_rows[m].mean()),
                "gain_vs_ccc": float(d.mean()),
                "t_vs_ccc": float(d.mean() / np.sqrt(v / len(d))) if v > 0 else np.nan,
                "qlike": float(np.mean(np.log(h) + rp[mask] ** 2 / h)),
                "mean_abs_corr_change": float(dr[:, iu[0], iu[1]].mean()),
                "n_rows": int(mask.sum()),
            }
        )
    return (
        pd.DataFrame(out).set_index("model").sort_values("mean_loglik", ascending=False)
    )


# --------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------


def simulate_dcc(
    n: int,
    Rbar,
    *,
    a: float = 0.05,
    b: float = 0.9,
    omega=0.02,
    alpha=0.08,
    beta=0.9,
    burn: int = 500,
    seed=None,
    columns=None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulate Gaussian DCC(1,1)-GARCH(1,1) returns.

    ``omega``, ``alpha``, ``beta`` may be scalars or per-asset arrays.
    ``Rbar`` is the DCC intercept target.  Returns ``(returns, R_true)``
    with ``R_true`` the true conditional correlations (n, k, k).
    """
    Rbar = np.asarray(Rbar, dtype=float)
    k = Rbar.shape[0]
    if Rbar.shape != (k, k) or not np.allclose(Rbar, Rbar.T):
        raise ValueError("Rbar must be a symmetric square matrix")
    if a < 0 or b < 0 or a + b >= 1:
        raise ValueError("need a, b >= 0 and a + b < 1")
    om, al, be = (
        np.broadcast_to(np.asarray(v, dtype=float), (k,)) for v in (omega, alpha, beta)
    )
    if np.any(al + be >= 1):
        raise ValueError("GARCH alpha + beta must be < 1")
    rng = np.random.default_rng(seed)
    T = n + burn
    s2 = om / (1 - al - be)
    Q = Rbar.copy()
    out = np.empty((T, k))
    Rs = np.empty((T, k, k))
    for t in range(T):
        d = np.sqrt(np.diag(Q))
        R = Q / np.outer(d, d)
        Rs[t] = R
        zt = np.linalg.cholesky(R) @ rng.standard_normal(k)
        e = np.sqrt(s2) * zt
        out[t] = e
        s2 = om + al * e**2 + be * s2
        Q = (1 - a - b) * Rbar + a * np.outer(zt, zt) + b * Q
    cols = columns if columns is not None else [f"asset_{i}" for i in range(k)]
    df = pd.DataFrame(out[burn:], columns=cols)
    return df, Rs[burn:]


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------


def _resolve_pairs(result: DCCResult, pairs):
    if pairs is None:
        pairs = list(combinations(result.assets, 2))[:6]
    for p in pairs:
        if len(p) != 2 or p[0] not in result.assets or p[1] not in result.assets:
            raise ValueError(f"unknown pair {p!r}")
    return pairs


def correlation_path_plot(
    result: DCCResult,
    pairs=None,
    *,
    pit: DCCPointInTime | None = None,
    window: int | None = 60,
    ax=None,
    figsize=(11, 4),
    title=None,
):
    """Conditional correlation paths with the unconditional level and,
    optionally, the point-in-time DCC and a lagged rolling correlation."""
    pairs = _resolve_pairs(result, pairs)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    roll = _rolling_R(result.z.to_numpy(), window) if window else None
    for n_, (i, j) in enumerate(pairs):
        c = colors[n_ % len(colors)]
        ci, cj = result.assets.index(i), result.assets.index(j)
        ax.plot(
            result.returns.index, result.R[:, ci, cj], color=c, lw=1.2, label=f"{i}~{j}"
        )
        ax.axhline(result.Rbar.loc[i, j], color=c, ls=":", lw=0.9)
        if roll is not None:
            ax.plot(result.returns.index, roll[:, ci, cj], color=c, lw=0.7, alpha=0.4)
        if pit is not None:
            ax.plot(pit.index, pit.R[:, ci, cj], color=c, ls="--", lw=0.9)
    ax.set_ylabel("conditional correlation")
    ax.set_ylim(-1.05, 1.05)
    note = "dotted: unconditional"
    if roll is not None:
        note += f"; faint: rolling {window}"
    if pit is not None:
        note += "; dashed: point-in-time"
    ax.set_title(title or f"DCC correlations ({note})")
    ax.legend(loc="lower left", fontsize=8, ncol=min(3, len(pairs)))
    return fig, ax


def correlation_matrix_plot(
    result: DCCResult, *, at=None, ax=None, figsize=(6, 5), title=None
):
    """Heatmap of the correlation matrix at row ``at`` (default: the
    one-step-ahead forecast) with the change vs unconditional annotated."""
    if at is None:
        R = result.R_next
        label = "next period"
    else:
        pos = (
            result.returns.index.get_loc(at)
            if not isinstance(at, (int, np.integer))
            else at
        )
        R = result.R[pos]
        label = str(result.returns.index[pos])
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    k = len(result.assets)
    im = ax.imshow(R, vmin=-1, vmax=1, cmap="RdBu_r")
    S = result.Rbar.to_numpy()
    for i in range(k):
        for j in range(k):
            if i != j:
                ax.text(
                    j,
                    i,
                    f"{R[i, j]:.2f}\n({R[i, j] - S[i, j]:+.2f})",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(R[i, j]) > 0.6 else "black",
                )
    ax.set_xticks(range(k), result.assets, rotation=45, ha="right")
    ax.set_yticks(range(k), result.assets)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(title or f"Conditional correlation, {label} (vs unconditional)")
    return fig, ax


def portfolio_vol_plot(
    result: DCCResult, weights=None, *, ax=None, figsize=(11, 4), title=None
):
    """Conditional portfolio volatility under DCC vs CCC correlations, with
    absolute realised portfolio returns."""
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    w = _weights(weights, result.assets)
    s = result.sigma.to_numpy()
    S = result.Rbar.to_numpy()
    ccc = np.sqrt(np.einsum("ti,ij,tj->t", s * w, S, s * w))
    dcc = result.portfolio_vol(w)
    realised = (result.returns - result.mu).to_numpy() @ w
    idx = result.returns.index
    ax.plot(idx, np.abs(realised), color="0.75", lw=0.6, label="|portfolio return|")
    ax.plot(idx, dcc.to_numpy(), lw=1.2, label="DCC vol")
    ax.plot(idx, ccc, lw=1.0, ls="--", label="CCC vol")
    ax.set_ylabel("one-step volatility")
    ax.set_title(title or "Portfolio volatility: dynamic vs constant correlation")
    ax.legend(loc="upper left", fontsize=8)
    return fig, ax


def dcc_dashboard(
    result: DCCResult,
    *,
    pit: DCCPointInTime | None = None,
    weights=None,
    pairs=None,
    figsize=(14, 9),
):
    """2x2 dashboard: correlation paths, current matrix, portfolio vol and
    the model comparison table."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    correlation_path_plot(result, pairs, pit=pit, ax=axes[0, 0])
    correlation_matrix_plot(result, ax=axes[0, 1])
    portfolio_vol_plot(result, weights, ax=axes[1, 0])
    ax = axes[1, 1]
    window = min(60, max(2, len(result.returns) // 4))
    table = compare_correlation_models(result, pit=pit, weights=weights, window=window)
    ax.barh(table.index[::-1], table["gain_vs_ccc"].to_numpy()[::-1])
    ax.axvline(0, color="0.3", lw=0.8)
    for y, (_, r) in enumerate(table.iloc[::-1].iterrows()):
        tval = "" if np.isnan(r["t_vs_ccc"]) else f"t={r['t_vs_ccc']:.1f}  "
        ax.text(
            0,
            y,
            f"  {tval}QLIKE={r['qlike']:.3f}",
            va="center",
            fontsize=8,
        )
    ax.set_xlabel("mean log-likelihood gain vs CCC per row")
    ax.set_title("Correlation model comparison (one-step-ahead)")
    t = result.ccc_test
    kind = "bootstrap p" if "p_boot" in t else "chi2(2) p"
    fig.suptitle(
        f"DCC a={result.a:.3f}, b={result.b:.3f}; constant-correlation LR "
        f"{t.get('lr', np.nan):.1f}, {kind}={t.get('p_boot', t.get('p', np.nan)):.3g}"
    )
    fig.tight_layout()
    return fig, axes
