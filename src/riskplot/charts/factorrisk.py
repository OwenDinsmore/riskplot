"""Factor risk models: where does a portfolio's risk come from?

A factor risk model writes asset returns as exposures to a few common factors
plus an asset-specific part, ``r_t = alpha + B f_t + e_t``, and the covariance
as ``Sigma = B F B' + D`` (``F`` the factor covariance, ``D`` the diagonal of
specific variances).  That split answers the questions a full covariance
matrix cannot: how much of a portfolio's risk (or of its tracking error
against a benchmark) is common-factor bets versus stock picking, which factor
dominates, which positions add the most risk, and whether the model's risk
forecasts held up out of sample.

Two estimation routes
---------------------
- **Time-series regression** (``factors=`` given): each asset is regressed on
  user-supplied factor returns (market, sectors, styles, macro series ...) with
  an intercept.  Assets may have gaps; each uses the rows where it and every
  factor are observed.
- **Statistical (PCA)** (``factors=None``): the factors are principal
  components of the asset covariance.  The number of factors is chosen with
  the Bai & Ng (2002) ``IC_p2`` information criterion unless ``n_factors`` is
  given.  Each loading vector is signed so its loadings sum to a positive
  number, which keeps the first component a "market" factor.

Both routes accept an exponential ``halflife`` (in periods) that weights recent
rows more.  All variances use the same reliability-weighted estimator, so for
a complete panel the model reproduces every asset's sample variance exactly
(``diag(B F B' + D) = diag(S)``): the model reallocates, it does not shrink,
own variance.

Risk decomposition
------------------
For holdings ``w`` (or active holdings ``a = w - w_b`` against a benchmark)
the factor exposures are ``x = B' a`` and

``a' Sigma a = x' F x + sum_i a_i^2 D_i``  (factor + specific)

Factor contributions ``x_k (F x)_k`` and asset contributions
``a_i (Sigma a)_i`` are Euler allocations that sum exactly to the total
variance.  With a benchmark the total is the ex-ante tracking error.

Out-of-sample check
-------------------
:func:`risk_forecast_backtest` refits the model on a rolling window, forecasts
the portfolio's volatility, and standardises next-period returns by it.  The
bias statistic ``std(r_t / sigma_t)`` should be close to one; above the
``1 +/- 1.96 / sqrt(2n)`` band the model under-forecasts risk, below it it
over-forecasts.  The sample covariance of the same window is scored alongside
as a baseline, with mean QLIKE loss and a Diebold-Mariano test (Newey-West
variance) of the difference.

Main entry points
-----------------
- :func:`fit_factor_model` -> :class:`FactorModel` (``.covariance()``,
  ``.summary()``).
- :func:`decompose_risk` -> :class:`RiskDecomposition` (``.summary``,
  ``.factors``, ``.assets``).
- :func:`return_attribution` (ex-post factor vs specific return split).
- :func:`risk_forecast_backtest` -> :class:`RiskForecastBacktest`.
- Plots: :func:`risk_decomposition_plot`, :func:`exposure_plot`,
  :func:`asset_contribution_plot`, :func:`scree_plot`,
  :func:`r_squared_plot`, :func:`return_attribution_plot`,
  :func:`bias_plot`, :func:`factor_risk_dashboard`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "FactorModel",
    "RiskDecomposition",
    "RiskForecastBacktest",
    "asset_contribution_plot",
    "bias_plot",
    "decompose_risk",
    "exposure_plot",
    "factor_risk_dashboard",
    "fit_factor_model",
    "r_squared_plot",
    "return_attribution",
    "return_attribution_plot",
    "risk_decomposition_plot",
    "risk_forecast_backtest",
    "scree_plot",
]


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _as_frame(x, name: str, prefix: str) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if isinstance(x, pd.DataFrame):
        df = x.copy()
    else:
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2-D (periods x columns)")
        df = pd.DataFrame(arr, columns=[f"{prefix}{i}" for i in range(arr.shape[1])])
    if df.columns.duplicated().any():
        dup = list(df.columns[df.columns.duplicated()])
        raise ValueError(f"{name} has duplicate columns: {dup}")
    try:
        df = df.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    df = df.replace([np.inf, -np.inf], np.nan)
    return df


def _decay_weights(n: int, halflife: float | None) -> np.ndarray:
    """Weights for ``n`` rows in time order (last row heaviest), summing to 1."""
    if halflife is None:
        w = np.ones(n)
    else:
        halflife = float(halflife)
        if not halflife > 0:
            raise ValueError(f"halflife must be positive, got {halflife}")
        w = 0.5 ** ((n - 1 - np.arange(n)) / halflife)
    return w / w.sum()


def _wcov(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Reliability-weighted covariance of the columns of ``x`` (rows complete)."""
    w = w / w.sum()
    mu = w @ x
    xc = x - mu
    denom = 1.0 - float(np.sum(w**2))
    if denom <= 0:
        raise ValueError("need at least two effective observations")
    return (xc * w[:, None]).T @ xc / denom


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


@dataclass
class FactorModel:
    """A fitted factor risk model (per-period units).

    Attributes
    ----------
    exposures : DataFrame (assets x factors), the loadings ``B``.
    factor_cov : DataFrame (factors x factors), ``F``.
    specific_var : Series (assets), the diagonal of ``D``.
    alpha : Series (assets), regression intercepts (PCA: weighted means).
    factor_returns : DataFrame (periods x factors).
    residuals : DataFrame (periods x assets), specific returns.
    r_squared : Series, share of each asset's variance explained by factors.
    n_obs : Series, rows used per asset.
    explained_variance : Series or None, PCA eigenvalue shares (all
        components, for a scree plot).
    information_criterion : Series or None, Bai-Ng ``IC_p2`` per candidate
        number of factors (when the number was selected automatically).
    """

    method: str
    exposures: pd.DataFrame
    factor_cov: pd.DataFrame
    specific_var: pd.Series
    alpha: pd.Series
    factor_returns: pd.DataFrame
    residuals: pd.DataFrame
    r_squared: pd.Series
    n_obs: pd.Series
    periods_per_year: float = 252.0
    halflife: float | None = None
    explained_variance: pd.Series | None = None
    information_criterion: pd.Series | None = None

    @property
    def assets(self) -> list:
        return list(self.exposures.index)

    @property
    def factors(self) -> list:
        return list(self.exposures.columns)

    @property
    def n_factors(self) -> int:
        return self.exposures.shape[1]

    def factor_covariance_of_assets(self, annualize: bool = False) -> pd.DataFrame:
        """Common-factor part ``B F B'`` of the asset covariance."""
        b = self.exposures.to_numpy()
        c = b @ self.factor_cov.to_numpy() @ b.T
        if annualize:
            c = c * self.periods_per_year
        return pd.DataFrame(c, index=self.assets, columns=self.assets)

    def covariance(self, annualize: bool = False) -> pd.DataFrame:
        """Model covariance ``B F B' + D`` of the assets."""
        c = self.factor_covariance_of_assets(annualize=False).to_numpy().copy()
        c[np.diag_indices_from(c)] += self.specific_var.to_numpy()
        if annualize:
            c = c * self.periods_per_year
        return pd.DataFrame(c, index=self.assets, columns=self.assets)

    def correlation(self) -> pd.DataFrame:
        c = self.covariance().to_numpy()
        s = np.sqrt(np.diag(c))
        return pd.DataFrame(c / np.outer(s, s), index=self.assets, columns=self.assets)

    def summary(self) -> pd.Series:
        out = {
            "method": self.method,
            "n_assets": len(self.assets),
            "n_factors": self.n_factors,
            "n_periods": len(self.factor_returns),
            "halflife": self.halflife,
            "median_r_squared": float(self.r_squared.median()),
            "mean_r_squared": float(self.r_squared.mean()),
            "avg_specific_vol_ann": float(
                np.sqrt(self.specific_var * self.periods_per_year).mean()
            ),
        }
        if self.explained_variance is not None:
            out["explained_by_factors"] = float(
                self.explained_variance.iloc[: self.n_factors].sum()
            )
        return pd.Series(out, dtype=object)


def _bai_ng_ic(eigvals: np.ndarray, n: int, t: int, kmax: int) -> pd.Series:
    """Bai-Ng (2002) IC_p2 for k = 1..kmax from descending eigenvalues."""
    total = eigvals.sum()
    pen = (n + t) / (n * t) * np.log(min(n, t))
    ic = {}
    for k in range(1, kmax + 1):
        v = max((total - eigvals[:k].sum()) / n, 1e-300)
        ic[k] = np.log(v) + k * pen
    return pd.Series(ic, name="IC_p2")


def _fit_pca(r, n_factors, max_factors, halflife):
    x_df = r.dropna(how="any")
    t, n = x_df.shape
    if n < 2:
        raise ValueError("PCA needs at least two assets")
    if t < 3:
        raise ValueError(
            f"PCA needs at least 3 periods with every asset observed, got {t}"
        )
    x = x_df.to_numpy()
    w = _decay_weights(t, halflife)
    mu = w @ x
    s = _wcov(x, w)
    vals, vecs = np.linalg.eigh(s)
    order = np.argsort(vals)[::-1]
    vals = np.clip(vals[order], 0.0, None)
    vecs = vecs[:, order]
    kcap = max(1, min(n - 1, t - 1))
    ic = None
    if n_factors is None:
        kmax = max(1, min(int(max_factors), kcap))
        ic = _bai_ng_ic(vals, n, t, kmax)
        k = int(ic.idxmin())
    else:
        k = int(n_factors)
        if not 1 <= k <= kcap:
            raise ValueError(f"n_factors must be between 1 and {kcap}, got {k}")
    v = vecs[:, :k].copy()
    for j in range(k):
        ssum = v[:, j].sum()
        if abs(ssum) < 1e-12 * max(1.0, np.abs(v[:, j]).sum()):
            ssum = v[np.argmax(np.abs(v[:, j])), j]
        if ssum < 0:
            v[:, j] *= -1.0
    names = [f"PC{j + 1}" for j in range(k)]
    xc = x - mu
    f = xc @ v
    resid = xc - f @ v.T
    lam = vals[:k]
    spec = np.clip(
        np.diag(s) - (v**2) @ lam, 1e-18 * max(np.diag(s).max(), 1e-300), None
    )
    total_var = np.diag(s)
    r2 = np.where(
        total_var > 0, 1.0 - spec / np.where(total_var > 0, total_var, 1), 0.0
    )
    tot = vals.sum()
    ev = pd.Series(
        vals / tot if tot > 0 else np.zeros_like(vals),
        index=[f"PC{j + 1}" for j in range(len(vals))],
        name="explained_variance",
    )
    assets = list(x_df.columns)
    return FactorModel(
        method="pca",
        exposures=pd.DataFrame(v, index=assets, columns=names),
        factor_cov=pd.DataFrame(np.diag(lam), index=names, columns=names),
        specific_var=pd.Series(spec, index=assets, name="specific_var"),
        alpha=pd.Series(mu, index=assets, name="alpha"),
        factor_returns=pd.DataFrame(f, index=x_df.index, columns=names),
        residuals=pd.DataFrame(resid, index=x_df.index, columns=assets),
        r_squared=pd.Series(r2, index=assets, name="r_squared"),
        n_obs=pd.Series(t, index=assets, name="n_obs"),
        halflife=halflife,
        explained_variance=ev,
        information_criterion=ic,
    )


def _fit_regression(r, fac, halflife, min_obs):
    common = r.index.intersection(fac.index)
    if len(common) == 0:
        raise ValueError("returns and factors share no index labels")
    r = r.loc[common]
    fac = fac.loc[common]
    if r.index.is_monotonic_increasing is False:
        order = np.argsort(r.index.to_numpy(), kind="stable")
        r, fac = r.iloc[order], fac.iloc[order]
    k = fac.shape[1]
    need = max(int(min_obs) if min_obs is not None else 0, k + 2)
    w_all = _decay_weights(len(r), halflife)
    fac_ok = fac.notna().all(axis=1).to_numpy()
    if fac_ok.sum() < need:
        raise ValueError(f"factors are complete on only {int(fac_ok.sum())} rows")
    fx = fac.to_numpy()
    fcov = _wcov(fx[fac_ok], w_all[fac_ok])
    names = list(fac.columns)
    assets = list(r.columns)
    betas = np.zeros((len(assets), k))
    alphas = np.zeros(len(assets))
    spec = np.zeros(len(assets))
    r2 = np.zeros(len(assets))
    nobs = np.zeros(len(assets), dtype=int)
    resid = pd.DataFrame(np.nan, index=r.index, columns=assets)
    for i, a in enumerate(assets):
        y = r[a].to_numpy()
        ok = fac_ok & np.isfinite(y)
        m = int(ok.sum())
        if m < need:
            raise ValueError(
                f"asset {a!r} has {m} usable rows; need at least {need} "
                f"(drop it or lower min_obs)"
            )
        w = w_all[ok] / w_all[ok].sum()
        xd = np.column_stack([np.ones(m), fx[ok]])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(xd * sw[:, None], y[ok] * sw, rcond=None)
        e = y[ok] - xd @ coef
        alphas[i] = coef[0]
        betas[i] = coef[1:]
        denom = 1.0 - float(np.sum(w**2))
        ve = float(np.sum(w * (e - w @ e) ** 2) / denom)
        vy = float(np.sum(w * (y[ok] - w @ y[ok]) ** 2) / denom)
        spec[i] = max(ve, 1e-18 * max(vy, 1e-300))
        r2[i] = 1.0 - ve / vy if vy > 0 else 0.0
        nobs[i] = m
        resid.loc[r.index[ok], a] = e
    return FactorModel(
        method="regression",
        exposures=pd.DataFrame(betas, index=assets, columns=names),
        factor_cov=pd.DataFrame(fcov, index=names, columns=names),
        specific_var=pd.Series(spec, index=assets, name="specific_var"),
        alpha=pd.Series(alphas, index=assets, name="alpha"),
        factor_returns=fac.loc[fac_ok],
        residuals=resid,
        r_squared=pd.Series(r2, index=assets, name="r_squared"),
        n_obs=pd.Series(nobs, index=assets, name="n_obs"),
        halflife=halflife,
    )


def fit_factor_model(
    returns,
    factors=None,
    n_factors: int | None = None,
    max_factors: int = 10,
    halflife: float | None = None,
    min_obs: int | None = None,
    periods_per_year: float = 252.0,
) -> FactorModel:
    """Fit a factor risk model to asset returns.

    Parameters
    ----------
    returns : DataFrame (periods x assets) of per-period returns.
    factors : DataFrame/Series of factor returns, or ``None`` for PCA.
        Aligned to ``returns`` on the index (inner join).
    n_factors : PCA only; ``None`` selects it with Bai-Ng ``IC_p2`` up to
        ``max_factors``.
    halflife : optional exponential half-life in periods (recent rows weigh
        more) for every mean, regression and covariance.
    min_obs : regression only; minimum usable rows per asset (at least
        ``n_factors + 2``).
    periods_per_year : used for annualised figures (252 daily, 52 weekly,
        12 monthly).
    """
    r = _as_frame(returns, "returns", "asset")
    if r.shape[1] == 0:
        raise ValueError("returns has no columns")
    if not periods_per_year > 0:
        raise ValueError("periods_per_year must be positive")
    if factors is None:
        model = _fit_pca(r, n_factors, max_factors, halflife)
    else:
        if n_factors is not None:
            raise ValueError("n_factors applies to PCA only; omit it with factors=")
        fac = _as_frame(factors, "factors", "factor")
        if not isinstance(factors, (pd.Series, pd.DataFrame)) or not isinstance(
            returns, pd.DataFrame
        ):
            if len(fac) != len(r):
                raise ValueError("array factors must have one row per returns row")
            fac.index = r.index
        model = _fit_regression(r, fac, halflife, min_obs)
    model.periods_per_year = float(periods_per_year)
    return model


# ---------------------------------------------------------------------------
# risk decomposition
# ---------------------------------------------------------------------------


def _weights_vector(weights, assets: list, name: str) -> pd.Series:
    if isinstance(weights, (pd.Series, dict)):
        w = pd.Series(weights, dtype=float)
        unknown = [a for a in w.index if a not in set(assets)]
        if unknown:
            raise ValueError(f"{name} has assets not in the model: {unknown[:5]}")
        w = w.reindex(assets).fillna(0.0)
    else:
        arr = np.asarray(weights, dtype=float).ravel()
        if len(arr) != len(assets):
            raise ValueError(
                f"{name} has {len(arr)} entries; the model has {len(assets)} assets"
            )
        w = pd.Series(arr, index=assets)
    if not np.isfinite(w.to_numpy()).all():
        raise ValueError(f"{name} contains NaN or infinite values")
    return w


@dataclass
class RiskDecomposition:
    """Factor / specific decomposition of a portfolio's (active) risk.

    ``summary`` holds the headline numbers (annualised volatilities unless
    ``annualize=False``); ``factors`` is one row per factor (exposure, factor
    volatility, variance contribution and share, marginal risk, correlation of
    the portfolio with the factor); ``assets`` is one row per asset (weight,
    total and specific contributions, marginal contribution to risk).
    Contributions are in variance units and sum to the total variance.
    """

    summary: pd.Series
    factors: pd.DataFrame
    assets: pd.DataFrame
    active: bool
    model: FactorModel = field(repr=False)

    @property
    def total_risk(self) -> float:
        return float(self.summary["total_risk"])

    @property
    def factor_share(self) -> float:
        return float(self.summary["factor_share"])


def decompose_risk(
    model: FactorModel,
    weights,
    benchmark=None,
    annualize: bool = True,
) -> RiskDecomposition:
    """Split portfolio (or active, with ``benchmark``) risk into factors and
    specific risk, by factor and by asset.

    ``weights`` / ``benchmark`` are Series or dicts keyed by asset (missing
    assets get zero weight) or arrays in model asset order.
    """
    assets = model.assets
    w = _weights_vector(weights, assets, "weights")
    wb = (
        _weights_vector(benchmark, assets, "benchmark")
        if benchmark is not None
        else None
    )
    a = w - wb if wb is not None else w
    scale = model.periods_per_year if annualize else 1.0
    b = model.exposures.to_numpy()
    fcov = model.factor_cov.to_numpy() * scale
    d = model.specific_var.to_numpy() * scale
    av = a.to_numpy()
    x = b.T @ av
    fx = fcov @ x
    factor_var = float(x @ fx)
    spec_contrib = av**2 * d
    spec_var = float(spec_contrib.sum())
    total_var = factor_var + spec_var
    sigma = np.sqrt(max(total_var, 0.0))
    sigma_ok = sigma > 1e-15

    cov = b @ fcov @ b.T + np.diag(d)
    sig_a = cov @ av
    asset_total = av * sig_a
    fvol = np.sqrt(np.clip(np.diag(fcov), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        factor_corr = np.where(sigma_ok & (fvol > 0), fx / (sigma * fvol), np.nan)
        marg_factor = fx / sigma if sigma_ok else np.full_like(fx, np.nan)
        marg_asset = sig_a / sigma if sigma_ok else np.full_like(sig_a, np.nan)

    def pct(v):
        return v / total_var if total_var > 0 else np.full_like(v, np.nan)

    factors_df = pd.DataFrame(
        {
            "exposure": x,
            "factor_vol": fvol,
            "contribution": x * fx,
            "pct_of_variance": pct(x * fx),
            "marginal_risk": marg_factor,
            "correlation": factor_corr,
        },
        index=model.factors,
    )
    assets_df = pd.DataFrame(
        {
            "weight": w.to_numpy(),
            "contribution": asset_total,
            "pct_of_variance": pct(asset_total),
            "specific_contribution": spec_contrib,
            "specific_vol": np.sqrt(d),
            "marginal_risk": marg_asset,
        },
        index=assets,
    )
    if wb is not None:
        assets_df.insert(1, "benchmark_weight", wb.to_numpy())
        assets_df.insert(2, "active_weight", av)

    summ = {
        "total_risk": sigma,
        "factor_risk": np.sqrt(max(factor_var, 0.0)),
        "specific_risk": np.sqrt(spec_var),
        "factor_share": factor_var / total_var if total_var > 0 else np.nan,
        "top_factor": (
            factors_df["contribution"].abs().idxmax() if len(factors_df) else None
        ),
        "top_asset": assets_df["contribution"].abs().idxmax(),
        "annualized": bool(annualize),
    }
    if wb is not None:
        wv, bv = w.to_numpy(), wb.to_numpy()
        port_var = float(wv @ cov @ wv)
        bench_var = float(bv @ cov @ bv)
        summ = {
            "tracking_error": sigma,
            **summ,
            "portfolio_risk": np.sqrt(max(port_var, 0.0)),
            "benchmark_risk": np.sqrt(max(bench_var, 0.0)),
            "beta_to_benchmark": (
                float(wv @ cov @ bv) / bench_var if bench_var > 0 else np.nan
            ),
        }
    return RiskDecomposition(
        summary=pd.Series(summ, dtype=object),
        factors=factors_df,
        assets=assets_df,
        active=wb is not None,
        model=model,
    )


def return_attribution(model: FactorModel, returns, weights, benchmark=None):
    """Ex-post split of (active) portfolio returns into factor and specific
    parts, holding exposures fixed at the model's ``B' a``.

    Returns a DataFrame (periods x factors + ``specific`` + ``total``) whose
    rows sum exactly: ``total = sum(factor columns) + specific``.  The
    specific column includes the alpha (and, for PCA, the mean return).
    Periods where a held asset or a factor is missing are dropped.
    """
    r = _as_frame(returns, "returns", "asset")
    assets = model.assets
    missing = [a for a in assets if a not in r.columns]
    if missing:
        raise ValueError(f"returns lacks model assets: {missing[:5]}")
    w = _weights_vector(weights, assets, "weights")
    if benchmark is not None:
        w = w - _weights_vector(benchmark, assets, "benchmark")
    held = [a for a in assets if w[a] != 0]
    rr = r[assets]
    common = rr.index.intersection(model.factor_returns.index)
    rr = rr.loc[common]
    ok = rr[held].notna().all(axis=1) if held else pd.Series(True, index=rr.index)
    rr = rr.loc[ok].fillna(0.0)
    f = model.factor_returns.loc[rr.index]
    x = model.exposures.to_numpy().T @ w.to_numpy()
    contrib = f.to_numpy() * x
    total = rr.to_numpy() @ w.to_numpy()
    out = pd.DataFrame(contrib, index=rr.index, columns=model.factors)
    out["specific"] = total - contrib.sum(axis=1)
    out["total"] = total
    return out


# ---------------------------------------------------------------------------
# out-of-sample backtest
# ---------------------------------------------------------------------------


def _newey_west_var(x: np.ndarray, lags: int | None = None) -> float:
    n = len(x)
    xc = x - x.mean()
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    v = float(xc @ xc) / n
    for lag in range(1, min(lags, n - 1) + 1):
        g = float(xc[lag:] @ xc[:-lag]) / n
        v += 2.0 * (1.0 - lag / (lags + 1.0)) * g
    return max(v, 0.0)


@dataclass
class RiskForecastBacktest:
    """Rolling out-of-sample check of a factor model's volatility forecasts.

    ``forecasts`` has one row per out-of-sample period: realised (active)
    return, model and sample-covariance volatility forecasts (per period) and
    the standardised returns ``z = r / sigma``.  ``summary`` holds the bias
    statistics with their approximate 95% band, verdicts, mean QLIKE losses
    and the Diebold-Mariano comparison (negative t: the factor model is
    better).
    """

    forecasts: pd.DataFrame
    summary: pd.Series
    window: int
    rolling: int

    def rolling_bias(self, window: int | None = None) -> pd.DataFrame:
        window = int(window or self.rolling)
        cols = [c for c in ("z_model", "z_sample") if c in self.forecasts]
        return self.forecasts[cols].rolling(window, min_periods=window).std()


def _verdict(bias: float, lo: float, hi: float) -> str:
    if not np.isfinite(bias):
        return "n/a"
    if bias > hi:
        return "under-forecasts risk"
    if bias < lo:
        return "over-forecasts risk"
    return "unbiased"


def risk_forecast_backtest(
    returns,
    weights,
    factors=None,
    benchmark=None,
    n_factors: int | None = None,
    window: int = 252,
    refit_every: int = 21,
    halflife: float | None = None,
    compare_sample: bool = True,
    rolling: int = 63,
    max_factors: int = 10,
) -> RiskForecastBacktest:
    """Refit the factor model on a rolling ``window`` every ``refit_every``
    periods and test its volatility forecasts on the following periods.

    Only past data enter each forecast.  With ``factors=None`` the PCA
    model (and its number of factors) is re-estimated at each refit.
    """
    r = _as_frame(returns, "returns", "asset")
    window, refit_every = int(window), int(refit_every)
    if window < 10:
        raise ValueError("window must be at least 10 periods")
    if refit_every < 1:
        raise ValueError("refit_every must be at least 1")
    if len(r) <= window:
        raise ValueError(f"need more than window={window} periods, got {len(r)}")
    assets = list(r.columns)
    w = _weights_vector(weights, assets, "weights")
    if benchmark is not None:
        w = w - _weights_vector(benchmark, assets, "benchmark")
    fac = None
    if factors is not None:
        fac = _as_frame(factors, "factors", "factor")
        if not isinstance(factors, (pd.Series, pd.DataFrame)):
            fac.index = r.index
    held = [a for a in assets if w[a] != 0]
    if not held:
        raise ValueError("all (active) weights are zero")
    rows = []
    for t0 in range(window, len(r), refit_every):
        train = r.iloc[t0 - window : t0]
        nxt = r.iloc[t0 : t0 + refit_every]
        try:
            model = fit_factor_model(
                train[held],
                factors=None if fac is None else fac.reindex(train.index),
                n_factors=n_factors if fac is None else None,
                max_factors=max_factors,
                halflife=halflife,
            )
        except ValueError:
            continue
        wh = w[held].to_numpy()
        s_model = float(np.sqrt(wh @ model.covariance().to_numpy() @ wh))
        s_sample = np.nan
        if compare_sample:
            sc = train[held].cov().to_numpy()
            if np.isfinite(sc).all():
                s_sample = float(np.sqrt(max(wh @ sc @ wh, 0.0)))
        for idx, row in nxt[held].iterrows():
            if row.isna().any():
                continue
            rows.append((idx, float(row.to_numpy() @ wh), s_model, s_sample))
    if not rows:
        raise ValueError("no out-of-sample periods could be forecast")
    fc = pd.DataFrame(
        rows, columns=["date", "realized", "sigma_model", "sigma_sample"]
    ).set_index("date")
    fc.index.name = r.index.name
    with np.errstate(divide="ignore", invalid="ignore"):
        fc["z_model"] = fc["realized"] / fc["sigma_model"].where(fc["sigma_model"] > 0)
        if compare_sample:
            fc["z_sample"] = fc["realized"] / fc["sigma_sample"].where(
                fc["sigma_sample"] > 0
            )
        else:
            fc = fc.drop(columns="sigma_sample")
    n = int(fc["z_model"].notna().sum())
    half = 1.96 / np.sqrt(2.0 * max(n, 1))
    lo, hi = 1.0 - half, 1.0 + half
    out = {"n_forecasts": n, "band_low": lo, "band_high": hi}

    def _qlike(sig, real):
        s2 = sig**2
        return np.log(s2) + real**2 / s2

    bm = float(fc["z_model"].std(ddof=1))
    out["bias_model"] = bm
    out["verdict_model"] = _verdict(bm, lo, hi)
    ql_m = _qlike(fc["sigma_model"], fc["realized"])
    out["qlike_model"] = float(ql_m.mean())
    if compare_sample:
        bs = float(fc["z_sample"].std(ddof=1))
        out["bias_sample"] = bs
        out["verdict_sample"] = _verdict(bs, lo, hi)
        ql_s = _qlike(fc["sigma_sample"], fc["realized"])
        out["qlike_sample"] = float(ql_s.mean())
        diff = (ql_m - ql_s).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        if len(diff) > 2:
            v = _newey_west_var(diff, lags=max(refit_every, 1))
            tstat = diff.mean() / np.sqrt(v / len(diff)) if v > 0 else np.nan
            out["dm_stat"] = float(tstat)
            out["dm_pvalue"] = (
                float(2 * stats.norm.sf(abs(tstat))) if np.isfinite(tstat) else np.nan
            )
    return RiskForecastBacktest(
        forecasts=fc,
        summary=pd.Series(out, dtype=object),
        window=window,
        rolling=int(rolling),
    )


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


_FACTOR_COLOR = "#3b6ea8"
_SPECIFIC_COLOR = "#d08c34"
_NEG_COLOR = "#b5473a"


def risk_decomposition_plot(decomp: RiskDecomposition, ax=None, title=None):
    """Horizontal bars: share of (active) variance from each factor and from
    specific risk.  Negative shares (hedging factors) are drawn in red."""
    fig, ax = _get_ax(ax)
    f = decomp.factors["pct_of_variance"].fillna(0.0) * 100
    s = decomp.assets["specific_contribution"].sum()
    total = decomp.total_risk**2
    spec_pct = 100 * s / total if total > 0 else 0.0
    labels = list(f.index) + ["specific"]
    vals = list(f.to_numpy()) + [spec_pct]
    colors = [_FACTOR_COLOR if v >= 0 else _NEG_COLOR for v in f.to_numpy()]
    colors.append(_SPECIFIC_COLOR)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel("% of variance")
    name = "tracking error" if decomp.active else "risk"
    unit = " (ann.)" if decomp.summary["annualized"] else ""
    ax.set_title(
        title
        or f"{name.capitalize()} {decomp.total_risk:.2%}{unit}: "
        f"{decomp.factor_share:.0%} factor, {1 - decomp.factor_share:.0%} specific"
    )
    return fig, ax


def exposure_plot(decomp: RiskDecomposition, ax=None, title=None):
    """Bars of the portfolio's (active) factor exposures ``B' a``."""
    fig, ax = _get_ax(ax)
    x = decomp.factors["exposure"]
    y = np.arange(len(x))[::-1]
    ax.barh(y, x.to_numpy(), color=[_FACTOR_COLOR if v >= 0 else _NEG_COLOR for v in x])
    ax.set_yticks(y)
    ax.set_yticklabels(list(x.index))
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel("exposure")
    ax.set_title(
        title or ("Active factor exposures" if decomp.active else "Factor exposures")
    )
    return fig, ax


def asset_contribution_plot(
    decomp: RiskDecomposition, top: int = 15, ax=None, title=None
):
    """The ``top`` assets by absolute variance contribution, split into
    factor and specific parts."""
    fig, ax = _get_ax(ax)
    a = decomp.assets
    total = decomp.total_risk**2
    sel = a["contribution"].abs().sort_values(ascending=False).index[: int(top)]
    tot = (
        a.loc[sel, "contribution"] / total * 100
        if total > 0
        else a.loc[sel, "contribution"] * 0
    )
    spec = a.loc[sel, "specific_contribution"] / total * 100 if total > 0 else tot * 0
    fac = tot - spec
    y = np.arange(len(sel))[::-1]
    ax.barh(y, fac.to_numpy(), color=_FACTOR_COLOR, label="factor")
    ax.barh(
        y, spec.to_numpy(), left=fac.to_numpy(), color=_SPECIFIC_COLOR, label="specific"
    )
    ax.set_yticks(y)
    ax.set_yticklabels([str(s) for s in sel])
    ax.axvline(0, color="0.3", lw=0.8)
    ax.set_xlabel("% of variance")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(title or f"Top {len(sel)} risk contributors")
    return fig, ax


def scree_plot(model: FactorModel, max_components: int = 20, ax=None, title=None):
    """PCA eigenvalue shares with the cumulative share and the selected
    number of factors."""
    if model.explained_variance is None:
        raise ValueError("scree_plot needs a PCA model (fit without factors=)")
    fig, ax = _get_ax(ax)
    ev = model.explained_variance.iloc[: int(max_components)]
    xs = np.arange(1, len(ev) + 1)
    k = model.n_factors
    ax.bar(
        xs, ev.to_numpy() * 100, color=[_FACTOR_COLOR if i <= k else "0.75" for i in xs]
    )
    ax2 = ax.twinx()
    ax2.plot(xs, ev.cumsum().to_numpy() * 100, color="0.2", marker="o", ms=3)
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("cumulative %")
    ax.axvline(k + 0.5, color=_NEG_COLOR, ls="--", lw=1)
    ax.set_xlabel("component")
    ax.set_ylabel("% of variance")
    ax.set_title(
        title
        or f"{k} factor{'s' if k != 1 else ''} explain "
        f"{model.explained_variance.iloc[:k].sum():.0%} of variance"
    )
    return fig, ax


def r_squared_plot(model: FactorModel, ax=None, title=None, bins: int = 20):
    """Histogram of per-asset R-squared (how factor-driven each asset is)."""
    fig, ax = _get_ax(ax)
    r2 = model.r_squared.clip(0, 1)
    ax.hist(r2.to_numpy(), bins=bins, range=(0, 1), color=_FACTOR_COLOR, alpha=0.85)
    ax.axvline(float(r2.median()), color=_NEG_COLOR, ls="--", lw=1, label="median")
    ax.set_xlabel("R² (share of variance from factors)")
    ax.set_ylabel("assets")
    ax.legend(frameon=False)
    ax.set_title(title or f"Factor R² across {len(r2)} assets")
    return fig, ax


def return_attribution_plot(attribution: pd.DataFrame, ax=None, title=None):
    """Cumulative (summed) factor, specific and total returns."""
    fig, ax = _get_ax(ax, figsize=(10, 5))
    cum = attribution.cumsum()
    for c in cum.columns:
        if c == "total":
            ax.plot(cum.index, cum[c], color="black", lw=2, label="total")
        elif c == "specific":
            ax.plot(cum.index, cum[c], color=_SPECIFIC_COLOR, lw=1.5, label="specific")
        else:
            ax.plot(cum.index, cum[c], lw=1, label=str(c))
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_ylabel("cumulative return (sum)")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax.set_title(title or "Return attribution")
    return fig, ax


def bias_plot(bt: RiskForecastBacktest, window: int | None = None, ax=None, title=None):
    """Rolling bias statistic of the model (and sample covariance) forecasts
    against the band expected for a correct model."""
    fig, ax = _get_ax(ax, figsize=(10, 4))
    rb = bt.rolling_bias(window)
    wnd = int(window or bt.rolling)
    half = 1.96 / np.sqrt(2.0 * wnd)
    ax.axhspan(1 - half, 1 + half, color="0.88", label=f"95% band ({wnd} periods)")
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.plot(rb.index, rb["z_model"], color=_FACTOR_COLOR, label="factor model")
    if "z_sample" in rb:
        ax.plot(
            rb.index, rb["z_sample"], color=_SPECIFIC_COLOR, lw=1, label="sample cov"
        )
    ax.set_ylabel("bias statistic")
    ax.legend(frameon=False, fontsize=8)
    s = bt.summary
    ax.set_title(
        title or f"Forecast bias {float(s['bias_model']):.2f} ({s['verdict_model']})"
    )
    return fig, ax


def factor_risk_dashboard(
    returns,
    weights,
    factors=None,
    benchmark=None,
    n_factors: int | None = None,
    halflife: float | None = None,
    periods_per_year: float = 252.0,
    top: int = 12,
    figsize=(14, 10),
):
    """Fit, decompose and draw a 2x2 summary.  Returns ``(fig, (model,
    decomposition))``."""
    model = fit_factor_model(
        returns,
        factors=factors,
        n_factors=n_factors,
        halflife=halflife,
        periods_per_year=periods_per_year,
    )
    dec = decompose_risk(model, weights, benchmark=benchmark)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    risk_decomposition_plot(dec, ax=axes[0, 0])
    exposure_plot(dec, ax=axes[0, 1])
    asset_contribution_plot(dec, top=top, ax=axes[1, 0])
    if model.explained_variance is not None:
        scree_plot(model, ax=axes[1, 1])
    else:
        r_squared_plot(model, ax=axes[1, 1])
    fig.tight_layout()
    return fig, (model, dec)
