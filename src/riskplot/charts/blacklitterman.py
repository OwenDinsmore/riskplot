"""Black-Litterman expected returns and allocations.

The Black-Litterman model starts from the returns the market is *implicitly*
forecasting -- the equilibrium excess returns that make the market-cap
portfolio mean-variance optimal -- and blends them with an investor's views
in proportion to how confident the investor is.

**Prior (reverse optimisation).**  With covariance :math:`\\Sigma`, market
weights :math:`w_m` and risk aversion :math:`\\delta`,

.. math::  \\Pi = \\delta\\,\\Sigma\\,w_m .

:func:`implied_risk_aversion` backs :math:`\\delta` out of a market Sharpe
ratio (:math:`\\delta = SR/\\sigma_m`) or an expected market excess return
(:math:`\\delta = (E[r_m]-r_f)/\\sigma_m^2`).

**Views.**  ``k`` linear views :math:`P\\mu = Q + \\varepsilon`,
:math:`\\varepsilon \\sim N(0, \\Omega)`.  An absolute view puts a single 1
in a row of ``P``; a relative view ("A beats B by 2%") puts +1 / -1.
:math:`\\Omega` can be

* ``"he_litterman"`` -- :math:`\\Omega = \\mathrm{diag}(P\\,\\tau\\Sigma\\,P')`,
  the view is as uncertain as the prior on that view portfolio;
* ``"idzorek"`` -- per-view confidences :math:`c_k\\in[0,1]` mapped to
  :math:`\\omega_k = \\frac{1-c_k}{c_k}\\,p_k\\tau\\Sigma p_k'` (the closed form
  of Idzorek's method: a single view at confidence ``c`` moves the weights
  exactly a fraction ``c`` of the way from the market portfolio to the
  100%-confidence portfolio; ``c = 1`` is a certain view, ``c = 0`` drops it);
* an explicit ``k x k`` matrix or length-``k`` diagonal.

**Posterior.**  With :math:`A = P\\tau\\Sigma P' + \\Omega`,

.. math::

   \\mu_{BL} &= \\Pi + \\tau\\Sigma P' A^{-1} (Q - P\\Pi), \\\\
   M &= \\tau\\Sigma - \\tau\\Sigma P' A^{-1} P\\tau\\Sigma, \\qquad
   \\Sigma_{BL} = \\Sigma + M .

This form allows certain views (:math:`\\Omega` singular).  When
:math:`\\Omega` is invertible the precision ("master formula") form
:math:`\\mu_{BL} = [(\\tau\\Sigma)^{-1}+P'\\Omega^{-1}P]^{-1}
[(\\tau\\Sigma)^{-1}\\Pi + P'\\Omega^{-1}Q]` is evaluated as well and the
largest disagreement is reported in ``formula_agreement``.

**Allocation.**  Unconstrained mean-variance weights
:math:`w^* = (\\delta\\,\\Sigma_w)^{-1}\\mu_{BL}` with :math:`\\Sigma_w` either
the prior :math:`\\Sigma` (``weights_cov="prior"``: no views give back
:math:`w_m` exactly) or :math:`\\Sigma_{BL}` (``"posterior"``, He & Litterman
1999: no views give :math:`w_m/(1+\\tau)`).  In both cases the change in
weights is a sum of view portfolios, :math:`w^* = c\\,w_m + P'\\Lambda`, so
``view_tilts`` attributes the tilt exactly to each view, and
``return_contributions`` splits :math:`\\mu_{BL} - \\Pi` exactly by view.

All returns are *excess* returns over the risk-free rate, in the same units
and horizon as the covariance (e.g. annualised).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "implied_risk_aversion",
    "implied_returns",
    "black_litterman",
    "BlackLittermanResult",
    "bl_returns_plot",
    "bl_weights_plot",
    "bl_view_contribution_plot",
    "bl_views_plot",
    "black_litterman_dashboard",
]

_OMEGA_METHODS = ("he_litterman", "idzorek")


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------


def _cov(cov, names=None) -> pd.DataFrame:
    if isinstance(cov, pd.DataFrame):
        if list(cov.index) != list(cov.columns):
            raise ValueError("cov must have identical index and columns")
        c = cov.astype(float)
    else:
        a = np.asarray(cov, dtype=float)
        if a.ndim != 2 or a.shape[0] != a.shape[1]:
            raise ValueError("cov must be a square matrix")
        if names is None:
            names = [f"asset_{i}" for i in range(a.shape[0])]
        names = list(names)
        if len(names) != a.shape[0]:
            raise ValueError("names length does not match cov")
        c = pd.DataFrame(a, index=names, columns=names)
    if c.shape[0] < 1:
        raise ValueError("cov is empty")
    if len(set(c.index)) != c.shape[0]:
        raise ValueError("cov has duplicate asset names")
    v = c.to_numpy()
    if not np.all(np.isfinite(v)):
        raise ValueError("cov contains non-finite values")
    if not np.allclose(v, v.T, rtol=1e-8, atol=1e-12):
        raise ValueError("cov must be symmetric")
    try:
        np.linalg.cholesky((v + v.T) / 2.0)
    except np.linalg.LinAlgError:
        raise ValueError("cov must be positive definite") from None
    return pd.DataFrame((v + v.T) / 2.0, index=c.index, columns=c.columns)


def _market_weights(weights, names: Sequence) -> pd.Series:
    """Market-cap weights (or raw caps) aligned to ``names``, normalised."""
    if isinstance(weights, Mapping) and not isinstance(weights, pd.Series):
        weights = pd.Series(dict(weights), dtype=float)
    if isinstance(weights, pd.Series):
        missing = [n for n in names if n not in weights.index]
        extra = [n for n in weights.index if n not in set(names)]
        if missing or extra:
            raise ValueError(
                f"market weights / cov assets differ (missing {missing}, extra {extra})"
            )
        w = weights.reindex(names).astype(float)
    else:
        a = np.asarray(weights, dtype=float).ravel()
        if a.size != len(names):
            raise ValueError("market weights length does not match cov")
        w = pd.Series(a, index=list(names))
    if not np.all(np.isfinite(w.to_numpy())):
        raise ValueError("market weights contain non-finite values")
    if (w < 0).any():
        raise ValueError("market weights / caps must be non-negative")
    s = float(w.sum())
    if s <= 0:
        raise ValueError("market weights sum to zero")
    return w / s


def implied_risk_aversion(
    cov,
    market_weights,
    sharpe: float | None = None,
    market_excess_return: float | None = None,
    names=None,
) -> float:
    """Risk aversion ``delta`` implied by the market portfolio.

    Give exactly one of ``sharpe`` (market Sharpe ratio: ``delta = SR/sigma_m``)
    or ``market_excess_return`` (``delta = (E[r_m] - r_f)/sigma_m**2``), in the
    units of ``cov``.
    """
    if (sharpe is None) == (market_excess_return is None):
        raise ValueError("give exactly one of sharpe or market_excess_return")
    c = _cov(cov, names)
    w = _market_weights(market_weights, list(c.index)).to_numpy()
    var = float(w @ c.to_numpy() @ w)
    if sharpe is not None:
        if not np.isfinite(sharpe) or sharpe <= 0:
            raise ValueError("sharpe must be positive")
        return float(sharpe) / math.sqrt(var)
    if not np.isfinite(market_excess_return) or market_excess_return <= 0:
        raise ValueError("market_excess_return must be positive")
    return float(market_excess_return) / var


def implied_returns(cov, market_weights, delta: float = 2.5, names=None) -> pd.Series:
    """Equilibrium excess returns ``Pi = delta * Sigma @ w_m`` (reverse optimisation)."""
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive")
    c = _cov(cov, names)
    w = _market_weights(market_weights, list(c.index))
    return pd.Series(
        delta * c.to_numpy() @ w.to_numpy(), index=c.index, name="implied_return"
    )


def _parse_views(views, P, Q, names):
    """Return (P array k x n, Q array k, view labels, confidences or None)."""
    idx = {n: i for i, n in enumerate(names)}
    if views is not None and (P is not None or Q is not None):
        raise ValueError("give either views or P/Q, not both")
    if views is None and P is None and Q is None:
        return np.zeros((0, len(names))), np.zeros(0), [], None
    if views is not None:
        if isinstance(views, Mapping):
            views = [views]
        rows, q, labels, conf = [], [], [], []
        for j, v in enumerate(views):
            if not isinstance(v, Mapping):
                raise TypeError("each view must be a mapping")
            assets = v.get("assets")
            if isinstance(assets, str):
                assets = {assets: 1.0}
            if not isinstance(assets, Mapping) or not assets:
                raise ValueError(f"view {j}: 'assets' must be a non-empty mapping")
            if "return" not in v:
                raise ValueError(f"view {j}: missing 'return'")
            row = np.zeros(len(names))
            for a, coef in assets.items():
                if a not in idx:
                    raise ValueError(f"view {j}: unknown asset {a!r}")
                row[idx[a]] += float(coef)
            rows.append(row)
            q.append(float(v["return"]))
            labels.append(str(v.get("label", _default_label(assets))))
            conf.append(v.get("confidence"))
        Pm, Qv = np.array(rows), np.array(q)
        confs = None
        if any(c is not None for c in conf):
            if any(c is None for c in conf):
                raise ValueError("give a confidence for every view or for none")
            confs = np.array(conf, dtype=float)
    else:
        if P is None or Q is None:
            raise ValueError("P and Q must be given together")
        if isinstance(P, pd.DataFrame):
            unknown = [c for c in P.columns if c not in idx]
            if unknown:
                raise ValueError(f"P has unknown assets {unknown}")
            labels = [str(i) for i in P.index]
            Pm = P.reindex(columns=names, fill_value=0.0).to_numpy(dtype=float)
        else:
            Pm = np.atleast_2d(np.asarray(P, dtype=float))
            if Pm.shape[1] != len(names):
                raise ValueError("P must have one column per asset")
            labels = [f"view {i + 1}" for i in range(Pm.shape[0])]
        Qv = np.asarray(Q, dtype=float).ravel()
        if Qv.size != Pm.shape[0]:
            raise ValueError("Q must have one entry per row of P")
        confs = None
    if not (np.all(np.isfinite(Pm)) and np.all(np.isfinite(Qv))):
        raise ValueError("views contain non-finite values")
    if np.any(np.all(Pm == 0, axis=1)):
        raise ValueError("a view has all-zero asset coefficients")
    return Pm, Qv, labels, confs


def _default_label(assets: Mapping) -> str:
    items = list(assets.items())
    if len(items) == 1:
        return f"{items[0][0]}"
    pos = [a for a, c in items if c > 0]
    neg = [a for a, c in items if c < 0]
    if pos and neg:
        return f"{'+'.join(map(str, pos))} vs {'+'.join(map(str, neg))}"
    return "+".join(str(a) for a, _ in items)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


@dataclass
class BlackLittermanResult:
    """Output of :func:`black_litterman`.

    Attributes
    ----------
    market_weights, prior, posterior : Series
        ``w_m``, ``Pi`` and ``mu_BL`` per asset.
    posterior_cov : DataFrame
        ``Sigma_BL = Sigma + M`` (predictive covariance of returns).
    mean_cov : DataFrame
        ``M``, the posterior covariance of the mean.
    weights : Series
        Unconstrained mean-variance weights on ``mu_BL``.
    weight_change : Series
        ``weights - market_weights``.
    views : DataFrame
        Per view: ``q`` (view), ``prior`` (``P Pi``), ``posterior``
        (``P mu_BL``), ``gap_closed`` (share of the prior-to-view gap the
        posterior closed), ``omega`` (view variance), ``confidence`` (Idzorek
        input, else NaN) and ``lambda`` (view-portfolio weight in the tilt).
    view_tilts : DataFrame
        assets x views; column ``k`` is ``p_k * lambda_k``.  The weights equal
        ``base_weights + view_tilts.sum(axis=1)`` exactly.
    base_weights : Series
        The no-views portfolio: ``market_weights`` (``weights_cov="prior"``)
        or ``market_weights / (1 + tau)`` (``"posterior"``) for the
        equilibrium prior; ``(delta Sigma)^-1 prior`` (times the same scale)
        for a user-supplied prior.
    return_contributions : DataFrame
        assets x views; sums across views to ``posterior - prior``.
    formula_agreement : float
        Max abs difference between the two posterior formulas (NaN when
        ``Omega`` is singular or there are no views).
    """

    cov: pd.DataFrame
    market_weights: pd.Series
    delta: float
    tau: float
    prior: pd.Series
    posterior: pd.Series
    mean_cov: pd.DataFrame
    posterior_cov: pd.DataFrame
    P: pd.DataFrame
    Q: pd.Series
    omega: pd.DataFrame
    views: pd.DataFrame
    weights: pd.Series
    weight_change: pd.Series
    base_weights: pd.Series
    view_tilts: pd.DataFrame
    return_contributions: pd.DataFrame
    weights_cov: str
    omega_method: str
    formula_agreement: float

    @property
    def n_views(self) -> int:
        return int(self.P.shape[0])

    def summary(self) -> pd.DataFrame:
        """Per-asset table: market weight, prior, posterior, weights, change."""
        return pd.DataFrame(
            {
                "market_weight": self.market_weights,
                "prior_return": self.prior,
                "posterior_return": self.posterior,
                "return_change": self.posterior - self.prior,
                "bl_weight": self.weights,
                "weight_change": self.weight_change,
                "posterior_vol": np.sqrt(np.diag(self.posterior_cov.to_numpy())),
            }
        )


def _omega(omega, confidences, Pm, tauS):
    k = Pm.shape[0]
    if k == 0:
        label = omega if isinstance(omega, str) else "none"
        return np.zeros((0, 0)), np.zeros(0, dtype=bool), label, np.zeros(0)
    pvar = np.einsum("ij,jk,ik->i", Pm, tauS, Pm)
    method = omega if (omega is None or isinstance(omega, str)) else None
    if method is None and omega is not None:
        if confidences is not None:
            raise ValueError("give view confidences or an explicit omega, not both")
        o = np.asarray(omega, dtype=float)
        if o.ndim <= 1:
            o = np.diag(np.atleast_1d(o))
        if o.shape != (k, k):
            raise ValueError(f"omega must be {k}x{k} or a length-{k} diagonal")
        if not np.all(np.isfinite(o)):
            raise ValueError("omega contains non-finite values")
        if not np.allclose(o, o.T, atol=1e-14):
            raise ValueError("omega must be symmetric")
        o = (o + o.T) / 2.0
        if k and np.linalg.eigvalsh(o).min() < -1e-12 * max(1.0, np.abs(o).max()):
            raise ValueError("omega must be positive semi-definite")
        return o, np.ones(k, dtype=bool), "explicit", np.full(k, np.nan)
    if method is None:
        method = "idzorek" if confidences is not None else "he_litterman"
    if method not in _OMEGA_METHODS:
        raise ValueError(f"omega must be one of {_OMEGA_METHODS} or a matrix")
    if method == "he_litterman":
        if confidences is not None:
            raise ValueError(
                "view confidences need omega='idzorek' (he_litterman ignores them)"
            )
        return np.diag(pvar), np.ones(k, dtype=bool), method, np.full(k, np.nan)
    if confidences is None:
        raise ValueError("omega='idzorek' needs a 'confidence' for every view")
    c = np.asarray(confidences, dtype=float)
    if np.any(~np.isfinite(c)) or np.any(c < 0) or np.any(c > 1):
        raise ValueError("confidences must lie in [0, 1]")
    active = c > 0
    diag = np.zeros(k)
    diag[active] = (1.0 - c[active]) / c[active] * pvar[active]
    return np.diag(diag), active, method, c


def black_litterman(
    cov,
    market_weights,
    views=None,
    *,
    P=None,
    Q=None,
    delta: float | None = None,
    sharpe: float | None = None,
    market_excess_return: float | None = None,
    tau: float = 0.05,
    omega=None,
    prior=None,
    weights_cov: str = "prior",
    names=None,
) -> BlackLittermanResult:
    """Blend equilibrium returns with views (Black-Litterman).

    Parameters
    ----------
    cov : DataFrame or array
        Covariance of asset excess returns (positive definite).
    market_weights : Series, mapping or array
        Market-cap weights or raw market caps (normalised to sum to one).
    views : list of mappings, optional
        Each ``{"assets": {"A": 1} or "A" or {"A": 1, "B": -1}, "return": q,
        "confidence": c (optional, 0..1), "label": str (optional)}``.
    P, Q : optional
        Alternatively the pick matrix (DataFrame with asset columns, or array)
        and view returns.
    delta : float, optional
        Risk aversion.  Otherwise implied from ``sharpe`` or
        ``market_excess_return`` (see :func:`implied_risk_aversion`); 2.5 if
        none is given.
    tau : float
        Scale of the uncertainty in the prior mean (``tau * Sigma``).
    omega : "he_litterman", "idzorek", matrix, diagonal, or None
        View uncertainty.  ``None`` picks ``"idzorek"`` when the views carry
        confidences and ``"he_litterman"`` otherwise.
    prior : Series, optional
        Use these prior returns instead of ``delta * Sigma @ w_m``.
    weights_cov : {"prior", "posterior"}
        Covariance used for the unconstrained optimal weights.
    """
    c = _cov(cov, names)
    assets = list(c.index)
    w_m = _market_weights(market_weights, assets)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive")
    if weights_cov not in ("prior", "posterior"):
        raise ValueError("weights_cov must be 'prior' or 'posterior'")
    if delta is None:
        if sharpe is None and market_excess_return is None:
            delta = 2.5
        else:
            delta = implied_risk_aversion(
                c, w_m, sharpe=sharpe, market_excess_return=market_excess_return
            )
    elif sharpe is not None or market_excess_return is not None:
        raise ValueError("give delta or sharpe/market_excess_return, not both")
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive")

    S = c.to_numpy()
    wm = w_m.to_numpy()
    if prior is None:
        pi = delta * S @ wm
    else:
        pr = pd.Series(prior, dtype=float) if isinstance(prior, Mapping) else prior
        if isinstance(pr, pd.Series):
            if set(pr.index) != set(assets):
                raise ValueError("prior must cover exactly the cov assets")
            pi = pr.reindex(assets).to_numpy(dtype=float)
        else:
            pi = np.asarray(pr, dtype=float).ravel()
            if pi.size != len(assets):
                raise ValueError("prior length does not match cov")
        if not np.all(np.isfinite(pi)):
            raise ValueError("prior contains non-finite values")

    Pm, Qv, labels, confs = _parse_views(views, P, Q, assets)
    k = Pm.shape[0]
    tauS = tau * S
    Om, active, method, conf_out = _omega(omega, confs, Pm, tauS)

    n = len(assets)
    contrib = np.zeros((n, k))
    gap = Qv - Pm @ pi
    agreement = float("nan")
    if active.any():
        Pa, Oa, ga = Pm[active], Om[np.ix_(active, active)], gap[active]
        A = Pa @ tauS @ Pa.T + Oa
        if np.linalg.cond(A) > 1e12:
            raise ValueError(
                "views are redundant or conflicting with certainty "
                "(P tau Sigma P' + Omega is singular)"
            )
        Ainv = np.linalg.inv(A)
        G = tauS @ Pa.T @ Ainv  # n x k_active
        mu = pi + G @ ga
        M = tauS - G @ Pa @ tauS
        contrib[:, active] = G * ga[None, :]
        if np.linalg.eigvalsh(Oa).min() > 1e-14 * max(1.0, np.abs(Oa).max()):
            Oinv = np.linalg.inv(Oa)
            prec = np.linalg.inv(tauS) + Pa.T @ Oinv @ Pa
            M2 = np.linalg.inv(prec)
            mu2 = M2 @ (np.linalg.solve(tauS, pi) + Pa.T @ Oinv @ Qv[active])
            agreement = float(
                max(np.abs(mu - mu2).max(), np.abs(M - M2).max() / max(tau, 1e-300))
            )
    else:
        mu, M = pi.copy(), tauS.copy()
    M = (M + M.T) / 2.0
    S_bl = S + M
    Sw = S if weights_cov == "prior" else S_bl
    w = np.linalg.solve(delta * Sw, mu)

    # exact tilt decomposition w = base + P' lambda, where base is the
    # no-views portfolio (w_m, or w_m / (1 + tau) with the posterior covariance,
    # when the prior is the market equilibrium)
    scale = 1.0 if weights_cov == "prior" else 1.0 / (1.0 + tau)
    base = scale * np.linalg.solve(delta * S, pi)
    lam = np.zeros(k)
    if active.any():
        sol, *_ = np.linalg.lstsq(Pa.T, w - base, rcond=None)
        lam[active] = sol
    tilts = Pm.T * lam[None, :]

    post_view = Pm @ mu
    with np.errstate(divide="ignore", invalid="ignore"):
        closed = np.where(np.abs(gap) > 1e-15, (post_view - Pm @ pi) / gap, np.nan)
    vlabels = _unique(labels)
    view_table = pd.DataFrame(
        {
            "q": Qv,
            "prior": Pm @ pi,
            "posterior": post_view,
            "gap_closed": closed,
            "omega": np.diag(Om) if k else np.zeros(0),
            "confidence": conf_out,
            "lambda": lam,
            "active": active,
        },
        index=pd.Index(vlabels, name="view"),
    )
    return BlackLittermanResult(
        cov=c,
        market_weights=w_m.rename("market_weight"),
        delta=float(delta),
        tau=float(tau),
        prior=pd.Series(pi, index=assets, name="prior"),
        posterior=pd.Series(mu, index=assets, name="posterior"),
        mean_cov=pd.DataFrame(M, index=assets, columns=assets),
        posterior_cov=pd.DataFrame(S_bl, index=assets, columns=assets),
        P=pd.DataFrame(Pm, index=vlabels, columns=assets),
        Q=pd.Series(Qv, index=vlabels, name="Q"),
        omega=pd.DataFrame(Om, index=vlabels, columns=vlabels),
        views=view_table,
        weights=pd.Series(w, index=assets, name="bl_weight"),
        weight_change=pd.Series(w - wm, index=assets, name="weight_change"),
        base_weights=pd.Series(base, index=assets, name="base_weight"),
        view_tilts=pd.DataFrame(tilts, index=assets, columns=vlabels),
        return_contributions=pd.DataFrame(contrib, index=assets, columns=vlabels),
        weights_cov=weights_cov,
        omega_method=method,
        formula_agreement=agreement,
    )


def _unique(labels):
    seen, out = {}, []
    for lab in labels:
        if lab in seen:
            seen[lab] += 1
            out.append(f"{lab} ({seen[lab]})")
        else:
            seen[lab] = 1
            out.append(lab)
    return out


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

_PRIOR = "#7F8C8D"
_POST = "#2471A3"
_NEG = "#C0392B"
_POS = "#2E8B57"


def _ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _check(result):
    if not isinstance(result, BlackLittermanResult):
        raise TypeError("result must be a BlackLittermanResult")


def bl_returns_plot(
    result: BlackLittermanResult,
    ax=None,
    figsize=(9, 5),
    pct: bool = True,
    title: str | None = "Implied vs Black-Litterman returns",
):
    """Grouped bars of prior (equilibrium) and posterior expected returns, with
    absolute views marked."""
    _check(result)
    fig, ax = _ax(ax, figsize)
    s = 100.0 if pct else 1.0
    x = np.arange(len(result.prior))
    ax.bar(x - 0.2, result.prior * s, 0.4, color=_PRIOR, label="implied (prior)")
    ax.bar(x + 0.2, result.posterior * s, 0.4, color=_POST, label="Black-Litterman")
    first = True
    for j, (_, row) in enumerate(result.P.iterrows()):
        nz = np.flatnonzero(row.to_numpy())
        if len(nz) == 1 and np.isclose(row.iloc[nz[0]], 1.0):
            ax.scatter(
                [nz[0] + 0.2],
                [result.Q.iloc[j] * s],
                marker="D",
                color="black",
                zorder=3,
                label="absolute view" if first else None,
            )
            first = False
    ax.set_xticks(x)
    ax.set_xticklabels(list(result.prior.index), rotation=45, ha="right")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("expected excess return (%)" if pct else "expected excess return")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return fig, ax


def bl_weights_plot(
    result: BlackLittermanResult,
    ax=None,
    figsize=(9, 5),
    pct: bool = True,
    title: str | None = "Market vs Black-Litterman weights",
):
    """Market and posterior weights side by side, with the change annotated."""
    _check(result)
    fig, ax = _ax(ax, figsize)
    s = 100.0 if pct else 1.0
    x = np.arange(len(result.weights))
    ax.bar(x - 0.2, result.market_weights * s, 0.4, color=_PRIOR, label="market")
    ax.bar(x + 0.2, result.weights * s, 0.4, color=_POST, label="Black-Litterman")
    for xi, d, top in zip(
        x,
        result.weight_change * s,
        np.maximum(result.market_weights, result.weights) * s,
    ):
        if abs(d) > 1e-9 * s:
            ax.annotate(
                f"{d:+.1f}" if pct else f"{d:+.3g}",
                (xi, max(top, 0)),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=_POS if d > 0 else _NEG,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(list(result.weights.index), rotation=45, ha="right")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("weight (%)" if pct else "weight")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return fig, ax


def bl_view_contribution_plot(
    result: BlackLittermanResult,
    ax=None,
    figsize=(9, 5),
    pct: bool = True,
    kind: str = "returns",
    title: str | None = None,
):
    """Stacked bars splitting each asset's change by view.

    ``kind="returns"`` stacks ``return_contributions`` (sums to posterior -
    prior); ``kind="weights"`` stacks ``view_tilts``.
    """
    _check(result)
    if kind not in ("returns", "weights"):
        raise ValueError("kind must be 'returns' or 'weights'")
    fig, ax = _ax(ax, figsize)
    data = result.return_contributions if kind == "returns" else result.view_tilts
    s = 100.0 if pct else 1.0
    x = np.arange(data.shape[0])
    pos_base = np.zeros(len(x))
    neg_base = np.zeros(len(x))
    cmap = plt.get_cmap("tab10")
    for j, col in enumerate(data.columns):
        v = data[col].to_numpy() * s
        base = np.where(v >= 0, pos_base, neg_base)
        ax.bar(x, v, 0.6, bottom=base, color=cmap(j % 10), label=str(col))
        pos_base += np.where(v >= 0, v, 0)
        neg_base += np.where(v < 0, v, 0)
    total = data.sum(axis=1).to_numpy() * s
    ax.scatter(x, total, marker="_", s=300, color="black", zorder=3, label="total")
    ax.set_xticks(x)
    ax.set_xticklabels(list(data.index), rotation=45, ha="right")
    ax.axhline(0, color="grey", lw=0.8)
    unit = " (%)" if pct else ""
    ax.set_ylabel(
        ("return change" if kind == "returns" else "weight tilt") + unit,
    )
    if data.shape[1]:
        ax.legend(fontsize=8)
    if title is None:
        title = "Return change by view" if kind == "returns" else "Weight tilt by view"
    if title:
        ax.set_title(title)
    return fig, ax


def bl_views_plot(
    result: BlackLittermanResult,
    ax=None,
    figsize=(8, 4),
    pct: bool = True,
    title: str | None = "Views: prior, stated, posterior",
):
    """For each view portfolio: the prior-implied return, the stated view and
    where the posterior landed (with the share of the gap closed)."""
    _check(result)
    fig, ax = _ax(ax, figsize)
    v = result.views
    s = 100.0 if pct else 1.0
    y = np.arange(len(v))
    for yi, (_, r) in zip(y, v.iterrows()):
        ax.plot([r["prior"] * s, r["q"] * s], [yi, yi], color="lightgrey", lw=4)
    ax.scatter(v["prior"] * s, y, color=_PRIOR, label="prior", zorder=3)
    ax.scatter(v["q"] * s, y, color="black", marker="D", label="view", zorder=3)
    ax.scatter(v["posterior"] * s, y, color=_POST, label="posterior", zorder=4)
    for yi, (_, r) in zip(y, v.iterrows()):
        if np.isfinite(r["gap_closed"]):
            ax.annotate(
                f"{r['gap_closed']:.0%}",
                (r["posterior"] * s, yi),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set_yticks(y)
    ax.set_yticklabels(list(v.index))
    ax.set_ylim(-0.7, max(len(v) - 0.3, 0.7))
    ax.set_xlabel("view-portfolio return (%)" if pct else "view-portfolio return")
    ax.legend(fontsize=8, loc="best")
    if title:
        ax.set_title(title)
    return fig, ax


def black_litterman_dashboard(
    result: BlackLittermanResult, figsize=(15, 10), pct: bool = True
):
    """2x2 grid: returns, weights, return change by view, view diagnostics.
    Returns ``(fig, axes_dict)``."""
    _check(result)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    out = {
        "returns": axes[0, 0],
        "weights": axes[0, 1],
        "contributions": axes[1, 0],
        "views": axes[1, 1],
    }
    bl_returns_plot(result, ax=out["returns"], pct=pct)
    bl_weights_plot(result, ax=out["weights"], pct=pct)
    bl_view_contribution_plot(result, ax=out["contributions"], pct=pct)
    if result.n_views:
        bl_views_plot(result, ax=out["views"], pct=pct)
    else:
        out["views"].set_visible(False)
    fig.suptitle(
        f"Black-Litterman (delta={result.delta:.2f}, tau={result.tau:g}, "
        f"omega={result.omega_method})"
    )
    fig.tight_layout()
    return fig, out
