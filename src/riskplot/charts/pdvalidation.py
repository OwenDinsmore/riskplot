"""PD model validation: calibration, discrimination, concentration, stability.

Validation toolkit for probability-of-default (PD) rating systems in the style
of the ECB/EBA IRB validation reporting and IFRS 9 back-testing:

* **Calibration per grade** -- one-sided binomial test, Jeffreys test (ECB
  instructions for reporting validation results), optional asset-correlation
  (Vasicek) adjusted test, Jeffreys interval for the observed default rate
  (ODR) and a green/yellow/red traffic light.
* **Portfolio calibration** -- Hosmer-Lemeshow over grades, Spiegelhalter Z
  on obligor-level PDs, total defaults vs expected (normal approximation to
  the Poisson-binomial with Volkova's skewness correction).
* **Rank ordering** -- adjacent-grade ODR inversions with a one-sided
  two-proportion test.
* **Discrimination** -- AUC with DeLong standard error, accuracy ratio
  (Gini = 2 AUC - 1) with confidence interval, the ECB "AUC drop" test
  against the AUC at initial validation, and a paired DeLong comparison of
  two scores on the same obligors.
* **Concentration** -- Herfindahl index of obligors (or exposure) across
  grades, normalised HHI and largest-grade share.
* **Stability** -- population stability index (PSI) of the grade mix between
  a reference and each later period, with per-grade contributions.

All tests are computed in numpy/scipy; no scikit-learn is required.  Plots use
matplotlib and accept an optional ``ax``.

Conventions: ``pd`` is the predicted 1-year PD per obligor, ``default`` is the
0/1 default flag observed over the following year.  Small calibration p-values
mean the PD is *too low* (defaults exceed what the PD allows); the
``p_over`` columns test the other direction (PD too conservative).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "master_scale",
    "grade_calibration",
    "calibration_tests",
    "rank_ordering",
    "auc_delong",
    "compare_auc",
    "auc_drop_test",
    "grade_concentration",
    "population_stability",
    "PDValidation",
    "plot_grade_calibration",
    "plot_traffic_light",
    "plot_cap_curve",
    "plot_grade_mix",
    "pdvalidation_dashboard",
]

#: Default master-scale grade boundaries (PD upper edges), roughly geometric.
DEFAULT_EDGES = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    1.0,
)

TRAFFIC_COLOURS = {"green": "#2e9e44", "yellow": "#e8b417", "red": "#d1342f"}


# ---------------------------------------------------------------------------
# input handling
# ---------------------------------------------------------------------------


def _check_inputs(pd_: Any, default: Any) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pd_, dtype=float).ravel()
    y = np.asarray(default, dtype=float).ravel()
    if p.shape != y.shape:
        raise ValueError(f"pd and default lengths differ: {p.size} vs {y.size}")
    if p.size == 0:
        raise ValueError("no observations")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("pd must be finite and within [0, 1]")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("default must be 0/1 (or boolean)")
    return p, y


def master_scale(
    pd_: Any,
    edges: Sequence[float] = DEFAULT_EDGES,
    labels: Sequence[str] | None = None,
) -> np.ndarray:
    """Map PDs to master-scale grades.

    ``edges`` are increasing upper PD bounds; a PD equal to an edge falls into
    that edge's grade.  The last edge must be at least the largest PD.
    Labels default to ``"G01"``, ``"G02"``, ... (sortable).
    """
    p = np.asarray(pd_, dtype=float).ravel()
    e = np.asarray(edges, dtype=float)
    if e.ndim != 1 or e.size == 0 or np.any(np.diff(e) <= 0):
        raise ValueError("edges must be a non-empty, strictly increasing sequence")
    if p.size and p.max() > e[-1]:
        raise ValueError("largest pd exceeds the last master-scale edge")
    if labels is None:
        labels = [f"G{i + 1:02d}" for i in range(e.size)]
    if len(labels) != e.size:
        raise ValueError("labels must match edges")
    idx = np.searchsorted(e, p, side="left")
    return np.asarray(labels, dtype=object)[idx]


def _grades(p: np.ndarray, grade: Any) -> np.ndarray:
    if grade is None:
        return master_scale(p)
    g = np.asarray(grade, dtype=object).ravel()
    if g.size != p.size:
        raise ValueError("grade length differs from pd")
    return g


def _ordered_grades(g: np.ndarray, p: np.ndarray) -> list:
    """Grades sorted by mean PD (ties broken by label)."""
    frame = pd.DataFrame({"g": g, "p": p})
    means = frame.groupby("g", sort=False)["p"].mean()
    return sorted(means.index, key=lambda k: (means[k], str(k)))


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------


def _jeffreys_interval(d: np.ndarray, n: np.ndarray, level: float):
    a = (1 - level) / 2
    lo = np.where(d > 0, stats.beta.ppf(a, d + 0.5, n - d + 0.5), 0.0)
    hi = np.where(d < n, stats.beta.ppf(1 - a, d + 0.5, n - d + 0.5), 1.0)
    return lo, hi


def _traffic(p_under: np.ndarray, yellow: float, red: float) -> np.ndarray:
    out = np.full(p_under.shape, "green", dtype=object)
    out[p_under < yellow] = "yellow"
    out[p_under < red] = "red"
    return out


def _vasicek_p(odr: np.ndarray, pdg: np.ndarray, rho: float) -> np.ndarray:
    """P(default rate >= odr) in the one-factor Vasicek model (large n)."""
    if not 0 < rho < 1:
        raise ValueError("rho must be in (0, 1)")
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (
            np.sqrt(1 - rho) * stats.norm.ppf(np.clip(odr, 0, 1))
            - stats.norm.ppf(np.clip(pdg, 1e-300, 1 - 1e-16))
        ) / np.sqrt(rho)
    p = stats.norm.sf(x)
    p = np.where(odr <= 0, 1.0, p)
    p = np.where(odr >= 1, np.where(pdg >= 1, 1.0, 0.0), p)
    return p


def grade_calibration(
    pd_: Any,
    default: Any,
    grade: Any = None,
    *,
    grade_pd: dict | None = None,
    level: float = 0.95,
    yellow: float = 0.05,
    red: float = 0.01,
    rho: float | None = None,
) -> pd.DataFrame:
    """Per-grade calibration table.

    Parameters
    ----------
    pd_, default:
        Obligor PDs and 0/1 default flags.
    grade:
        Grade labels; derived with :func:`master_scale` when omitted.
    grade_pd:
        Optional mapping grade -> PD to test against (e.g. the master-scale
        PD).  Defaults to the mean obligor PD of the grade.
    level:
        Confidence level of the Jeffreys ODR interval.
    yellow, red:
        Traffic-light cut-offs on the one-sided binomial p-value.
    rho:
        Asset correlation for the Vasicek-adjusted test (e.g. Basel 0.12-0.24
        for corporates).  Adds a ``p_vasicek`` column when given.

    Returns
    -------
    DataFrame indexed by grade (ordered by PD) with ``n``, ``defaults``,
    ``pd``, ``odr``, ``expected``, ``odr_lo``/``odr_hi``, ``p_binomial``
    (H0: PD not too low), ``p_binomial_over`` (H0: PD not too high),
    ``p_jeffreys``, ``p_jeffreys_over``, ``traffic_light`` and optionally
    ``p_vasicek``.
    """
    p, y = _check_inputs(pd_, default)
    g = _grades(p, grade)
    order = _ordered_grades(g, p)
    frame = pd.DataFrame({"g": g, "p": p, "y": y})
    agg = frame.groupby("g", sort=False).agg(
        n=("y", "size"), defaults=("y", "sum"), pd=("p", "mean")
    )
    agg = agg.loc[order]
    if grade_pd is not None:
        missing = [k for k in agg.index if k not in grade_pd]
        if missing:
            raise ValueError(f"grade_pd lacks grades: {missing}")
        agg["pd"] = [float(grade_pd[k]) for k in agg.index]
    n = agg["n"].to_numpy(float)
    d = agg["defaults"].to_numpy(float)
    pdg = agg["pd"].to_numpy(float)
    agg["defaults"] = d.astype(int)
    agg["odr"] = d / n
    agg["expected"] = n * pdg
    lo, hi = _jeffreys_interval(d, n, level)
    agg["odr_lo"], agg["odr_hi"] = lo, hi
    agg["p_binomial"] = stats.binom.sf(d - 1, n, pdg)
    agg["p_binomial_over"] = stats.binom.cdf(d, n, pdg)
    jeff = stats.beta.cdf(pdg, d + 0.5, n - d + 0.5)
    agg["p_jeffreys"] = jeff
    agg["p_jeffreys_over"] = 1 - jeff
    if rho is not None:
        agg["p_vasicek"] = _vasicek_p(d / n, pdg, rho)
    agg["traffic_light"] = _traffic(agg["p_binomial"].to_numpy(), yellow, red)
    agg.index.name = "grade"
    return agg


def _poisson_binomial_sf(k: float, p: np.ndarray) -> float:
    """P(X >= k), X ~ Poisson-binomial(p): refined normal approximation."""
    mu = p.sum()
    var = (p * (1 - p)).sum()
    if var <= 0:
        return float(k <= mu)
    sd = np.sqrt(var)
    gamma = (p * (1 - p) * (1 - 2 * p)).sum() / sd**3
    x = (k - 0.5 - mu) / sd
    cdf = stats.norm.cdf(x) + gamma * (1 - x**2) * stats.norm.pdf(x) / 6
    return float(np.clip(1 - cdf, 0.0, 1.0))


def calibration_tests(
    pd_: Any, default: Any, grade: Any = None, *, hl_df: str = "k"
) -> dict:
    """Portfolio-level calibration tests.

    Returns a dict with ``defaults``, ``expected``, ``odr``, ``avg_pd``,
    ``p_total`` (total defaults too high), ``p_total_over`` (too low),
    ``hosmer_lemeshow``/``hl_df``/``p_hl`` over grades and
    ``spiegelhalter_z``/``p_spiegelhalter`` (two-sided) on obligor PDs.

    ``hl_df="k"`` uses K degrees of freedom (out-of-sample PDs, the usual
    validation setting); ``"k-2"`` is the in-sample Hosmer-Lemeshow choice.
    """
    p, y = _check_inputs(pd_, default)
    g = _grades(p, grade)
    cal = grade_calibration(p, y, g)
    n = cal["n"].to_numpy(float)
    d = cal["defaults"].to_numpy(float)
    pdg = cal["pd"].to_numpy(float)
    keep = (pdg > 0) & (pdg < 1)
    hl = float(np.sum((d - n * pdg)[keep] ** 2 / (n * pdg * (1 - pdg))[keep]))
    k = int(keep.sum())
    if hl_df == "k":
        df = k
    elif hl_df == "k-2":
        df = max(k - 2, 1)
    else:
        raise ValueError("hl_df must be 'k' or 'k-2'")
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    z = float(num / den) if den > 0 else float("nan")
    D = float(y.sum())
    return {
        "n": int(p.size),
        "defaults": int(D),
        "expected": float(p.sum()),
        "odr": D / p.size,
        "avg_pd": float(p.mean()),
        "p_total": _poisson_binomial_sf(D, p),
        "p_total_over": 1 - _poisson_binomial_sf(D + 1, p),
        "hosmer_lemeshow": hl,
        "hl_df": df,
        "p_hl": float(stats.chi2.sf(hl, df)) if df > 0 else float("nan"),
        "spiegelhalter_z": z,
        "p_spiegelhalter": float(2 * stats.norm.sf(abs(z))) if den > 0 else np.nan,
    }


def rank_ordering(
    pd_: Any, default: Any, grade: Any = None, *, alpha: float = 0.05
) -> pd.DataFrame:
    """Adjacent-grade ODR inversions.

    For each pair of neighbouring grades (ordered by PD) reports both ODRs and
    a one-sided pooled two-proportion z-test of H0: ODR(worse) >= ODR(better).
    ``inverted`` marks pairs whose ODR falls; ``significant`` marks those with
    p < ``alpha``.
    """
    cal = grade_calibration(pd_, default, grade)
    rows = []
    for (g1, r1), (g2, r2) in zip(
        cal.iloc[:-1].iterrows(), cal.iloc[1:].iterrows(), strict=True
    ):
        n1, n2, d1, d2 = r1["n"], r2["n"], r1["defaults"], r2["defaults"]
        pool = (d1 + d2) / (n1 + n2)
        se = np.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
        diff = d2 / n2 - d1 / n1
        pval = float(stats.norm.cdf(diff / se)) if se > 0 else 0.5
        rows.append(
            {
                "better": g1,
                "worse": g2,
                "odr_better": d1 / n1,
                "odr_worse": d2 / n2,
                "inverted": bool(diff < 0),
                "p_value": pval,
                "significant": bool(diff < 0 and pval < alpha),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# discrimination
# ---------------------------------------------------------------------------


def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def _delong_components(y: np.ndarray, scores: np.ndarray):
    """Structural components for DeLong (Sun & Xu 2014 fast algorithm).

    ``scores`` is (k, n); higher score = riskier.
    """
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    if m == 0 or n == 0:
        raise ValueError("need both defaulters and non-defaulters")
    aucs, v10, v01 = [], [], []
    for s in scores:
        x, z = s[pos], s[~pos]
        tx, tz, txz = _midrank(x), _midrank(z), _midrank(np.concatenate([x, z]))
        auc = (txz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc)
        v10.append((txz[:m] - tx) / n)
        v01.append(1 - (txz[m:] - tz) / m)
    v10, v01 = np.asarray(v10), np.asarray(v01)
    s10 = np.atleast_2d(np.cov(v10)) if m > 1 else np.zeros((len(aucs),) * 2)
    s01 = np.atleast_2d(np.cov(v01)) if n > 1 else np.zeros((len(aucs),) * 2)
    cov = s10 / m + s01 / n
    return np.asarray(aucs), cov


def auc_delong(score: Any, default: Any, *, level: float = 0.95) -> dict:
    """AUC and accuracy ratio with DeLong standard errors.

    ``score`` is any risk score where higher means riskier (e.g. the PD).
    Returns ``auc``, ``auc_se``, ``auc_lo``/``auc_hi`` (normal CI clipped to
    [0, 1]), ``ar`` (= Gini = 2 AUC - 1), ``ar_se``, ``ar_lo``/``ar_hi``,
    ``n_defaults`` and ``n_performing``.
    """
    s, y = _check_score(score, default)
    aucs, cov = _delong_components(y, s[None, :])
    auc, se = float(aucs[0]), float(np.sqrt(max(cov[0, 0], 0.0)))
    q = stats.norm.ppf(0.5 + level / 2)
    lo, hi = max(auc - q * se, 0.0), min(auc + q * se, 1.0)
    return {
        "auc": auc,
        "auc_se": se,
        "auc_lo": lo,
        "auc_hi": hi,
        "ar": 2 * auc - 1,
        "ar_se": 2 * se,
        "ar_lo": 2 * lo - 1,
        "ar_hi": 2 * hi - 1,
        "n_defaults": int(y.sum()),
        "n_performing": int((1 - y).sum()),
    }


def _check_score(score: Any, default: Any) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=float).ravel()
    y = np.asarray(default, dtype=float).ravel()
    if s.shape != y.shape:
        raise ValueError("score and default lengths differ")
    if not np.all(np.isfinite(s)):
        raise ValueError("score must be finite")
    if not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError("default must be 0/1 (or boolean)")
    return s, y


def compare_auc(score_a: Any, score_b: Any, default: Any) -> dict:
    """Paired DeLong test of AUC(a) == AUC(b) on the same obligors."""
    a, y = _check_score(score_a, default)
    b, _ = _check_score(score_b, default)
    aucs, cov = _delong_components(y, np.vstack([a, b]))
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(aucs[0] - aucs[1])
    if var <= 0:
        z, pval = (0.0, 1.0) if diff == 0 else (np.inf * np.sign(diff), 0.0)
    else:
        z = diff / np.sqrt(var)
        pval = float(2 * stats.norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "se": float(np.sqrt(max(var, 0.0))),
        "z": float(z),
        "p_value": pval,
        "corr": (
            float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
            if cov[0, 0] > 0 and cov[1, 1] > 0
            else float("nan")
        ),
    }


def auc_drop_test(score: Any, default: Any, auc_initial: float) -> dict:
    """ECB-style test of a fall in AUC since initial validation.

    S = (AUC_initial - AUC_current) / s_current with the DeLong standard
    error of the current AUC; one-sided p = 1 - Phi(S).  Small p means the
    rating system now discriminates significantly worse.
    """
    if not 0 <= auc_initial <= 1:
        raise ValueError("auc_initial must be in [0, 1]")
    cur = auc_delong(score, default)
    se = cur["auc_se"]
    stat = (auc_initial - cur["auc"]) / se if se > 0 else np.inf
    return {
        "auc_initial": float(auc_initial),
        "auc_current": cur["auc"],
        "se": se,
        "statistic": float(stat),
        "p_value": float(stats.norm.sf(stat)),
    }


# ---------------------------------------------------------------------------
# concentration and stability
# ---------------------------------------------------------------------------


def grade_concentration(grade: Any, exposure: Any = None) -> dict:
    """Herfindahl concentration of obligors (or exposure) across grades.

    Returns ``hhi`` (sum of squared shares), ``hhi_normalised``
    ((HHI - 1/K) / (1 - 1/K), 0 = uniform, 1 = one grade), ``effective_grades``
    (1/HHI), ``max_share``/``max_grade``, ``k`` and the ``shares`` Series.
    """
    g = np.asarray(grade, dtype=object).ravel()
    if g.size == 0:
        raise ValueError("no observations")
    w = np.ones(g.size) if exposure is None else np.asarray(exposure, float).ravel()
    if w.size != g.size:
        raise ValueError("exposure length differs from grade")
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise ValueError("exposure must be finite, non-negative and not all zero")
    shares = pd.Series(w).groupby(g).sum()
    shares = shares / shares.sum()
    k = int(shares.size)
    hhi = float((shares**2).sum())
    norm = (hhi - 1 / k) / (1 - 1 / k) if k > 1 else 1.0
    return {
        "hhi": hhi,
        "hhi_normalised": float(norm),
        "effective_grades": 1 / hhi,
        "max_share": float(shares.max()),
        "max_grade": shares.idxmax(),
        "k": k,
        "shares": shares,
    }


def _psi(expected: np.ndarray, actual: np.ndarray, eps: float) -> np.ndarray:
    e = np.clip(expected, eps, None)
    a = np.clip(actual, eps, None)
    e, a = e / e.sum(), a / a.sum()
    return (a - e) * np.log(a / e)


def population_stability(
    grade: Any,
    period: Any,
    *,
    reference: Any = None,
    eps: float = 1e-4,
    grades: Sequence | None = None,
) -> pd.DataFrame:
    """PSI of the grade distribution of each period vs a reference period.

    ``reference`` defaults to the earliest period.  Returns one row per
    period with ``psi``, ``status`` (stable < 0.10 <= monitor < 0.25 <=
    shifted), ``n`` and ``top_grade`` (largest contribution) plus a
    ``contributions`` attribute holding the per-grade PSI terms.
    """
    g = np.asarray(grade, dtype=object).ravel()
    t = np.asarray(period, dtype=object).ravel()
    if g.size != t.size:
        raise ValueError("grade and period lengths differ")
    counts = pd.crosstab(pd.Series(g, name="grade"), pd.Series(t, name="period"))
    if grades is not None:
        counts = counts.reindex(list(grades), fill_value=0)
    periods = sorted(counts.columns)
    ref = periods[0] if reference is None else reference
    if ref not in counts.columns:
        raise ValueError(f"reference period {ref!r} not found")
    e = counts[ref].to_numpy(float)
    rows, contrib = [], {}
    for per in periods:
        terms = _psi(e, counts[per].to_numpy(float), eps)
        contrib[per] = pd.Series(terms, index=counts.index)
        psi = float(terms.sum())
        status = "stable" if psi < 0.10 else "monitor" if psi < 0.25 else "shifted"
        rows.append(
            {
                "period": per,
                "n": int(counts[per].sum()),
                "psi": psi,
                "status": status,
                "top_grade": counts.index[int(np.argmax(terms))],
            }
        )
    out = pd.DataFrame(rows).set_index("period")
    out.attrs["reference"] = ref
    out.attrs["contributions"] = pd.DataFrame(contrib)
    out.attrs["counts"] = counts
    return out


# ---------------------------------------------------------------------------
# one-stop report
# ---------------------------------------------------------------------------


@dataclass
class PDValidation:
    """Run the full validation suite on one portfolio snapshot (or several).

    Parameters
    ----------
    pd_, default:
        Obligor PDs and 0/1 default outcomes.
    grade:
        Rating grades (derived from the master scale when omitted).
    period:
        Optional cohort label (e.g. observation year).  Enables per-period
        traffic lights and PSI stability vs the first period.
    exposure:
        Optional EAD for exposure-weighted concentration.
    auc_initial:
        AUC at initial validation, for the AUC drop test.
    rho:
        Asset correlation for the Vasicek-adjusted calibration test.
    """

    pd_: Any
    default: Any
    grade: Any = None
    period: Any = None
    exposure: Any = None
    auc_initial: float | None = None
    rho: float | None = None
    level: float = 0.95
    alpha: float = 0.05
    calibration: pd.DataFrame = field(init=False)
    tests: dict = field(init=False)
    ordering: pd.DataFrame = field(init=False)
    discrimination: dict = field(init=False)
    concentration: dict = field(init=False)
    stability: pd.DataFrame | None = field(init=False)
    by_period: pd.DataFrame | None = field(init=False)
    auc_drop: dict | None = field(init=False)

    def __post_init__(self):
        p, y = _check_inputs(self.pd_, self.default)
        self.pd_, self.default = p, y
        self.grade = _grades(p, self.grade)
        self.calibration = grade_calibration(
            p, y, self.grade, level=self.level, rho=self.rho
        )
        self.tests = calibration_tests(p, y, self.grade)
        self.ordering = rank_ordering(p, y, self.grade, alpha=self.alpha)
        self.discrimination = auc_delong(p, y, level=self.level)
        self.concentration = grade_concentration(self.grade, self.exposure)
        self.auc_drop = (
            auc_drop_test(p, y, self.auc_initial)
            if self.auc_initial is not None
            else None
        )
        self.stability = None
        self.by_period = None
        if self.period is not None:
            t = np.asarray(self.period, dtype=object).ravel()
            if t.size != p.size:
                raise ValueError("period length differs from pd")
            self.period = t
            order = list(self.calibration.index)
            self.stability = population_stability(self.grade, t, grades=order)
            frames = []
            for per in sorted(pd.unique(t)):
                m = t == per
                c = grade_calibration(p[m], y[m], self.grade[m], rho=self.rho)
                c["period"] = per
                frames.append(c.reset_index())
            self.by_period = pd.concat(frames, ignore_index=True)

    # -- reporting ---------------------------------------------------------

    def findings(self) -> list[str]:
        """Plain-language list of the issues the tests flag."""
        out = []
        cal = self.calibration
        red = cal.index[cal["traffic_light"] == "red"].tolist()
        yellow = cal.index[cal["traffic_light"] == "yellow"].tolist()
        if red:
            out.append(f"PD too low (binomial p<1%) in grades {red}")
        if yellow:
            out.append(f"PD possibly too low (binomial p<5%) in grades {yellow}")
        over = cal.index[cal["p_binomial_over"] < self.alpha].tolist()
        if over:
            out.append(f"PD conservative (fewer defaults than expected) in {over}")
        t = self.tests
        if t["p_total"] < self.alpha:
            out.append(
                f"portfolio defaults {t['defaults']} exceed expected "
                f"{t['expected']:.1f} (p={t['p_total']:.3g})"
            )
        if t["p_hl"] < self.alpha:
            out.append(f"Hosmer-Lemeshow rejects calibration (p={t['p_hl']:.3g})")
        if t["p_spiegelhalter"] < self.alpha:
            out.append(
                f"Spiegelhalter rejects obligor-level calibration "
                f"(z={t['spiegelhalter_z']:.2f})"
            )
        sig = (
            self.ordering[self.ordering["significant"]] if len(self.ordering) else None
        )
        for _, r in sig.iterrows() if sig is not None else []:
            out.append(
                f"rank-ordering break: {r['worse']} ODR {r['odr_worse']:.2%} < "
                f"{r['better']} ODR {r['odr_better']:.2%} (p={r['p_value']:.3g})"
            )
        if self.auc_drop is not None and self.auc_drop["p_value"] < self.alpha:
            d = self.auc_drop
            out.append(
                f"AUC fell from {d['auc_initial']:.3f} to {d['auc_current']:.3f} "
                f"(p={d['p_value']:.3g})"
            )
        c = self.concentration
        if c["max_share"] > 0.35:
            out.append(
                f"grade {c['max_grade']} holds {c['max_share']:.0%} of the portfolio"
            )
        if self.stability is not None:
            moved = self.stability[self.stability["status"] != "stable"]
            for per, r in moved.iterrows():
                out.append(
                    f"grade mix {r['status']} in {per} (PSI {r['psi']:.3f}, "
                    f"mostly {r['top_grade']})"
                )
        return out

    def summary(self) -> dict:
        """Headline numbers as a flat dict."""
        t, d, c = self.tests, self.discrimination, self.concentration
        lights = self.calibration["traffic_light"].value_counts()
        return {
            "n": t["n"],
            "defaults": t["defaults"],
            "odr": t["odr"],
            "avg_pd": t["avg_pd"],
            "p_total": t["p_total"],
            "p_hl": t["p_hl"],
            "spiegelhalter_z": t["spiegelhalter_z"],
            "auc": d["auc"],
            "ar": d["ar"],
            "ar_lo": d["ar_lo"],
            "ar_hi": d["ar_hi"],
            "hhi_normalised": c["hhi_normalised"],
            "grades": int(len(self.calibration)),
            "green": int(lights.get("green", 0)),
            "yellow": int(lights.get("yellow", 0)),
            "red": int(lights.get("red", 0)),
            "inversions": (
                int(self.ordering["inverted"].sum()) if len(self.ordering) else 0
            ),
            "max_psi": (
                float(self.stability["psi"].max())
                if self.stability is not None
                else float("nan")
            ),
        }

    def to_markdown(self) -> str:
        """Markdown report (summary, grade table, findings)."""
        s = self.summary()
        lines = [
            "## PD model validation",
            "",
            f"- obligors **{s['n']}**, defaults **{s['defaults']}** "
            f"(ODR {s['odr']:.2%} vs avg PD {s['avg_pd']:.2%}, "
            f"p={s['p_total']:.3g})",
            f"- AUC **{s['auc']:.3f}**, accuracy ratio **{s['ar']:.3f}** "
            f"[{s['ar_lo']:.3f}, {s['ar_hi']:.3f}]",
            f"- Hosmer-Lemeshow p={s['p_hl']:.3g}, Spiegelhalter "
            f"z={s['spiegelhalter_z']:.2f}",
            f"- traffic lights: {s['green']} green / {s['yellow']} yellow / "
            f"{s['red']} red; normalised HHI {s['hhi_normalised']:.3f}",
            "",
            "| grade | n | defaults | PD | ODR | ODR CI | p binomial | p Jeffreys "
            "| light |",
            "|---|---:|---:|---:|---:|---|---:|---:|---|",
        ]
        for g, r in self.calibration.iterrows():
            lines.append(
                f"| {g} | {r['n']} | {r['defaults']} | {r['pd']:.3%} | "
                f"{r['odr']:.3%} | [{r['odr_lo']:.3%}, {r['odr_hi']:.3%}] | "
                f"{r['p_binomial']:.3g} | {r['p_jeffreys']:.3g} | "
                f"{r['traffic_light']} |"
            )
        f = self.findings()
        lines += ["", "### Findings", ""]
        lines += [f"- {x}" for x in f] if f else ["- no issues flagged"]
        return "\n".join(lines)

    def plot(self, **kwargs):
        """Shortcut for :func:`pdvalidation_dashboard`."""
        return pdvalidation_dashboard(self, **kwargs)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize=(7.0, 5.0)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def plot_grade_calibration(cal: pd.DataFrame | PDValidation, *, ax: Any = None):
    """PD vs ODR per grade with Jeffreys intervals, coloured by traffic light.

    Log-scaled on both axes when every PD is positive.
    """
    if isinstance(cal, PDValidation):
        cal = cal.calibration
    ax = _ax(ax)
    x = np.arange(len(cal))
    colours = [TRAFFIC_COLOURS[c] for c in cal["traffic_light"]]
    ax.plot(x, cal["pd"], "k--", marker="_", ms=14, label="PD")
    yerr = np.vstack(
        [
            np.clip(cal["odr"] - cal["odr_lo"], 0, None),
            np.clip(cal["odr_hi"] - cal["odr"], 0, None),
        ]
    )
    ax.errorbar(x, cal["odr"], yerr=yerr, fmt="none", ecolor="grey", capsize=3)
    ax.scatter(x, cal["odr"], c=colours, s=50, zorder=3, label="ODR")
    if (cal["pd"] > 0).all():
        ax.set_yscale("symlog", linthresh=float(cal["pd"].min()) / 2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in cal.index], rotation=45, ha="right")
    ax.set_ylabel("default rate")
    ax.set_title("Calibration by grade (Jeffreys CI)")
    ax.legend(loc="upper left")
    return ax


def plot_traffic_light(
    by_period: pd.DataFrame | PDValidation, *, ax: Any = None, column="p_binomial"
):
    """Grade x period traffic-light grid annotated with the p-value."""
    from matplotlib.colors import ListedColormap

    if isinstance(by_period, PDValidation):
        if by_period.by_period is None:
            raise ValueError("PDValidation was built without a period")
        order = list(by_period.calibration.index)
        by_period = by_period.by_period
    else:
        order = list(pd.unique(by_period["grade"]))
    ax = _ax(ax)
    code = {"green": 0, "yellow": 1, "red": 2}
    lights = by_period.pivot(index="grade", columns="period", values="traffic_light")
    pv = by_period.pivot(index="grade", columns="period", values=column)
    lights = lights.reindex([g for g in order if g in lights.index])
    pv = pv.reindex(lights.index)
    mat = lights.apply(lambda s: s.map(code)).to_numpy(float)
    cmap = ListedColormap([TRAFFIC_COLOURS[k] for k in ("green", "yellow", "red")])
    ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=0, vmax=2, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, f"{pv.iat[i, j]:.2g}", ha="center", va="center", size=8)
    ax.set_xticks(range(len(lights.columns)))
    ax.set_xticklabels([str(c) for c in lights.columns])
    ax.set_yticks(range(len(lights.index)))
    ax.set_yticklabels([str(g) for g in lights.index])
    ax.set_title("Binomial traffic light by period")
    return ax


def plot_cap_curve(score: Any, default: Any = None, *, ax: Any = None):
    """Cumulative accuracy profile with the perfect model and the AR."""
    if isinstance(score, PDValidation):
        score, default = score.pd_, score.default
    s, y = _check_score(score, default)
    ax = _ax(ax, (6.0, 5.0))
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    # treat tied scores as one block (vertical interpolation inside ties)
    ss = s[order]
    last = np.r_[np.flatnonzero(np.diff(ss) != 0), ss.size - 1]
    frac = np.r_[0, (last + 1) / s.size]
    hit = np.r_[0, np.cumsum(ys)[last] / max(y.sum(), 1)]
    ax.plot(frac, hit, label="model")
    pr = y.mean()
    ax.plot([0, pr, 1], [0, 1, 1], "k:", label="perfect")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8, label="random")
    d = auc_delong(s, y)
    ax.set_title(f"CAP — AR {d['ar']:.3f} [{d['ar_lo']:.3f}, {d['ar_hi']:.3f}]")
    ax.set_xlabel("share of obligors (riskiest first)")
    ax.set_ylabel("share of defaults captured")
    ax.legend(loc="lower right")
    return ax


def plot_grade_mix(stability: pd.DataFrame | PDValidation, *, ax: Any = None):
    """Grade distribution per period (grouped bars) with PSI in the legend."""
    if isinstance(stability, PDValidation):
        if stability.stability is None:
            raise ValueError("PDValidation was built without a period")
        stability = stability.stability
    counts = stability.attrs["counts"]
    shares = counts / counts.sum()
    ax = _ax(ax, (8.0, 4.5))
    k, m = shares.shape
    width = 0.8 / m
    x = np.arange(k)
    for j, per in enumerate(shares.columns):
        psi = stability.loc[per, "psi"]
        ax.bar(
            x + (j - (m - 1) / 2) * width,
            shares[per],
            width,
            label=f"{per} (PSI {psi:.3f})",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([str(g) for g in shares.index], rotation=45, ha="right")
    ax.set_ylabel("share of obligors")
    ax.set_title(f"Grade mix vs {stability.attrs['reference']}")
    ax.legend(fontsize=8)
    return ax


def pdvalidation_dashboard(v: PDValidation, *, figsize=(13.0, 9.0)):
    """2x2 dashboard: calibration, CAP, traffic lights (or concentration), mix."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    plot_grade_calibration(v, ax=axes[0, 0])
    plot_cap_curve(v, ax=axes[0, 1])
    if v.by_period is not None:
        plot_traffic_light(v, ax=axes[1, 0])
        plot_grade_mix(v, ax=axes[1, 1])
    else:
        sh = v.concentration["shares"].reindex(v.calibration.index)
        axes[1, 0].bar([str(g) for g in sh.index], sh.to_numpy())
        axes[1, 0].set_title(
            f"Grade concentration (norm. HHI {v.concentration['hhi_normalised']:.3f})"
        )
        axes[1, 0].tick_params(axis="x", rotation=45)
        axes[1, 1].axis("off")
        axes[1, 1].text(
            0, 1, "\n".join(v.findings()) or "no issues flagged", va="top", size=9
        )
    fig.suptitle("PD model validation")
    fig.tight_layout()
    return fig
