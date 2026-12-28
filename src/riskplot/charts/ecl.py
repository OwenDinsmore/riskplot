"""Expected credit loss (IFRS 9 / CECL) provisioning.

How large should the loan-loss allowance be, which loans have had a
significant increase in credit risk, how much do the macro scenarios add, and
what moved the allowance between two reporting dates?

PD term structures
    :func:`cumulative_pd_from_matrix` - cumulative default probabilities by
    grade and year from an annual rating-migration matrix (Markov chain with an
    absorbing default state).
    :func:`constant_hazard_curve` - cumulative PD for a flat annual PD.
    :func:`marginal_pd` - unconditional per-year default probabilities
    ``C(t) - C(t-1)``; fractional terms are pro-rated linearly inside the
    final year.
    :func:`conditional_curve` - Vasicek one-factor point-in-time adjustment of
    a through-the-cycle curve: each year's conditional (hazard) PD ``h`` is
    replaced by ``Phi((Phi^-1(h) - sqrt(rho) z) / sqrt(1 - rho))`` for a
    systematic factor path ``z`` (negative = downturn), reverting to the
    unconditional curve once the path ends. Averaging over ``z ~ N(0, 1)``
    returns the input PD exactly; note ``z = 0`` is the *median* economy and
    gives a lower PD than the through-the-cycle mean for low-PD grades (use
    ``z=None`` in a scenario for the unconditional curve).

Exposure
    :func:`ead_schedule` - exposure at the start of each year for annuity,
    linear or bullet repayment, plus ``ccf * undrawn`` for revolving lines.

Loss
    :func:`lifetime_ecl` - ``sum_t m_t * LGD * EAD_t / (1 + EIR)^t`` per year,
    the 12-month ECL (first year) and the lifetime ECL.
    :func:`stage_allocation` - IFRS 9 staging with reasons: credit-impaired
    (90 days past due / default) = stage 3; 30-dpd backstop, relative *and*
    absolute lifetime-PD increase since origination, notch downgrade or
    watch-list = stage 2; optional low-credit-risk exemption.
    :func:`portfolio_ecl` - per-loan 12-month and lifetime ECL, stage, booked
    allowance (IFRS 9: 12-month for stage 1, lifetime for 2/3; CECL: lifetime
    for all), probability-weighted over macro scenarios, with the
    non-linearity gap (weighted ECL minus ECL of the weighted scenario).
    :func:`cliff_effect` - allowance if every performing loan were stage 1,
    as booked, or all lifetime; per-loan stage-transfer cliff.
    :func:`ecl_movement` - allowance roll-forward between two dates:
    originations, derecognitions, stage transfers and remeasurement, summing
    exactly to the change.

Plots
    :func:`pd_term_structure_plot`, :func:`stage_summary_plot`,
    :func:`scenario_ecl_plot`, :func:`ecl_movement_plot`,
    :func:`ecl_profile_plot`, :func:`ecl_dashboard`.

References: IFRS 9 *Financial Instruments* 5.5 (impairment), B5.5.17-B5.5.42;
ASC 326 (CECL); Vasicek (2002); Basel Committee, *Guidance on credit risk and
accounting for expected credit losses* (2015).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "PortfolioECLResult",
    "cumulative_pd_from_matrix",
    "constant_hazard_curve",
    "marginal_pd",
    "conditional_curve",
    "ead_schedule",
    "lifetime_ecl",
    "stage_allocation",
    "portfolio_ecl",
    "cliff_effect",
    "ecl_movement",
    "pd_term_structure_plot",
    "stage_summary_plot",
    "scenario_ecl_plot",
    "ecl_movement_plot",
    "ecl_profile_plot",
    "ecl_dashboard",
]

_EPS = 1e-12


# ---------------------------------------------------------------------------
# PD term structures
# ---------------------------------------------------------------------------


def cumulative_pd_from_matrix(
    matrix, horizon: int, default_state=None, grades=None
) -> pd.DataFrame:
    """Cumulative PD by starting grade (rows) and year ``1..horizon``
    (columns) from an annual migration matrix.

    ``matrix`` is square (DataFrame or array) with rows summing to 1; the
    default state (last row/column unless ``default_state`` names it) is made
    absorbing. The default state itself is dropped from the output rows.
    """
    if isinstance(matrix, pd.DataFrame):
        labels = list(matrix.index)
        if list(matrix.columns) != labels:
            matrix = matrix.loc[labels, labels]
        P = matrix.to_numpy(dtype=float)
    else:
        P = np.asarray(matrix, dtype=float)
        labels = list(grades) if grades is not None else list(range(P.shape[0]))
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("migration matrix must be square")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if np.any(P < -_EPS) or not np.allclose(P.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("migration matrix rows must be probabilities summing to 1")
    d = labels.index(default_state) if default_state is not None else len(labels) - 1
    P = P.copy()
    P[d] = 0.0
    P[d, d] = 1.0
    out = np.empty((P.shape[0], horizon))
    Pt = np.eye(P.shape[0])
    for t in range(horizon):
        Pt = Pt @ P
        out[:, t] = Pt[:, d]
    df = pd.DataFrame(out, index=labels, columns=range(1, horizon + 1))
    df.index.name = "grade"
    df.columns.name = "year"
    return df.drop(index=labels[d])


def constant_hazard_curve(annual_pd: float, horizon: int) -> pd.Series:
    """Cumulative PD ``1 - (1 - p)^t`` for ``t = 1..horizon``."""
    if not 0 <= annual_pd <= 1:
        raise ValueError("annual_pd must be in [0, 1]")
    t = np.arange(1, horizon + 1)
    return pd.Series(1 - (1 - annual_pd) ** t, index=t, name="cumulative_pd")


def _curve(cum) -> np.ndarray:
    c = np.asarray(cum, dtype=float).ravel()
    if c.size == 0:
        raise ValueError("empty PD curve")
    if np.any(c < -_EPS) or np.any(c > 1 + _EPS):
        raise ValueError("cumulative PDs must lie in [0, 1]")
    if np.any(np.diff(c) < -1e-9):
        raise ValueError("cumulative PD curve must be non-decreasing")
    return np.clip(c, 0.0, 1.0)


def _cum_at(c: np.ndarray, t: float) -> float:
    """Cumulative PD at (possibly fractional) time ``t`` in years, linear
    inside a year, flat-hazard extrapolation beyond the curve."""
    if t <= 0:
        return 0.0
    n = len(c)
    if t > n:
        last = c[-1] - (c[-2] if n > 1 else 0.0)
        surv_prev = 1 - (c[-2] if n > 1 else 0.0)
        h = last / surv_prev if surv_prev > _EPS else 1.0
        return 1 - (1 - c[-1]) * (1 - h) ** (t - n)
    k = int(math.floor(t))
    lo = c[k - 1] if k >= 1 else 0.0
    if k == t:
        return float(lo)
    hi = c[k]
    return float(lo + (t - k) * (hi - lo))


def marginal_pd(cum, term: float | None = None) -> np.ndarray:
    """Unconditional default probability in each year ``1..ceil(term)``.

    With a fractional ``term`` the last year's probability is pro-rated
    (linear cumulative PD inside the year). Beyond the curve's end a flat
    hazard equal to the last year's is assumed.
    """
    c = _curve(cum)
    term = float(len(c) if term is None else term)
    if term <= 0:
        return np.zeros(0)
    n = int(math.ceil(term - 1e-12))
    pts = [_cum_at(c, min(float(t), term)) for t in range(1, n + 1)]
    return np.diff(np.concatenate([[0.0], pts]))


def conditional_curve(cum, rho: float, z) -> np.ndarray:
    """Point-in-time cumulative PD curve given a systematic factor path.

    ``z`` is a scalar (first year only) or a sequence (one value per year);
    years after the path use the unconditional hazard. Negative ``z`` is a
    downturn. ``rho`` is the asset correlation (Basel uses 0.12-0.24 for
    corporates, 0.15 for mortgages).
    """
    if not 0 < rho < 1:
        raise ValueError("rho must be in (0, 1)")
    c = _curve(cum)
    zs = np.atleast_1d(np.asarray(z, dtype=float))
    surv = np.concatenate([[1.0], 1 - c])
    out = np.empty_like(c)
    s = 1.0
    for t in range(len(c)):
        h = 0.0 if surv[t] <= _EPS else (c[t] - (c[t - 1] if t else 0.0)) / surv[t]
        h = float(np.clip(h, 0.0, 1.0))
        if t < len(zs) and 0 < h < 1:
            h = float(
                stats.norm.cdf(
                    (stats.norm.ppf(h) - math.sqrt(rho) * zs[t]) / math.sqrt(1 - rho)
                )
            )
        s *= 1 - h
        out[t] = 1 - s
    return out


# ---------------------------------------------------------------------------
# Exposure and loss
# ---------------------------------------------------------------------------


def ead_schedule(
    balance: float,
    rate: float,
    term: float,
    amortization: str = "annuity",
    undrawn: float = 0.0,
    ccf: float = 0.0,
) -> np.ndarray:
    """Exposure at the start of each year ``1..ceil(term)``.

    ``annuity``: level annual payments at ``rate``; ``linear``: equal
    principal; ``bullet``: balance until maturity. Revolving lines add
    ``ccf * undrawn`` (credit conversion factor) to every year.
    """
    if balance < 0 or term <= 0:
        raise ValueError("balance must be >= 0 and term > 0")
    n = int(math.ceil(term - 1e-12))
    t = np.arange(n)
    if amortization == "bullet":
        bal = np.full(n, float(balance))
    elif amortization == "linear":
        bal = balance * (1 - t / n)
    elif amortization == "annuity":
        if abs(rate) < 1e-12:
            bal = balance * (1 - t / n)
        else:
            g = (1 + rate) ** t
            gn = (1 + rate) ** n
            bal = balance * (gn - g) / (gn - 1)
    else:
        raise ValueError("amortization must be 'annuity', 'linear' or 'bullet'")
    return bal + ccf * undrawn


def lifetime_ecl(cum_pd, lgd, ead, eir: float = 0.0, term: float | None = None):
    """Per-year expected loss table and the 12-month / lifetime ECL.

    ``ead`` is a scalar or per-year array (start-of-year exposure), ``lgd`` a
    scalar or per-year array. Losses are discounted at the effective interest
    rate to the end of the year of default. Returns ``(table, ecl_12m,
    ecl_lifetime)``.
    """
    m = marginal_pd(cum_pd, term)
    n = len(m)
    ead = (
        np.broadcast_to(np.asarray(ead, dtype=float), (n,))
        if np.ndim(ead) == 0
        else np.asarray(ead, dtype=float)[:n]
    )
    lgd = (
        np.broadcast_to(np.asarray(lgd, dtype=float), (n,))
        if np.ndim(lgd) == 0
        else np.asarray(lgd, dtype=float)[:n]
    )
    if len(ead) < n or len(lgd) < n:
        raise ValueError("ead/lgd arrays shorter than the term")
    df = (1 + eir) ** -np.arange(1, n + 1, dtype=float)
    el = m * lgd * ead * df
    table = pd.DataFrame(
        {
            "marginal_pd": m,
            "cumulative_pd": np.cumsum(m),
            "ead": ead,
            "lgd": lgd,
            "discount": df,
            "expected_loss": el,
        },
        index=pd.RangeIndex(1, n + 1, name="year"),
    )
    return table, float(el[:1].sum()), float(el.sum())


def stage_allocation(
    loans: pd.DataFrame,
    relative_threshold: float = 2.0,
    absolute_threshold: float = 0.005,
    notch_threshold: int | None = 3,
    low_credit_risk_pd: float | None = None,
    dpd_stage2: int = 30,
    dpd_stage3: int = 90,
) -> pd.DataFrame:
    """IFRS 9 stage per loan, with the triggering reason.

    Columns used when present: ``pd_origination`` and ``pd_current``
    (lifetime PD over the remaining term), ``days_past_due``, ``defaulted``,
    ``notches_downgraded``, ``watchlist``. Stage 2 on a PD increase requires
    *both* ``pd_current / pd_origination >= relative_threshold`` and
    ``pd_current - pd_origination >= absolute_threshold`` (a doubling from
    0.01% is not significant). Loans with ``pd_current <= low_credit_risk_pd``
    stay in stage 1 unless a backstop fires.
    """
    n = len(loans)

    def col(name, default):
        return loans[name].to_numpy() if name in loans else np.full(n, default)

    dpd = col("days_past_due", 0).astype(float)
    dflt = col("defaulted", False).astype(bool)
    po = col("pd_origination", np.nan).astype(float)
    pc = col("pd_current", np.nan).astype(float)
    notches = col("notches_downgraded", 0).astype(float)
    watch = col("watchlist", False).astype(bool)

    stage = np.ones(n, dtype=int)
    reason = np.array(["performing"] * n, dtype=object)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(po > 0, pc / po, np.inf)
    pd_trig = (rel >= relative_threshold) & ((pc - po) >= absolute_threshold)
    pd_trig &= np.isfinite(pc) & np.isfinite(po)
    if low_credit_risk_pd is not None:
        lcr = pc <= low_credit_risk_pd
        pd_trig &= ~lcr
    notch_trig = (
        notches >= notch_threshold if notch_threshold is not None else np.zeros(n, bool)
    )
    if low_credit_risk_pd is not None:
        notch_trig &= ~lcr
    # Order: lowest-priority first, so later rules overwrite the reason.
    for mask, lab in [
        (watch, "watchlist"),
        (notch_trig, "notch downgrade"),
        (pd_trig, "PD increase"),
        (dpd >= dpd_stage2, f"{dpd_stage2}+ dpd backstop"),
    ]:
        stage[mask] = 2
        reason[mask] = lab
    s3 = dflt | (dpd >= dpd_stage3)
    stage[s3] = 3
    reason[s3] = np.where(dflt[s3], "defaulted", f"{dpd_stage3}+ dpd")
    out = pd.DataFrame(
        {"stage": stage, "stage_reason": reason, "pd_ratio": rel}, index=loans.index
    )
    return out


@dataclass
class PortfolioECLResult:
    """Output of :func:`portfolio_ecl`."""

    loans: pd.DataFrame
    by_stage: pd.DataFrame
    scenarios: pd.DataFrame
    standard: str
    total_ecl: float
    nonlinearity_gap: float
    profile: pd.DataFrame = field(repr=False)

    @property
    def coverage(self) -> float:
        exp = float(self.loans["ead"].sum())
        return self.total_ecl / exp if exp > 0 else float("nan")

    def to_markdown(self) -> str:
        lines = [
            f"**Expected credit loss ({self.standard.upper()})**: "
            f"{self.total_ecl:,.0f} on exposure {self.loans['ead'].sum():,.0f} "
            f"(coverage {self.coverage:.2%})",
            "",
            "| stage | loans | exposure | ECL | coverage |",
            "|---|---:|---:|---:|---:|",
        ]
        for s, r in self.by_stage.iterrows():
            lines.append(
                f"| {s} | {int(r['loans'])} | {r['exposure']:,.0f} | "
                f"{r['ecl']:,.0f} | {r['coverage']:.2%} |"
            )
        if len(self.scenarios) > 1:
            lines += ["", "| scenario | weight | ECL |", "|---|---:|---:|"]
            for s, r in self.scenarios.iterrows():
                lines.append(f"| {s} | {r['weight']:.0%} | {r['ecl']:,.0f} |")
            lines.append(
                f"\nNon-linearity gap (weighted ECL - ECL of weighted scenario): "
                f"{self.nonlinearity_gap:,.0f}"
            )
        return "\n".join(lines)


def _scenarios(scenarios):
    if scenarios is None:
        return {"base": {"weight": 1.0, "z": None, "lgd_multiplier": 1.0}}
    out = {}
    for name, spec in scenarios.items():
        if isinstance(spec, tuple):
            spec = {"weight": spec[0], "z": spec[1]}
        out[name] = {
            "weight": float(spec["weight"]),
            "z": spec.get("z"),
            "lgd_multiplier": float(spec.get("lgd_multiplier", 1.0)),
        }
    w = sum(s["weight"] for s in out.values())
    if not math.isclose(w, 1.0, abs_tol=1e-6):
        raise ValueError(f"scenario weights must sum to 1 (got {w:.4f})")
    return out


def _lookup_curve(curves, grade):
    if isinstance(curves, pd.DataFrame):
        if grade not in curves.index:
            raise KeyError(f"no PD curve for grade {grade!r}")
        return curves.loc[grade].to_numpy(dtype=float)
    return np.asarray(curves[grade], dtype=float)


def _loan_ecl(curve, row, rho, z, lgd_mult, standard):
    term = float(row["term"])
    rate = float(row.get("rate", 0.0))
    eir = rate if row["_discount"] else 0.0
    ead = ead_schedule(
        float(row["balance"]),
        rate,
        term,
        row.get("amortization", "annuity") or "annuity",
        float(row.get("undrawn", 0.0) or 0.0),
        float(row.get("ccf", 0.0) or 0.0),
    )
    lgd = min(float(row["lgd"]) * lgd_mult, 1.0)
    cum = curve if z is None else conditional_curve(curve, rho, z)
    table, e12, elt = lifetime_ecl(cum, lgd, ead, eir, term)
    return table, e12, elt, float(ead[0])


def portfolio_ecl(
    loans: pd.DataFrame,
    pd_curves,
    standard: str = "ifrs9",
    scenarios: dict | None = None,
    rho: float = 0.15,
    discount_cecl: bool = True,
    staging: dict | None = None,
) -> PortfolioECLResult:
    """Allowance for a loan book.

    ``loans`` columns: ``grade``, ``balance``, ``term`` (remaining years),
    ``lgd``; optional ``rate`` (also the EIR), ``amortization``, ``undrawn``,
    ``ccf``, ``origination_grade``, ``days_past_due``, ``defaulted``,
    ``notches_downgraded``, ``watchlist`` and ``stage`` (to override
    staging). ``pd_curves`` maps grade -> cumulative PD by year (the output of
    :func:`cumulative_pd_from_matrix`, or a dict of arrays).

    ``scenarios`` maps name -> ``{"weight", "z", "lgd_multiplier"}`` (or
    ``(weight, z)``); ``z`` is a factor path (negative = downturn) or
    ``None`` for the unconditional (through-the-cycle) curve. Booked ECL
    is the probability-weighted ECL; ``nonlinearity_gap`` compares it with
    the ECL of the single weighted-average factor path (``None`` counts as
    ``z = 0`` there), the IFRS 9 B5.5.42 reason to weight several scenarios
    rather than use the central one. Staging uses the unconditional curves:
    lifetime PD over the remaining term at the origination grade vs the
    current grade (stage 3 loans carry PD = 1, ECL = LGD x exposure).
    """
    standard = standard.lower()
    if standard not in ("ifrs9", "cecl"):
        raise ValueError("standard must be 'ifrs9' or 'cecl'")
    need = {"grade", "balance", "term", "lgd"}
    missing = need - set(loans.columns)
    if missing:
        raise ValueError(f"loans missing columns: {sorted(missing)}")
    scen = _scenarios(scenarios)
    df = loans.copy()
    df["_discount"] = standard == "ifrs9" or discount_cecl

    if "stage" not in df:
        tmp = df.copy()
        if "origination_grade" in df:
            tmp["pd_origination"] = [
                _cum_at(_curve(_lookup_curve(pd_curves, g)), float(t))
                for g, t in zip(df["origination_grade"], df["term"])
            ]
            tmp["pd_current"] = [
                _cum_at(_curve(_lookup_curve(pd_curves, g)), float(t))
                for g, t in zip(df["grade"], df["term"])
            ]
        st = stage_allocation(tmp, **(staging or {}))
        df["stage"] = st["stage"].to_numpy()
        df["stage_reason"] = st["stage_reason"].to_numpy()
        for c in ("pd_origination", "pd_current"):
            if c in tmp:
                df[c] = tmp[c].to_numpy()
    else:
        df["stage_reason"] = df.get("stage_reason", "given")

    zbar = None
    if scenarios is not None:
        paths = [
            np.atleast_1d(np.asarray(s["z"] if s["z"] is not None else 0.0, float))
            for s in scen.values()
        ]
        L = max(len(p) for p in paths)
        padded = [np.pad(p, (0, L - len(p))) for p in paths]
        zbar = sum(s["weight"] * p for s, p in zip(scen.values(), padded))
        lbar = sum(s["weight"] * s["lgd_multiplier"] for s in scen.values())

    e12 = np.zeros(len(df))
    elt = np.zeros(len(df))
    ead0 = np.zeros(len(df))
    scen_tot = {k: 0.0 for k in scen}
    at_mean = 0.0
    profile = {}
    for i, (_, row) in enumerate(df.iterrows()):
        stage = int(row["stage"])
        if stage == 3:
            exp = float(row["balance"]) + float(row.get("ccf", 0) or 0) * float(
                row.get("undrawn", 0) or 0
            )
            ead0[i] = exp
            vals = {
                k: min(float(row["lgd"]) * s["lgd_multiplier"], 1.0) * exp
                for k, s in scen.items()
            }
            e12[i] = elt[i] = sum(scen[k]["weight"] * v for k, v in vals.items())
            for k, v in vals.items():
                scen_tot[k] += v
            at_mean += (
                min(float(row["lgd"]) * (lbar if zbar is not None else 1.0), 1.0) * exp
            )
            profile.setdefault(3, {}).setdefault(1, 0.0)
            profile[3][1] += elt[i]
            continue
        curve = _lookup_curve(pd_curves, row["grade"])
        lifetime = standard == "cecl" or stage == 2
        w12 = wlt = 0.0
        prof = None
        for k, s in scen.items():
            table, a, b, e0 = _loan_ecl(
                curve, row, rho, s["z"], s["lgd_multiplier"], standard
            )
            w12 += s["weight"] * a
            wlt += s["weight"] * b
            scen_tot[k] += b if lifetime else a
            el = table["expected_loss"] * s["weight"]
            prof = el if prof is None else prof.add(el, fill_value=0.0)
            ead0[i] = e0
        e12[i], elt[i] = w12, wlt
        if zbar is not None:
            _, a, b, _ = _loan_ecl(curve, row, rho, zbar, lbar, standard)
            at_mean += b if lifetime else a
        p = profile.setdefault(stage, {})
        keep = prof if lifetime else prof.iloc[:1]
        for yr, v in keep.items():
            p[yr] = p.get(yr, 0.0) + float(v)

    df["ead"] = ead0
    df["ecl_12m"] = e12
    df["ecl_lifetime"] = elt
    booked = np.where((df["stage"] == 1) & (standard == "ifrs9"), e12, elt)
    df["ecl"] = booked
    df = df.drop(columns="_discount")
    total = float(booked.sum())
    gap = total - at_mean if zbar is not None else 0.0

    g = df.groupby("stage")
    by_stage = pd.DataFrame(
        {"loans": g.size(), "exposure": g["ead"].sum(), "ecl": g["ecl"].sum()}
    ).reindex([1, 2, 3], fill_value=0)
    by_stage["coverage"] = np.where(
        by_stage["exposure"] > 0,
        by_stage["ecl"] / by_stage["exposure"].where(by_stage["exposure"] > 0, 1),
        0.0,
    )
    by_stage.index.name = "stage"
    scen_df = pd.DataFrame(
        {
            "weight": [s["weight"] for s in scen.values()],
            "ecl": [scen_tot[k] for k in scen],
        },
        index=pd.Index(list(scen), name="scenario"),
    )
    prof_df = pd.DataFrame(profile).fillna(0.0).sort_index()
    prof_df = prof_df[sorted(prof_df.columns)]
    prof_df.index.name = "year"
    prof_df.columns.name = "stage"
    return PortfolioECLResult(
        loans=df,
        by_stage=by_stage,
        scenarios=scen_df,
        standard=standard,
        total_ecl=total,
        nonlinearity_gap=float(gap),
        profile=prof_df,
    )


def cliff_effect(result: PortfolioECLResult) -> pd.Series:
    """Allowance if all performing loans were stage 1 (12-month), as booked,
    and if all were lifetime; plus the share of the booked allowance coming
    from stage 2 lifetime measurement."""
    d = result.loans
    perf = d["stage"] != 3
    s3 = float(d.loc[~perf, "ecl"].sum())
    all12 = float(d.loc[perf, "ecl_12m"].sum()) + s3
    alllt = float(d.loc[perf, "ecl_lifetime"].sum()) + s3
    s2 = d["stage"] == 2
    uplift = float((d.loc[s2, "ecl_lifetime"] - d.loc[s2, "ecl_12m"]).sum())
    return pd.Series(
        {
            "all_stage1": all12,
            "booked": result.total_ecl,
            "all_lifetime": alllt,
            "stage2_lifetime_uplift": uplift,
            "uplift_share_of_booked": (
                uplift / result.total_ecl if result.total_ecl > 0 else float("nan")
            ),
        }
    )


def ecl_movement(previous, current, id_col: str = "loan_id") -> pd.DataFrame:
    """Allowance roll-forward between two reporting dates.

    ``previous`` / ``current`` are :class:`PortfolioECLResult` objects or loan
    tables with ``id_col``, ``stage`` and ``ecl``. Buckets: new originations,
    derecognitions (repaid / written off), transfers between stages (the full
    change on loans whose stage moved) and remeasurement (change on loans that
    stayed). The buckets sum exactly to the change in the allowance.
    """
    p = previous.loans if isinstance(previous, PortfolioECLResult) else previous
    c = current.loans if isinstance(current, PortfolioECLResult) else current
    for d in (p, c):
        if id_col not in d:
            raise ValueError(f"loan tables need an '{id_col}' column")
    p = p.set_index(id_col)[["stage", "ecl"]]
    c = c.set_index(id_col)[["stage", "ecl"]]
    rows = [("opening allowance", float(p["ecl"].sum()))]
    new = c.index.difference(p.index)
    gone = p.index.difference(c.index)
    both = p.index.intersection(c.index)
    rows.append(("new originations", float(c.loc[new, "ecl"].sum())))
    rows.append(("derecognitions", -float(p.loc[gone, "ecl"].sum())))
    ps, cs = p.loc[both, "stage"], c.loc[both, "stage"]
    delta = c.loc[both, "ecl"] - p.loc[both, "ecl"]
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            if a == b:
                continue
            m = (ps == a) & (cs == b)
            if m.any():
                rows.append((f"stage {a} → {b}", float(delta[m].sum())))
    rows.append(("remeasurement", float(delta[ps == cs].sum())))
    rows.append(("closing allowance", float(c["ecl"].sum())))
    out = pd.DataFrame(rows, columns=["item", "amount"]).set_index("item")
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

_STAGE_COLORS = {1: "#55A868", 2: "#DD8452", 3: "#C44E52"}


def _ax(ax, figsize=(7, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _pct(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v) >= 0.1 else f"{v:.1%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def pd_term_structure_plot(curves: pd.DataFrame, log: bool = True, ax=None):
    """Cumulative PD by year for each grade."""
    fig, ax = _ax(ax)
    cmap = plt.get_cmap("viridis")
    k = max(len(curves) - 1, 1)
    for i, (g, row) in enumerate(curves.iterrows()):
        ax.plot(
            row.index, row.to_numpy(), marker="o", ms=3, color=cmap(i / k), label=str(g)
        )
    if log:
        ax.set_yscale("log")
    else:
        _pct(ax)
    ax.set_xlabel("years")
    ax.set_ylabel("cumulative PD")
    ax.set_title("PD term structure by grade")
    ax.legend(fontsize=8, ncol=2)
    return fig, ax


def stage_summary_plot(result: PortfolioECLResult, ax=None):
    """Exposure (bars) and coverage ratio (markers) by stage."""
    fig, ax = _ax(ax)
    bs = result.by_stage
    x = np.arange(len(bs))
    ax.bar(x, bs["exposure"], color=[_STAGE_COLORS[s] for s in bs.index], alpha=0.8)
    ax.set_xticks(x, [f"stage {s}" for s in bs.index])
    ax.set_ylabel("exposure")
    ax2 = ax.twinx()
    ax2.plot(x, bs["coverage"], "ko-", label="coverage (ECL / exposure)")
    for xi, cov, e in zip(x, bs["coverage"], bs["ecl"]):
        ax2.annotate(
            f"{cov:.1%}\nECL {e:,.0f}",
            (xi, cov),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax2.set_ylim(0, max(float(bs["coverage"].max()) * 1.35, 0.01))
    _pct(ax2)
    ax2.set_ylabel("coverage")
    ax.set_title(
        f"{result.standard.upper()} allowance by stage (total {result.total_ecl:,.0f})"
    )
    return fig, ax


def scenario_ecl_plot(result: PortfolioECLResult, ax=None):
    """ECL under each macro scenario, the probability-weighted allowance and
    the ECL of the weighted scenario (non-linearity gap)."""
    fig, ax = _ax(ax)
    sc = result.scenarios
    x = np.arange(len(sc))
    ax.bar(x, sc["ecl"], color="#4C72B0", alpha=0.8)
    for xi, (name, r) in zip(x, sc.iterrows()):
        ax.annotate(
            f"w {r['weight']:.0%}",
            (xi, r["ecl"]),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    ax.axhline(
        result.total_ecl,
        color="#C44E52",
        lw=2,
        label=f"weighted {result.total_ecl:,.0f}",
    )
    if result.nonlinearity_gap:
        ax.axhline(
            result.total_ecl - result.nonlinearity_gap,
            color="grey",
            ls="--",
            label=f"weighted scenario {result.total_ecl - result.nonlinearity_gap:,.0f}",
        )
    ax.set_xticks(x, list(sc.index))
    ax.set_ylabel("ECL")
    ax.set_title("Scenario ECL and probability weighting")
    ax.legend(fontsize=8)
    return fig, ax


def ecl_movement_plot(movement: pd.DataFrame, ax=None):
    """Waterfall of the allowance roll-forward from :func:`ecl_movement`."""
    fig, ax = _ax(ax, figsize=(9, 5))
    items = list(movement.index)
    vals = movement["amount"].to_numpy(dtype=float)
    level = 0.0
    for i, (lab, v) in enumerate(zip(items, vals)):
        if lab in ("opening allowance", "closing allowance"):
            ax.bar(i, v, color="#4C72B0")
            level = v
        else:
            ax.bar(i, v, bottom=level, color="#C44E52" if v > 0 else "#55A868")
            level += v
        ax.annotate(
            (
                f"{v:+,.0f}"
                if lab not in ("opening allowance", "closing allowance")
                else f"{v:,.0f}"
            ),
            (i, level if v >= 0 else level - v),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=7,
        )
    ax.set_xticks(range(len(items)), items, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("allowance")
    ax.set_title("ECL movement")
    return fig, ax


def ecl_profile_plot(result: PortfolioECLResult, ax=None):
    """Booked expected loss by year of default, stacked by stage."""
    fig, ax = _ax(ax)
    prof = result.profile
    bottom = np.zeros(len(prof))
    for s in prof.columns:
        ax.bar(
            prof.index,
            prof[s],
            bottom=bottom,
            color=_STAGE_COLORS.get(int(s), "grey"),
            label=f"stage {s}",
        )
        bottom += prof[s].to_numpy()
    ax.set_xlabel("year of default")
    ax.set_ylabel("discounted expected loss")
    ax.set_title("Allowance by year of default")
    ax.legend(fontsize=8)
    return fig, ax


def ecl_dashboard(
    result: PortfolioECLResult,
    curves: pd.DataFrame | None = None,
    movement=None,
    figsize=(14, 10),
):
    """2x2 dashboard: stage summary, scenarios, profile and PD curves (or the
    movement waterfall when given)."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    stage_summary_plot(result, ax=axes[0, 0])
    scenario_ecl_plot(result, ax=axes[0, 1])
    ecl_profile_plot(result, ax=axes[1, 0])
    if movement is not None:
        ecl_movement_plot(movement, ax=axes[1, 1])
    elif curves is not None:
        pd_term_structure_plot(curves, ax=axes[1, 1])
    else:
        axes[1, 1].axis("off")
    fig.tight_layout()
    return fig, axes
