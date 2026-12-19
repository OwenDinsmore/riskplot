"""Credit rating migration (transition) matrices.

Estimate how ratings move over a horizon from a panel of rating observations
``(entity, date, rating)`` and draw the result the way rating agencies publish
it: a from-rating x to-rating matrix with the diagonal (stable) highlighted,
upgrades on one side and downgrades on the other, plus default and withdrawn
columns.

Two estimators are provided:

``method="cohort"``
    The agency standard.  For each cohort date ``t`` every entity rated (and not
    in default / withdrawn) at ``t`` is counted once, by its rating at ``t``,
    and by its rating at ``t + horizon``.  A default at any point inside the
    window counts as a default even if the entity was re-rated later, and a
    withdrawn end rating is kept as its own column (or excluded).

``method="duration"``
    The continuous-time (Lando-Skodeberg) estimator: a generator
    ``Lambda[i, j] = N_ij / T_i`` from every observed transition ``N_ij`` and the
    years ``T_i`` spent in rating ``i``; ``P(h) = expm(Lambda * h)``.  Unlike the
    cohort method it uses intra-period moves, so ``BB -> B -> D`` within a year
    gives ``BB`` a non-zero default probability.  Withdrawals censor the path.

:func:`transition_matrix` returns a :class:`TransitionMatrix`; plot it with
:func:`migration_heatmap` and extrapolate cumulative default rates with
:func:`cumulative_default_curve`.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.linalg import expm

__all__ = [
    "SP_SCALE",
    "MOODYS_SCALE",
    "TransitionMatrix",
    "transition_matrix",
    "rating_grade",
    "migration_heatmap",
    "cumulative_default_curve",
]

#: S&P / Fitch long-term scale, best to worst (default last).
SP_SCALE: tuple[str, ...] = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C",
    "SD", "D",
)  # fmt: skip
#: Moody's long-term scale, best to worst (``D`` appended for default).
MOODYS_SCALE: tuple[str, ...] = (
    "Aaa", "Aa1", "Aa2", "Aa3", "A1", "A2", "A3", "Baa1", "Baa2", "Baa3",
    "Ba1", "Ba2", "Ba3", "B1", "B2", "B3", "Caa1", "Caa2", "Caa3", "Ca", "C",
    "D",
)  # fmt: skip
_SP_GRADES = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D")
_MOODYS_GRADES = ("Aaa", "Aa", "A", "Baa", "Ba", "B", "Caa/C", "D")
_DEFAULT_LABELS = ("D", "SD")
_WITHDRAWN_LABELS = ("NR", "WR", "WD")
#: Column label used for withdrawn end ratings in cohort matrices.
WITHDRAWN = "NR"


def rating_grade(rating: str) -> str:
    """Collapse a notched rating to its major grade.

    ``"AA-"`` -> ``"AA"``, ``"CCC+"``/``"CC"``/``"C"`` -> ``"CCC/C"``,
    ``"Baa2"`` -> ``"Baa"``, ``"Caa1"``/``"Ca"``/``"C"`` (Moody's) ->
    ``"Caa/C"``; ``"SD"`` -> ``"D"``.  Labels it does not recognise are returned
    unchanged.
    """
    r = str(rating).strip()
    if r in ("D", "SD"):
        return "D"
    if r in SP_SCALE:
        base = r.rstrip("+-")
        return "CCC/C" if base in ("CCC", "CC", "C") else base
    if r in MOODYS_SCALE:
        base = r.rstrip("0123456789")
        return "Caa/C" if base in ("Caa", "Ca") else base
    return r


@dataclass
class TransitionMatrix:
    """Estimated rating migration over ``horizon`` years.

    Attributes
    ----------
    probabilities : pandas.DataFrame
        Rows = starting rating, columns = rating at the horizon (plus default
        and, for cohort matrices, a withdrawn ``"NR"`` column).  Rows sum to 1.
    counts : pandas.DataFrame
        Cohort: number of entity-cohort observations per cell.  Duration: number
        of observed direct transitions ``i -> j``.
    exposure : pandas.Series
        Cohort: observations starting in each rating.  Duration: entity-years
        spent in each rating.
    method : str
        ``"cohort"`` or ``"duration"``.
    horizon : float
        Horizon in years.
    scale : list of str
        Rating order used (best to worst, defaults last).
    default_states : list of str
        Labels treated as default (absorbing).
    generator : pandas.DataFrame or None
        Duration method only: the estimated intensity matrix (per year).
    n_cohorts : int
        Number of cohort dates pooled (cohort method).
    """

    probabilities: pd.DataFrame
    counts: pd.DataFrame
    exposure: pd.Series
    method: str
    horizon: float
    scale: list[str]
    default_states: list[str]
    generator: pd.DataFrame | None = None
    n_cohorts: int = 0
    _rank: dict[str, int] = field(default_factory=dict, repr=False)

    # -- derived quantities ------------------------------------------------

    @property
    def default_rates(self) -> pd.Series:
        """Probability of default within the horizon, per starting rating."""
        cols = [c for c in self.probabilities.columns if c in self.default_states]
        return self.probabilities[cols].sum(axis=1).rename("default")

    def summary(self) -> pd.DataFrame:
        """Per starting rating: ``n``, ``stable``, ``upgrade``, ``downgrade``,
        ``default``, ``withdrawn`` (probabilities) -- the table under an agency
        migration matrix.  Moves into default are not counted as downgrades."""
        rows = []
        for frm, row in self.probabilities.iterrows():
            r0 = self._rank[frm]
            up = down = stay = dflt = wd = 0.0
            for to, p in row.items():
                if to in self.default_states:
                    dflt += p
                elif to == WITHDRAWN:
                    wd += p
                elif self._rank[to] < r0:
                    up += p
                elif self._rank[to] > r0:
                    down += p
                else:
                    stay += p
            rows.append(
                {
                    "rating": frm,
                    "n": self.exposure.get(frm, np.nan),
                    "stable": stay,
                    "upgrade": up,
                    "downgrade": down,
                    "default": dflt,
                    "withdrawn": wd,
                }
            )
        return pd.DataFrame(rows).set_index("rating")

    def square(self) -> pd.DataFrame:
        """Square Markov matrix over rated + default states.

        Withdrawn mass is removed and each row renormalised (the agency
        "withdrawal-adjusted" convention); default rows are absorbing.

        Raises
        ------
        ValueError
            If a rating appears only as a destination, so its row is unknown.
        """
        p = self.probabilities.drop(columns=[WITHDRAWN], errors="ignore")
        states = sorted(set(p.index) | set(p.columns), key=lambda s: self._rank[s])
        missing = [
            s for s in states if s not in p.index and s not in self.default_states
        ]
        if missing:
            raise ValueError(
                f"rating(s) {missing} never observed as a starting rating; "
                "cannot build a square Markov matrix (use method='duration' or a "
                "coarser scale, e.g. grades=True)"
            )
        sq = pd.DataFrame(0.0, index=states, columns=states)
        for frm in states:
            if frm in self.default_states:
                sq.loc[frm, frm] = 1.0
                continue
            row = p.loc[frm].reindex(states, fill_value=0.0)
            total = row.sum()
            if total <= 0:
                sq.loc[frm, frm] = 1.0
            else:
                sq.loc[frm] = row / total
        return sq

    def to_horizon(self, years: float) -> pd.DataFrame:
        """Migration matrix over ``years`` (Markov extrapolation).

        Duration matrices use ``expm(generator * years)`` for any positive
        ``years``; cohort matrices require ``years`` to be a whole multiple of
        the estimation horizon and use the matrix power of :meth:`square`.
        """
        if years <= 0:
            raise ValueError("years must be positive")
        if self.method == "duration" and self.generator is not None:
            g = self.generator
            return pd.DataFrame(
                expm(g.to_numpy() * years), index=g.index, columns=g.columns
            )
        k = years / self.horizon
        if abs(k - round(k)) > 1e-9:
            raise ValueError(
                f"cohort matrix estimated over {self.horizon:g}y can only be "
                f"extrapolated to whole multiples of it (got {years:g}y)"
            )
        sq = self.square()
        return pd.DataFrame(
            np.linalg.matrix_power(sq.to_numpy(), int(round(k))),
            index=sq.index,
            columns=sq.columns,
        )

    def cumulative_default(self, years: Iterable[float]) -> pd.DataFrame:
        """Cumulative default probability by starting rating (rows) and year
        (columns), via :meth:`to_horizon`."""
        years = list(years)
        out = {}
        for y in years:
            m = self.to_horizon(y)
            dcols = [c for c in m.columns if c in self.default_states]
            out[y] = m[dcols].sum(axis=1)
        df = pd.DataFrame(out)
        return df.loc[[r for r in df.index if r not in self.default_states]]

    def plot(self, **kwargs):
        """Shortcut for :func:`migration_heatmap` on this matrix."""
        return migration_heatmap(self, **kwargs)


# -- estimation --------------------------------------------------------------


def _resolve_scale(
    labels: Sequence[str], scale, default_states, grades: bool
) -> list[str]:
    observed = [
        lab for lab in pd.unique(pd.Series(labels)) if lab not in _WITHDRAWN_LABELS
    ]
    if scale is None:
        if grades:
            if all(lab in _SP_GRADES for lab in observed):
                scale = list(_SP_GRADES)
            elif all(lab in _MOODYS_GRADES for lab in observed):
                scale = list(_MOODYS_GRADES)
        elif all(lab in SP_SCALE for lab in observed):
            scale = list(SP_SCALE)
        elif all(lab in MOODYS_SCALE for lab in observed):
            scale = list(MOODYS_SCALE)
        if scale is None:
            raise ValueError(
                "could not infer the rating scale (labels are not all S&P/Fitch or "
                "Moody's); pass scale=[best, ..., worst, default]"
            )
    scale = [str(s) for s in scale]
    if len(set(scale)) != len(scale):
        raise ValueError("scale contains duplicate labels")
    unknown = sorted({str(lab) for lab in observed} - set(scale) - set(default_states))
    if unknown:
        raise ValueError(f"ratings not in scale: {unknown}")
    for d in default_states:
        if d not in scale:
            scale.append(d)
    return scale


def _offset(years: float):
    months = years * 12
    if abs(months - round(months)) < 1e-9:
        return pd.DateOffset(months=int(round(months)))
    return pd.Timedelta(days=years * 365.25)


def _prepare(data, entity, date, rating, scale, default_states, withdrawn, grades):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    missing = [c for c in (entity, date, rating) if c not in data.columns]
    if missing:
        raise ValueError(f"data is missing column(s): {missing}")
    df = data[[entity, date, rating]].copy()
    df.columns = ["entity", "date", "rating"]
    n0 = len(df)
    df = df.dropna()
    if len(df) < n0:
        warnings.warn(
            f"dropped {n0 - len(df)} row(s) with missing entity/date/rating",
            UserWarning,
            stacklevel=3,
        )
    if df.empty:
        raise ValueError("no rating observations")
    try:
        df["date"] = pd.to_datetime(df["date"])
    except (ValueError, TypeError):
        # e.g. "2000-01-01" mixed with "2000-12-31 06:00" (pandas >= 2 infers
        # one format from the first element).
        df["date"] = pd.to_datetime(df["date"], format="mixed")
    df["rating"] = df["rating"].astype(str).str.strip()
    wd = set(_WITHDRAWN_LABELS) | set(withdrawn)
    df.loc[df["rating"].isin(wd), "rating"] = WITHDRAWN
    if grades:
        df["rating"] = df["rating"].map(
            lambda r: r if r == WITHDRAWN else rating_grade(r)
        )
        default_states = sorted({rating_grade(d) for d in default_states})
    default_states = [d for d in default_states]
    scale = _resolve_scale(df["rating"].tolist(), scale, default_states, grades)
    # Default labels present in the scale but never observed still count as
    # default states (e.g. both "SD" and "D" in SP_SCALE).
    defaults = [s for s in scale if s in default_states]

    df = df.reset_index(drop=True)
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["entity", "date", "_order"], kind="stable")
    dup = df.duplicated(["entity", "date"], keep="last")
    if dup.any():
        conflicts = (
            df.groupby(["entity", "date"])["rating"].nunique().gt(1).sum()
        )  # fmt: skip
        if conflicts:
            warnings.warn(
                f"{int(conflicts)} entity-date(s) have conflicting ratings; "
                "keeping the last row of each",
                UserWarning,
                stacklevel=3,
            )
        df = df[~dup]
    return df.drop(columns="_order"), scale, defaults


def transition_matrix(
    data: pd.DataFrame,
    *,
    entity: str = "entity",
    date: str = "date",
    rating: str = "rating",
    horizon: float = 1.0,
    method: str = "cohort",
    scale: Sequence[str] | None = None,
    grades: bool = False,
    cohorts: Sequence | None = None,
    freq: str = "YS",
    start=None,
    end=None,
    default_states: Sequence[str] = _DEFAULT_LABELS,
    withdrawn: Sequence[str] = (),
    include_withdrawn: bool = True,
) -> TransitionMatrix:
    """Estimate a rating migration matrix from rating-change observations.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per rating action / observation: ``entity``, ``date``,
        ``rating``.  A rating stays in force until the entity's next row.
    entity, date, rating : str
        Column names.
    horizon : float, default 1.0
        Horizon in years.
    method : {"cohort", "duration"}
        Estimator, see the module docstring.
    scale : sequence of str, optional
        Rating order best -> worst.  Inferred for S&P/Fitch and Moody's labels.
    grades : bool, default False
        Collapse notches to major grades first (``AA-`` -> ``AA``).
    cohorts : sequence of dates, optional
        Cohort start dates (cohort method).  Default: every ``freq`` period
        from the first observation while ``t + horizon <= end``.
    freq : str, default ``"YS"``
        Cohort spacing when ``cohorts`` is not given.
    start, end : date-like, optional
        Observation window.  ``end`` defaults to the last observation date.
    default_states : sequence of str
        Labels treated as default (absorbing).
    withdrawn : sequence of str
        Extra labels meaning "rating withdrawn" (``NR``/``WR``/``WD`` always are).
    include_withdrawn : bool, default True
        Cohort method: keep a ``"NR"`` column for entities withdrawn by the
        horizon.  ``False`` drops them (withdrawal-adjusted matrix).

    Returns
    -------
    TransitionMatrix
    """
    if method not in ("cohort", "duration"):
        raise ValueError("method must be 'cohort' or 'duration'")
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be a positive number of years")
    df, scale, defaults = _prepare(
        data, entity, date, rating, scale, default_states, withdrawn, grades
    )
    rank = {s: i for i, s in enumerate(scale)}
    rank[WITHDRAWN] = len(scale)
    start = pd.Timestamp(start) if start is not None else df["date"].min()
    end = pd.Timestamp(end) if end is not None else df["date"].max()
    if end <= start:
        raise ValueError("end must be after start")

    groups = {
        k: (g["date"].to_numpy(), g["rating"].to_numpy())
        for k, g in df.groupby("entity", sort=False)
    }

    if method == "cohort":
        tm = _cohort(groups, scale, defaults, rank, horizon, cohorts, freq, start, end)
        if not include_withdrawn:
            p = tm.counts.drop(columns=[WITHDRAWN], errors="ignore")
            keep = p.sum(axis=1) > 0
            p = p[keep]
            tm.counts = p
            tm.exposure = p.sum(axis=1).rename("n")
            tm.probabilities = p.div(p.sum(axis=1), axis=0)
        return tm
    return _duration(groups, scale, defaults, rank, horizon, start, end)


def _default_columns(present, defaults) -> set:
    """Default columns to show: those observed, else the scale's last default
    label (so a matrix always has a default column, but no all-zero ``SD``)."""
    seen = {d for d in defaults if d in set(present)}
    return seen or ({defaults[-1]} if defaults else set())


def _cohort(groups, scale, defaults, rank, horizon, cohorts, freq, start, end):
    off = _offset(horizon)
    if cohorts is None:
        dates = pd.date_range(pd.Timestamp(start).normalize(), end, freq=freq)
        cohorts = [t for t in dates if t >= start and t + off <= end]
    else:
        cohorts = [pd.Timestamp(t) for t in cohorts]
    if not cohorts:
        raise ValueError(
            "no cohort fits inside the observation window "
            f"({start.date()} .. {end.date()}) for a {horizon:g}y horizon"
        )

    pairs = []
    for t in cohorts:
        t64 = np.datetime64(t)
        t1 = np.datetime64(t + off)
        for dts, rts in groups.values():
            i0 = np.searchsorted(dts, t64, side="right") - 1
            if i0 < 0:
                continue
            r0 = rts[i0]
            if r0 in defaults or r0 == WITHDRAWN:
                continue
            i1 = np.searchsorted(dts, t1, side="right") - 1
            window = rts[i0 + 1 : i1 + 1]
            hit = [r for r in window if r in defaults]
            pairs.append((r0, hit[0] if hit else rts[i1]))
    if not pairs:
        raise ValueError("no entity is rated (and not in default) at any cohort date")

    pairs_df = pd.DataFrame(pairs, columns=["from", "to"])
    counts = pd.crosstab(pairs_df["from"], pairs_df["to"])
    rows = sorted(counts.index, key=rank.__getitem__)
    cols = sorted(
        set(counts.columns) | set(rows) | _default_columns(counts.columns, defaults),
        key=rank.__getitem__,
    )
    counts = counts.reindex(index=rows, columns=cols, fill_value=0)
    counts.index.name = "from"
    counts.columns.name = "to"
    probs = counts.div(counts.sum(axis=1), axis=0)
    return TransitionMatrix(
        probabilities=probs,
        counts=counts,
        exposure=counts.sum(axis=1).rename("n"),
        method="cohort",
        horizon=float(horizon),
        scale=list(scale),
        default_states=list(defaults),
        n_cohorts=len(cohorts),
        _rank=rank,
    )


def _duration(groups, scale, defaults, rank, horizon, start, end):
    states = [s for s in scale]
    idx = {s: i for i, s in enumerate(states)}
    n = len(states)
    N = np.zeros((n, n))
    T = np.zeros(n)
    s64, e64 = np.datetime64(start), np.datetime64(end)
    # Exact year fraction (np.timedelta64 * float truncates to whole days).
    year_s = 365.25 * 86400.0
    sec = np.timedelta64(1, "s")

    for dts, rts in groups.values():
        k = len(dts)
        for i in range(k):
            r = rts[i]
            if r == WITHDRAWN or r in defaults:
                # Censored by withdrawal; absorbed by default.
                if r in defaults:
                    break
                continue
            seg_start = max(dts[i], s64)
            seg_end = dts[i + 1] if i + 1 < k else e64
            seg_end = min(seg_end, e64)
            if seg_end > seg_start:
                T[idx[r]] += (seg_end - seg_start) / sec / year_s
            if i + 1 < k and s64 < dts[i + 1] <= e64:
                nxt = rts[i + 1]
                if nxt != WITHDRAWN and nxt != r:
                    N[idx[r], idx[nxt]] += 1

    observed = [
        s
        for s in states
        if T[idx[s]] > 0 or N[:, idx[s]].sum() > 0 or N[idx[s]].sum() > 0
    ]
    observed = sorted(
        set(observed) | _default_columns(observed, defaults), key=rank.__getitem__
    )
    if not any(T[idx[s]] > 0 for s in observed):
        raise ValueError("no time at risk in any rating inside the observation window")
    sel = [idx[s] for s in observed]
    Nsub = N[np.ix_(sel, sel)]
    Tsub = T[sel]
    with np.errstate(divide="ignore", invalid="ignore"):
        G = np.where(Tsub[:, None] > 0, Nsub / Tsub[:, None], 0.0)
    np.fill_diagonal(G, 0.0)
    np.fill_diagonal(G, -G.sum(axis=1))
    gen = pd.DataFrame(G, index=observed, columns=observed)
    P = pd.DataFrame(expm(G * horizon), index=observed, columns=observed)
    rows = [s for s in observed if s not in defaults and Tsub[observed.index(s)] > 0]
    probs = P.loc[rows].clip(lower=0.0)
    probs = probs.div(probs.sum(axis=1), axis=0)
    counts = pd.DataFrame(Nsub, index=observed, columns=observed).loc[rows].astype(int)
    exposure = pd.Series(Tsub, index=observed).loc[rows].rename("years")
    for f in (probs, counts):
        f.index.name, f.columns.name = "from", "to"
    return TransitionMatrix(
        probabilities=probs,
        counts=counts,
        exposure=exposure,
        method="duration",
        horizon=float(horizon),
        scale=list(scale),
        default_states=list(defaults),
        generator=gen,
        _rank=rank,
    )


# -- plotting ----------------------------------------------------------------


def _blend(color, weight):
    base = np.array(to_rgb(color))
    return tuple(1.0 - weight * (1.0 - base))


def migration_heatmap(
    tm: TransitionMatrix | pd.DataFrame,
    *,
    ax=None,
    annot: bool = True,
    fmt: str = "{:.1%}",
    hide_below: float = 0.0005,
    show_n: bool = True,
    upgrade_color: str = "#1a9850",
    downgrade_color: str = "#d73027",
    stable_color: str = "#4575b4",
    default_color: str = "#67001f",
    title: str | None = None,
):
    """Draw a migration matrix: stable diagonal, upgrades and downgrades in
    separate colours, cell shade ~ sqrt(probability) so small migrations stay
    visible.

    Parameters
    ----------
    tm : TransitionMatrix or pandas.DataFrame
        A fitted matrix, or a row-stochastic DataFrame whose index/columns are
        ordered best -> worst (default/withdrawn columns last).
    ax : matplotlib.axes.Axes, optional
    annot : bool
        Write probabilities in cells.
    fmt : str
        Format for annotations.
    hide_below : float
        Cells below this probability are left blank (no annotation).
    show_n : bool
        Append ``(n=...)`` / ``(... yrs)`` to row labels for fitted matrices.
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes
        With ``ax.migration`` set to the probability DataFrame.
    """
    if isinstance(tm, TransitionMatrix):
        p = tm.probabilities
        defaults = set(tm.default_states)
        rank = tm._rank
    elif isinstance(tm, pd.DataFrame):
        p = tm.astype(float)
        defaults = {c for c in p.columns if str(c) in _DEFAULT_LABELS}
        order = list(dict.fromkeys(list(p.index) + list(p.columns)))
        rank = {s: i for i, s in enumerate(order)}
        rank[WITHDRAWN] = len(order) + 1
    else:
        raise TypeError("tm must be a TransitionMatrix or a DataFrame")
    if p.empty:
        raise ValueError("empty migration matrix")
    if not np.all(np.isfinite(p.to_numpy())) or (p.to_numpy() < -1e-12).any():
        raise ValueError("probabilities must be finite and non-negative")

    if ax is None:
        nr, nc = p.shape
        _, ax = plt.subplots(
            figsize=(max(6.0, 0.75 * nc + 2), max(4.0, 0.5 * nr + 1.5))
        )
    nr, nc = p.shape
    img = np.ones((nr, nc, 3))
    for i, frm in enumerate(p.index):
        for j, to in enumerate(p.columns):
            v = float(p.iat[i, j])
            if to in defaults:
                color = default_color
            elif to == WITHDRAWN:
                color = "0.45"
            elif rank.get(to, 0) < rank.get(frm, 0):
                color = upgrade_color
            elif rank.get(to, 0) > rank.get(frm, 0):
                color = downgrade_color
            else:
                color = stable_color
            w = float(np.sqrt(np.clip(v, 0.0, 1.0)))
            rgb = _blend(color, 0.9 * w)
            img[i, j] = rgb
            if annot and v >= hide_below:
                lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if lum < 0.5 else "black",
                    fontweight="bold" if frm == to else "normal",
                )
    ax.imshow(img, aspect="auto", interpolation="nearest")
    # Outline the diagonal (stable) cells.
    for i, frm in enumerate(p.index):
        if frm in p.columns:
            j = list(p.columns).index(frm)
            ax.add_patch(
                plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=1.2, ec="0.2")
            )
    labels = [str(r) for r in p.index]
    if show_n and isinstance(tm, TransitionMatrix):
        if tm.method == "cohort":
            labels = [f"{r} (n={int(tm.exposure[r]):,})" for r in p.index]
        else:
            labels = [f"{r} ({tm.exposure[r]:,.0f} yrs)" for r in p.index]
    ax.set_xticks(range(nc))
    ax.set_xticklabels([str(c) for c in p.columns])
    ax.set_yticks(range(nr))
    ax.set_yticklabels(labels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Rating at horizon")
    ax.set_ylabel("Starting rating")
    ax.set_xticks(np.arange(-0.5, nc, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nr, 1), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    if title is None and isinstance(tm, TransitionMatrix):
        title = f"{tm.horizon:g}-year rating migration ({tm.method})"
    if title:
        ax.set_title(title, pad=24)
    ax.migration = p
    return ax


def cumulative_default_curve(
    tm: TransitionMatrix,
    years: Iterable[float] | None = None,
    *,
    ratings: Sequence[str] | None = None,
    ax=None,
    log: bool = True,
    cmap: str = "plasma",
):
    """Cumulative default probability term structure by starting rating.

    Extrapolates ``tm`` with :meth:`TransitionMatrix.to_horizon` (Markov).
    Returns the axes with ``ax.cumulative_default`` (rows = rating, columns =
    years).
    """
    if not isinstance(tm, TransitionMatrix):
        raise TypeError("tm must be a TransitionMatrix")
    if years is None:
        years = [tm.horizon * k for k in range(1, int(10 / tm.horizon) + 1)] or [
            tm.horizon
        ]
    years = list(years)
    cdr = tm.cumulative_default(years)
    if ratings is not None:
        unknown = [r for r in ratings if r not in cdr.index]
        if unknown:
            raise ValueError(f"unknown rating(s): {unknown}")
        cdr = cdr.loc[list(ratings)]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))
    colors = plt.get_cmap(cmap)(np.linspace(0.0, 0.85, max(len(cdr), 2)))
    for c, (r, row) in zip(colors, cdr.iterrows()):
        vals = row.to_numpy(dtype=float)
        if log:
            vals = np.where(vals > 0, vals, np.nan)
        ax.plot(years, vals, marker="o", ms=3, color=c, label=str(r))
    if log and np.isfinite(cdr.to_numpy()).any() and (cdr.to_numpy() > 0).any():
        ax.set_yscale("log")
    ax.set_xlabel("Years")
    ax.set_ylabel("Cumulative default probability")
    ax.set_title(f"Cumulative default rates ({tm.method}, Markov extrapolation)")
    ax.legend(title="Rating", fontsize=8, ncol=2 if len(cdr) > 8 else 1)
    ax.grid(True, alpha=0.3)
    ax.cumulative_default = cdr
    return ax
