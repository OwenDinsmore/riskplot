"""Decision curve analysis (net benefit) for risk models.

ROC and calibration plots say how well a model ranks and how honest its
probabilities are; neither says whether acting on the model beats the simple
policies "treat everyone" or "treat no one".  Decision curve analysis
(Vickers & Elkin, 2006) answers that: at a threshold probability ``p_t`` a
case is flagged when its predicted risk is ``>= p_t``, and

    net benefit = TP / n - FP / n * p_t / (1 - p_t)

i.e. true positives per case minus false positives weighted by the odds at
which a decision maker is indifferent between a missed event and a needless
intervention.  Everything here is numpy; no scikit-learn is needed.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._common import ensure_ax

__all__ = [
    "net_benefit",
    "treat_all_net_benefit",
    "interventions_avoided",
    "decision_curve",
]

_DEFAULT_THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def _thresholds(thresholds: Any) -> np.ndarray:
    if thresholds is None:
        return _DEFAULT_THRESHOLDS.copy()
    t = np.atleast_1d(np.asarray(thresholds, dtype=float)).ravel()
    if t.size == 0:
        raise ValueError("thresholds must not be empty")
    if not np.all(np.isfinite(t)) or np.any(t <= 0) or np.any(t >= 1):
        raise ValueError(
            "thresholds must be finite probabilities strictly between 0 and 1"
        )
    return t


def _binary_labels(y_true: Any) -> np.ndarray:
    """0/1 float labels with NaN marking missing entries.

    Accepts booleans, any two-value numeric encoding and string/object labels
    (e.g. ``"yes"``/``"no"``); the larger value is the event, as in the other
    ``riskplot.ml`` plotters.  ``None`` / NaN are kept as missing (NaN) rather
    than being silently counted as negatives.
    """
    y = np.asarray(y_true).ravel()
    if y.dtype.kind == "b":
        return y.astype(float)
    if y.dtype.kind in "iuf":
        vals = y.astype(float)
        missing = np.isnan(vals)
    else:
        missing = np.array(
            [v is None or (isinstance(v, float) and np.isnan(v)) for v in y],
            dtype=bool,
        )
        try:
            vals = np.full(y.shape, np.nan)
            vals[~missing] = y[~missing].astype(float)
        except (TypeError, ValueError):
            vals = y.astype(str)
    present = vals[~missing]
    unique = np.unique(present)
    if unique.size > 2:
        raise ValueError(f"Binary targets expected; found {unique.size} unique values")
    out = np.full(y.shape, np.nan)
    if unique.size == 2:
        out[~missing] = (present == unique[-1]).astype(float)
    elif unique.size == 1:
        # One class only: a numeric label is an event iff it is > 0 (all-zero
        # labels must not become all events); a lone string is ambiguous.
        if present.dtype.kind != "f":
            raise ValueError(
                f"Only one label value ({unique[0]!r}) present; cannot tell "
                "whether it is the event or the non-event class"
            )
        out[~missing] = (present > 0).astype(float)
    return out


def _prepare(y_true: Any, y_prob: Any, *, name: str = "y_prob"):
    """Validate one score vector against labels; drop rows with missing values."""
    y_raw = np.asarray(y_true).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    if y_raw.size != p.size:
        raise ValueError(
            f"y_true and {name} must have the same length "
            f"({y_raw.size} != {p.size})"
        )
    y = _binary_labels(y_raw)
    keep = ~np.isnan(y) & ~np.isnan(p)
    dropped = int((~keep).sum())
    if dropped:
        warnings.warn(
            f"Dropped {dropped} row(s) with missing labels or {name}.",
            UserWarning,
            stacklevel=3,
        )
    y, p = y[keep], p[keep]
    if y.size == 0:
        raise ValueError("No rows left after dropping missing values")
    if np.any(~np.isfinite(p)) or p.min() < 0 or p.max() > 1:
        raise ValueError(
            f"{name} must be predicted probabilities in [0, 1]; got values in "
            f"[{p.min():.3g}, {p.max():.3g}]. Calibrate or rescale scores first: "
            "net benefit is defined on the probability scale."
        )
    return y, p


def _nb_from_arrays(y: np.ndarray, p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vectorised, tie-safe net benefit (flag when ``p >= t``)."""
    n = y.size
    pos = np.sort(p[y == 1])
    neg = np.sort(p[y == 0])
    # number of scores >= t  ==  len - (number of scores < t)
    tp = pos.size - np.searchsorted(pos, t, side="left")
    fp = neg.size - np.searchsorted(neg, t, side="left")
    return tp / n - fp / n * (t / (1.0 - t))


def net_benefit(
    y_true: Any,
    y_prob: Any,
    thresholds: Any = None,
    *,
    standardized: bool = False,
) -> np.ndarray:
    """Net benefit of flagging cases whose predicted risk is ``>= threshold``.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels (two-value encodings and booleans accepted;
        the larger value is the event).
    y_prob : array-like
        Predicted event probabilities in ``[0, 1]``.
    thresholds : array-like, optional
        Threshold probabilities strictly inside ``(0, 1)``.  Defaults to
        ``0.01, 0.02, ..., 0.99``.
    standardized : bool, default False
        Divide by prevalence (Kerr et al.'s standardized net benefit, where 1
        is a perfect model and 0 is "treat none").

    Returns
    -------
    numpy.ndarray
        Net benefit at each threshold.
    """
    t = _thresholds(thresholds)
    y, p = _prepare(y_true, y_prob)
    nb = _nb_from_arrays(y, p, t)
    return _standardize(nb, y) if standardized else nb


def treat_all_net_benefit(
    y_true: Any, thresholds: Any = None, *, standardized: bool = False
) -> np.ndarray:
    """Net benefit of the "treat everyone" policy at each threshold."""
    t = _thresholds(thresholds)
    y = _binary_labels(np.asarray(y_true).ravel())
    y = y[~np.isnan(y)]
    if y.size == 0:
        raise ValueError("y_true has no non-missing labels")
    prev = y.mean()
    nb = prev - (1.0 - prev) * t / (1.0 - t)
    return _standardize(nb, y) if standardized else nb


def interventions_avoided(
    y_true: Any, y_prob: Any, thresholds: Any = None, *, per: float = 100.0
) -> np.ndarray:
    """Net reduction in interventions per ``per`` cases versus "treat all".

    ``(NB_model - NB_all) / (p_t / (1 - p_t)) * per`` -- the number of
    unnecessary interventions avoided with no loss of true positives.
    """
    t = _thresholds(thresholds)
    y, p = _prepare(y_true, y_prob)
    prev = y.mean()
    nb_all = prev - (1.0 - prev) * t / (1.0 - t)
    return (_nb_from_arrays(y, p, t) - nb_all) / (t / (1.0 - t)) * per


def _standardize(nb: np.ndarray, y: np.ndarray) -> np.ndarray:
    prev = y.mean()
    if prev == 0:
        raise ValueError("standardized net benefit needs at least one event")
    return nb / prev


def decision_curve(
    y_true: Any,
    y_prob: Any,
    *,
    thresholds: Any = None,
    labels: Sequence[str] | None = None,
    standardized: bool = False,
    n_boot: int = 0,
    ci: float = 0.95,
    random_state: int | None = None,
    show_treat_all: bool = True,
    show_treat_none: bool = True,
    ax: Any = None,
):
    """Plot a decision curve: net benefit against threshold probability.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_prob : array-like or mapping
        Predicted probabilities for one model, a 2-D array with one column
        per model, or a mapping ``{name: probabilities}`` to compare models.
    thresholds : array-like, optional
        Threshold probabilities in ``(0, 1)``; default ``0.01 .. 0.99``.
    labels : sequence of str, optional
        Model names when ``y_prob`` is an array.
    standardized : bool, default False
        Plot standardized net benefit (net benefit / prevalence).
    n_boot : int, default 0
        If positive, draw a percentile bootstrap band per model from
        ``n_boot`` case resamples (seeded by ``random_state``).
    ci : float, default 0.95
        Coverage of the bootstrap band.
    random_state : int, optional
        Seed for the bootstrap.
    show_treat_all, show_treat_none : bool, default True
        Draw the reference policies.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        With ``ax.decision_curve`` set to a dict holding ``thresholds``,
        ``prevalence``, ``treat_all``, ``models`` (name -> net benefit),
        ``ci`` (name -> ``(lower, upper)``, only when bootstrapped) and
        ``useful_range`` (name -> thresholds where the model beats both
        reference policies).

    Notes
    -----
    Rows with a missing label or a missing probability in *any* model are
    dropped (with a warning) so every curve is computed on the same cases.
    """
    t = _thresholds(thresholds)
    if not 0 < ci < 1:
        raise ValueError(f"ci must be in (0, 1); got {ci!r}")
    if n_boot < 0:
        raise ValueError(f"n_boot must be >= 0; got {n_boot!r}")

    models = _models(y_prob, labels)
    y_raw = np.asarray(y_true).ravel()
    for name, p in models.items():
        if p.size != y_raw.size:
            raise ValueError(
                f"y_true and model {name!r} must have the same length "
                f"({y_raw.size} != {p.size})"
            )
    y_all = _binary_labels(y_raw)
    keep = ~np.isnan(y_all)
    for p in models.values():
        keep &= ~np.isnan(p)
    if (~keep).sum():
        warnings.warn(
            f"Dropped {int((~keep).sum())} row(s) with missing labels or "
            "probabilities.",
            UserWarning,
            stacklevel=2,
        )
    y = y_all[keep]
    models = {k: v[keep] for k, v in models.items()}
    for name, p in models.items():
        _prepare(y, p, name=f"probabilities for {name!r}")
    if y.size == 0:
        raise ValueError("No rows left after dropping missing values")
    prev = float(y.mean())
    if standardized and prev == 0:
        raise ValueError("standardized net benefit needs at least one event")
    scale = 1.0 / prev if standardized else 1.0

    nb_all = (prev - (1.0 - prev) * t / (1.0 - t)) * scale
    curves = {k: _nb_from_arrays(y, p, t) * scale for k, p in models.items()}

    bands: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if n_boot:
        rng = np.random.default_rng(random_state)
        idx = rng.integers(0, y.size, size=(n_boot, y.size))
        alpha = (1.0 - ci) / 2.0
        for k, p in models.items():
            boot = np.empty((n_boot, t.size))
            for b in range(n_boot):
                yb = y[idx[b]]
                pb = p[idx[b]]
                s = 1.0 / yb.mean() if standardized and yb.mean() > 0 else scale
                boot[b] = _nb_from_arrays(yb, pb, t) * s
            lo, hi = np.quantile(boot, [alpha, 1.0 - alpha], axis=0)
            bands[k] = (lo, hi)

    useful = {k: t[(nb > nb_all) & (nb > 0)] for k, nb in curves.items()}

    ax = ensure_ax(ax, figsize=(7.0, 4.5))
    if show_treat_none:
        ax.axhline(0.0, color="0.2", lw=1, label="treat none")
    if show_treat_all:
        ax.plot(t, nb_all, color="0.55", lw=1.2, ls="--", label="treat all")
    for k, nb in curves.items():
        (line,) = ax.plot(t, nb, lw=2, label=k)
        if k in bands:
            ax.fill_between(
                t, bands[k][0], bands[k][1], color=line.get_color(), alpha=0.18, lw=0
            )

    top = max([float(np.max(nb)) for nb in curves.values()] + [prev * scale, 0.0])
    top = top if top > 0 else 1.0
    ax.set_ylim(-0.1 * top, 1.08 * top)
    if t.max() > t.min():
        ax.set_xlim(t.min(), t.max())
    ax.set_xlabel("Threshold probability")
    ax.set_ylabel("Standardized net benefit" if standardized else "Net benefit")
    ax.set_title("Decision curve")
    ax.legend(loc="upper right", frameon=False)
    ax.decision_curve = {
        "thresholds": t,
        "prevalence": prev,
        "treat_all": nb_all,
        "models": curves,
        "ci": bands,
        "useful_range": useful,
    }
    return ax


def _models(y_prob: Any, labels: Sequence[str] | None) -> dict[str, np.ndarray]:
    if isinstance(y_prob, Mapping):
        if not y_prob:
            raise ValueError("y_prob mapping is empty")
        if labels is not None:
            raise ValueError("labels= cannot be combined with a mapping of models")
        return {str(k): np.asarray(v, dtype=float).ravel() for k, v in y_prob.items()}
    arr = np.asarray(y_prob, dtype=float)
    if arr.ndim <= 1:
        cols = [arr.ravel()]
    elif arr.ndim == 2:
        cols = [arr[:, j] for j in range(arr.shape[1])]
    else:
        raise ValueError(f"y_prob must be 1-D or 2-D; got {arr.ndim}-D")
    if labels is None:
        labels = (
            ["model"]
            if len(cols) == 1
            else [f"model {i + 1}" for i in range(len(cols))]
        )
    labels = [str(x) for x in labels]
    if len(labels) != len(cols):
        raise ValueError(f"Got {len(labels)} labels for {len(cols)} model(s)")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique")
    return dict(zip(labels, cols))
