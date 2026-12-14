"""General ML plotting tools for riskplot (Phase 2).

Modern, framework-agnostic model-evaluation plots in the spirit of
Yellowbrick, but matplotlib + plotly and never coupled to a model object --
every function takes plain arrays.  Metric computation uses ``scikit-learn``
when the ``[ml]`` extra is installed; trivial cases are pure numpy.

Modules are scaffolded now; implementations land in Phase 2.
"""

from __future__ import annotations

from .classification import (
    calibration_plot,
    confusion_matrix,
    pr_curve,
    roc_curve,
    threshold_analysis,
)
from .importance import feature_importance, permutation_importance_plot
from .learning import learning_curve, validation_curve
from .ranking import cumulative_gains, gains_table, ks_plot, ks_statistic, lift_chart
from .regression import pred_vs_actual, qq_residuals, residual_plot

__all__ = [
    "roc_curve",
    "pr_curve",
    "confusion_matrix",
    "calibration_plot",
    "threshold_analysis",
    "gains_table",
    "cumulative_gains",
    "lift_chart",
    "ks_plot",
    "ks_statistic",
    "residual_plot",
    "pred_vs_actual",
    "qq_residuals",
    "feature_importance",
    "permutation_importance_plot",
    "learning_curve",
    "validation_curve",
]
