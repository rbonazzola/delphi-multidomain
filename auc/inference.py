"""Uncertainty and paired comparison for risk-set estimators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from auc.estimators import ScoreFn
from auc.risk_sets import RiskSet


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap summary for two models evaluated on the same risk sets."""

    estimate_a: float
    estimate_b: float
    delta: float
    se_delta: float
    covariance: float
    z: float
    bootstrap_a: tuple[float, ...]
    bootstrap_b: tuple[float, ...]


def weighted_matched_auc(
    risk_sets: list[RiskSet],
    score: ScoreFn,
    subject_weights: dict[int, float] | None = None,
) -> float:
    """Matched AUC with optional case/control subject weights.

    A control's weight affects its contribution within each case, while a
    case's weight affects the final average over cases.  This preserves the
    dependence created when one control is reused by multiple cases.
    """
    case_values: list[tuple[float, float]] = []
    for risk_set in risk_sets:
        case_weight = 1.0 if subject_weights is None else subject_weights.get(risk_set.case_subject_id, 0.0)
        if case_weight <= 0 or not risk_set.control_subject_ids:
            continue
        case_score = float(score(risk_set.case_subject_id, risk_set.disease, risk_set.case_time))
        controls = []
        for subject_id in risk_set.control_subject_ids:
            control_weight = 1.0 if subject_weights is None else subject_weights.get(subject_id, 0.0)
            if control_weight > 0:
                control_score = float(score(subject_id, risk_set.disease, risk_set.case_time))
                win = float(case_score > control_score) + 0.5 * float(case_score == control_score)
                controls.append((control_weight, win))
        total_control_weight = sum(weight for weight, _ in controls)
        if total_control_weight <= 0:
            continue
        case_value = sum(weight * win for weight, win in controls) / total_control_weight
        case_values.append((case_weight, case_value))

    total_case_weight = sum(weight for weight, _ in case_values)
    if total_case_weight <= 0:
        return float("nan")
    return sum(weight * value for weight, value in case_values) / total_case_weight


def paired_subject_bootstrap(
    risk_sets: list[RiskSet],
    score_a: ScoreFn,
    score_b: ScoreFn,
    *,
    n_bootstrap: int = 1000,
    seed: int = 142,
) -> PairedBootstrapResult:
    """Compare two models with shared Poisson(1) subject bootstrap weights.

    The same subject weights are applied to both models.  Therefore the
    covariance between their estimates is retained rather than incorrectly
    treating the two AUCs as independent.
    """
    if n_bootstrap < 2:
        raise ValueError("n_bootstrap must be at least 2")
    subject_ids = sorted({
        subject_id
        for risk_set in risk_sets
        for subject_id in (risk_set.case_subject_id, *risk_set.control_subject_ids)
    })
    if not subject_ids:
        raise ValueError("risk_sets must contain at least one subject")

    point_a = weighted_matched_auc(risk_sets, score_a)
    point_b = weighted_matched_auc(risk_sets, score_b)
    rng = np.random.default_rng(seed)
    bootstrap_a, bootstrap_b = [], []
    for _ in range(n_bootstrap):
        draws = rng.poisson(1.0, size=len(subject_ids))
        weights = dict(zip(subject_ids, draws.tolist()))
        value_a = weighted_matched_auc(risk_sets, score_a, weights)
        value_b = weighted_matched_auc(risk_sets, score_b, weights)
        if np.isfinite(value_a) and np.isfinite(value_b):
            bootstrap_a.append(value_a)
            bootstrap_b.append(value_b)
    if len(bootstrap_a) < 2:
        raise ValueError("too few valid bootstrap replicates")

    a = np.asarray(bootstrap_a)
    b = np.asarray(bootstrap_b)
    covariance = float(np.cov(a, b, ddof=1)[0, 1])
    delta_bootstrap = b - a
    se_delta = float(np.std(delta_bootstrap, ddof=1))
    delta = point_b - point_a
    z = float(delta / se_delta) if se_delta > 0 else float("nan")
    return PairedBootstrapResult(
        estimate_a=point_a,
        estimate_b=point_b,
        delta=delta,
        se_delta=se_delta,
        covariance=covariance,
        z=z,
        bootstrap_a=tuple(float(x) for x in a),
        bootstrap_b=tuple(float(x) for x in b),
    )
