"""Estimators that operate on explicit risk sets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np

from auc.risk_sets import RiskSet


ScoreFn = Callable[[int, Any, float], float]


@dataclass(frozen=True)
class MatchedAUCResult:
    """Matched AUC and its case-level contributions."""

    estimate: float
    case_contributions: tuple[float, ...]
    n_cases: int
    n_pairs: int


def estimate_matched_auc(risk_sets: Iterable[RiskSet], score: ScoreFn) -> MatchedAUCResult:
    """Estimate a matched AUC by averaging one contribution per case.

    For case ``i`` with risk set ``R_i``, the contribution is the mean of the
    pairwise win indicators over controls in ``R_i``.  Risk sets are therefore
    not flattened: a case with 2 controls and a case with 200 controls each
    receive one case-level weight in the final mean.

    ``score(subject_id, disease, time)`` must return the model score for that
    subject at the case's evaluation time.  Ties count as 0.5.
    """
    contributions: list[float] = []
    n_pairs = 0
    for risk_set in risk_sets:
        if not risk_set.control_subject_ids:
            continue
        case_score = float(score(risk_set.case_subject_id, risk_set.disease, risk_set.case_time))
        control_scores = np.asarray([
            score(subject_id, risk_set.disease, risk_set.case_time)
            for subject_id in risk_set.control_subject_ids
        ], dtype=float)
        wins = (case_score > control_scores).astype(float)
        wins += 0.5 * (case_score == control_scores)
        contributions.append(float(wins.mean()))
        n_pairs += len(control_scores)

    if not contributions:
        raise ValueError("no risk set with at least one control")
    return MatchedAUCResult(
        estimate=float(np.mean(contributions)),
        case_contributions=tuple(contributions),
        n_cases=len(contributions),
        n_pairs=n_pairs,
    )


def estimate_matched_auc_at_positions(risk_sets: Iterable[RiskSet], score_at: Callable[[int, Any], float]) -> MatchedAUCResult:
    """Matched AUC for risk sets carrying explicit forward-pass positions.

    ``score_at(position, disease)`` keeps the model-specific score lookup out
    of the risk-set and estimator logic.  ``disease`` is typically a
    ``(domain_name, token_id)`` pair.
    """
    contributions: list[float] = []
    n_pairs = 0
    for risk_set in risk_sets:
        if risk_set.case_score_position is None or not risk_set.control_score_positions:
            continue
        case_score = float(score_at(risk_set.case_score_position, risk_set.disease))
        control_scores = np.asarray([
            score_at(position, risk_set.disease)
            for position in risk_set.control_score_positions
        ], dtype=float)
        wins = (case_score > control_scores).astype(float)
        wins += 0.5 * (case_score == control_scores)
        contributions.append(float(wins.mean()))
        n_pairs += len(control_scores)
    if not contributions:
        raise ValueError("no risk set with explicit score positions and at least one control")
    return MatchedAUCResult(float(np.mean(contributions)), tuple(contributions), len(contributions), n_pairs)
