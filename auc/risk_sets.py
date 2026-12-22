"""Construction of per-case risk sets for AUC and C-index estimators.

This module deliberately knows nothing about model scores.  It turns event and
follow-up tables into one explicit set of eligible controls per case.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


ControlDefinition = Literal["never", "not_yet"]
CensoringPolicy = Literal["none", "observed_at_case_time"]
MatchingMethod = Literal["all", "sampled"]


@dataclass(frozen=True)
class RiskSetSpec:
    """Rules shared by all per-case risk sets in an evaluation."""

    stratum_keys: tuple[str, ...] = ()
    control_definition: ControlDefinition = "never"
    censoring_policy: CensoringPolicy = "none"
    matching_method: MatchingMethod = "all"
    n_controls: int | None = None
    replacement: bool = False
    random_seed: int = 142

    def __post_init__(self) -> None:
        if self.control_definition not in ("never", "not_yet"):
            raise ValueError(f"unknown control_definition: {self.control_definition!r}")
        if self.censoring_policy not in ("none", "observed_at_case_time"):
            raise ValueError(f"unknown censoring_policy: {self.censoring_policy!r}")
        if self.matching_method not in ("all", "sampled"):
            raise ValueError(f"unknown matching_method: {self.matching_method!r}")
        if self.matching_method == "sampled" and (self.n_controls is None or self.n_controls < 1):
            raise ValueError("sampled matching requires n_controls >= 1")
        if self.matching_method == "all" and self.n_controls is not None:
            raise ValueError("n_controls is only valid with matching_method='sampled'")
        if self.matching_method == "sampled" and self.replacement and self.n_controls is None:
            raise ValueError("replacement sampling requires n_controls")


@dataclass(frozen=True)
class RiskSet:
    """Eligible controls for one case at one event time."""

    case_subject_id: int
    disease: Any
    case_time: float
    control_subject_ids: tuple[int, ...]
    stratum: tuple[Any, ...] = field(default_factory=tuple)
    case_score_position: int | None = None
    control_score_positions: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.control_score_positions and len(self.control_score_positions) != len(self.control_subject_ids):
            raise ValueError("control_score_positions must align with control_subject_ids")

    @property
    def n_controls(self) -> int:
        return len(self.control_subject_ids)


def build_risk_sets(
    cases: pd.DataFrame,
    subjects: pd.DataFrame,
    events: pd.DataFrame,
    spec: RiskSetSpec,
) -> list[RiskSet]:
    """Build one :class:`RiskSet` per case.

    Required columns:

    ``cases``: ``subject_id``, ``disease``, ``case_time`` and all
    ``spec.stratum_keys``.

    ``subjects``: ``subject_id``, ``observation_end`` and all stratum keys.
    ``observation_end`` is only used when the censoring policy is
    ``observed_at_case_time``.

    ``events``: ``subject_id``, ``disease`` and ``event_time``.  It contains
    all observed events, not only the rows in ``cases``.

    With ``never`` a control has no observed event for that disease.  With
    ``not_yet`` it may have an event later, but not at or before the case time.
    ``censoring_policy='none'`` intentionally preserves the historical Delphi
    behavior: observation_end is not used to filter controls.
    """
    _require_columns(cases, {"subject_id", "disease", "case_time", *spec.stratum_keys}, "cases")
    _require_columns(subjects, {"subject_id", *spec.stratum_keys}, "subjects")
    _require_columns(events, {"subject_id", "disease", "event_time"}, "events")
    if spec.censoring_policy == "observed_at_case_time":
        _require_columns(subjects, {"observation_end"}, "subjects")

    if subjects["subject_id"].duplicated().any():
        raise ValueError("subjects must contain one row per subject_id")

    events_by_disease = {
        disease: group.groupby("subject_id")["event_time"].min()
        for disease, group in events.groupby("disease", sort=False)
    }
    rng = np.random.default_rng(spec.random_seed)
    results: list[RiskSet] = []

    for case in cases.itertuples(index=False):
        disease = getattr(case, "disease")
        case_id = int(getattr(case, "subject_id"))
        case_time = float(getattr(case, "case_time"))
        stratum = tuple(getattr(case, key) for key in spec.stratum_keys)

        candidates = subjects
        if spec.stratum_keys:
            mask = np.ones(len(subjects), dtype=bool)
            for key, value in zip(spec.stratum_keys, stratum):
                mask &= subjects[key].to_numpy() == value
            candidates = subjects.loc[mask]
        candidates = candidates[candidates.subject_id != case_id]

        disease_events = events_by_disease.get(disease)
        if disease_events is not None:
            candidate_event_times = candidates.subject_id.map(disease_events)
            if spec.control_definition == "never":
                candidates = candidates[candidate_event_times.isna()]
            else:
                candidates = candidates[candidate_event_times.isna() | (candidate_event_times > case_time)]
        elif spec.control_definition == "not_yet":
            # No observed disease events means every candidate is not-yet diagnosed.
            pass

        if spec.censoring_policy == "observed_at_case_time":
            candidates = candidates[candidates.observation_end >= case_time]

        ids = candidates.subject_id.to_numpy(dtype=np.int64)
        if spec.matching_method == "sampled" and len(ids):
            if not spec.replacement and len(ids) < spec.n_controls:
                raise ValueError(
                    f"case {case_id} has only {len(ids)} eligible controls, "
                    f"but n_controls={spec.n_controls} was requested"
                )
            ids = rng.choice(ids, size=spec.n_controls, replace=spec.replacement)
        results.append(RiskSet(case_id, disease, case_time, tuple(int(x) for x in ids), stratum))

    return results


def risk_sets_from_legacy_lookup(tokens_df: pd.DataFrame, case_ctrl_lookup, case_offset: int = 1) -> list[RiskSet]:
    """Adapt the existing token-index lookup to one explicit set per case.

    ``case_ctrl_lookup`` is the structure returned by ``auc.aucs.case_control_lookup``:
    ``(domain, token_id) -> (sex, age_range) -> (case_indices, control_indices)``.
    Case indices are diagnosis indices when ``case_offset=1`` and already-scored
    positions when ``case_offset=0``.  This adapter preserves those established
    positions; it does not redefine washout, age bins, or control selection.
    """
    _require_columns(tokens_df, {"global_idx", "subject_id", "age"}, "tokens_df")
    rows = tokens_df.set_index("global_idx", drop=False)
    risk_sets: list[RiskSet] = []
    for disease, cells in case_ctrl_lookup.items():
        for (sex, age_range), (case_indices, control_indices) in cells.items():
            controls = tuple(int(x) for x in control_indices)
            for case_index in case_indices:
                case_position = int(case_index) - case_offset
                if case_position not in rows.index:
                    continue
                if any(position not in rows.index for position in controls):
                    raise ValueError("case/control index is not present in tokens_df")
                case_row = rows.loc[case_position]
                control_rows = rows.loc[list(controls)]
                risk_sets.append(RiskSet(
                    case_subject_id=int(case_row.subject_id),
                    disease=disease,
                    case_time=float(case_row.age),
                    control_subject_ids=tuple(int(x) for x in control_rows.subject_id),
                    stratum=(sex, age_range),
                    case_score_position=case_position,
                    control_score_positions=controls,
                ))
    return risk_sets


def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
