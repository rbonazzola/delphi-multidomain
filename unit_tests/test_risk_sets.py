import pandas as pd
import pytest

from auc.risk_sets import RiskSetSpec, build_risk_sets


@pytest.fixture
def cohort():
    subjects = pd.DataFrame([
        {"subject_id": 1, "sex": "F", "age_band": 50, "observation_end": 80},
        {"subject_id": 2, "sex": "F", "age_band": 50, "observation_end": 80},
        {"subject_id": 3, "sex": "F", "age_band": 50, "observation_end": 70},
        {"subject_id": 4, "sex": "F", "age_band": 50, "observation_end": 40},
        {"subject_id": 5, "sex": "M", "age_band": 50, "observation_end": 80},
    ])
    events = pd.DataFrame([
        {"subject_id": 1, "disease": "D", "event_time": 50},
        {"subject_id": 3, "disease": "D", "event_time": 60},
    ])
    cases = events.iloc[[0]].assign(case_time=lambda x: x.event_time, sex="F", age_band=50)
    return cases, subjects, events


def test_never_none_preserves_historical_controls(cohort):
    cases, subjects, events = cohort
    spec = RiskSetSpec(stratum_keys=("sex", "age_band"), control_definition="never", censoring_policy="none")
    result = build_risk_sets(cases, subjects, events, spec)
    assert result[0].control_subject_ids == (2, 4)


def test_not_yet_observed_at_case_time_excludes_early_censoring(cohort):
    cases, subjects, events = cohort
    spec = RiskSetSpec(
        stratum_keys=("sex", "age_band"),
        control_definition="not_yet",
        censoring_policy="observed_at_case_time",
    )
    result = build_risk_sets(cases, subjects, events, spec)
    assert result[0].control_subject_ids == (2, 3)


def test_spec_rejects_sampled_without_count():
    with pytest.raises(ValueError, match="n_controls"):
        RiskSetSpec(matching_method="sampled")
