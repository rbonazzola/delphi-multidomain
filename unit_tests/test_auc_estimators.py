from auc.estimators import estimate_matched_auc
from auc.risk_sets import RiskSet


def test_matched_auc_weights_cases_not_pairs():
    risk_sets = [
        RiskSet(1, "D", 50, (2,)),
        RiskSet(3, "D", 50, (4, 5, 6)),
    ]
    scores = {1: 1.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 1.0, 6: 1.0}
    result = estimate_matched_auc(
        risk_sets,
        lambda subject_id, disease, time: scores[subject_id],
    )

    # First case wins all controls (1.0); second wins none (0.0). The result
    # is the mean of cases, not (1 + 0 + 0 + 0) / 4.
    assert result.case_contributions == (1.0, 0.0)
    assert result.estimate == 0.5
    assert result.n_cases == 2
    assert result.n_pairs == 4


def test_matched_auc_counts_ties_as_half():
    risk_set = RiskSet(1, "D", 50, (2, 3))
    result = estimate_matched_auc(
        [risk_set],
        lambda subject_id, disease, time: {1: 1.0, 2: 1.0, 3: 0.0}[subject_id],
    )
    assert result.estimate == 0.75
