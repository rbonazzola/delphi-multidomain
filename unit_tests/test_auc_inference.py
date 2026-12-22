from auc.inference import paired_subject_bootstrap
from auc.risk_sets import RiskSet


def test_paired_bootstrap_uses_shared_subject_weights():
    risk_sets = [
        RiskSet(1, "D", 50, (2, 3)),
        RiskSet(4, "D", 50, (2, 3)),
        RiskSet(5, "D", 50, (6, 7)),
    ]
    score_a_values = {1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 1.0, 6: 0.0, 7: 0.0}
    score_b_values = {1: 1.0, 2: 0.0, 3: 0.0, 4: 1.0, 5: 1.0, 6: 0.0, 7: 0.0}

    def make_score(values):
        return lambda subject_id, disease, time: values[subject_id]

    result = paired_subject_bootstrap(
        risk_sets,
        make_score(score_a_values),
        make_score(score_b_values),
        n_bootstrap=200,
        seed=7,
    )
    assert result.estimate_a == 5 / 6
    assert result.estimate_b == 1.0
    assert result.delta > 0
    assert result.se_delta > 0
    assert result.covariance >= 0
    assert result.z > 0
