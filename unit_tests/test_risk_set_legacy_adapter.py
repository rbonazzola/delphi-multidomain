import pandas as pd

from auc.risk_sets import risk_sets_from_legacy_lookup


def test_legacy_lookup_becomes_one_risk_set_per_case():
    tokens = pd.DataFrame({
        "global_idx": [0, 1, 2, 3],
        "subject_id": [10, 10, 20, 20],
        "age": [40.0, 50.0, 40.0, 50.0],
    })
    lookup = {
        ("diseases", 7): {
            ("female", (50, 55)): ([1], [2]),
        }
    }
    result = risk_sets_from_legacy_lookup(tokens, lookup, case_offset=0)
    assert len(result) == 1
    assert result[0].case_subject_id == 10
    assert result[0].control_subject_ids == (20,)
    assert result[0].case_score_position == 1
    assert result[0].control_score_positions == (2,)
