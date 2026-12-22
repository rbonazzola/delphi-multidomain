import pytest

from auc.aucs import case_control_lookup
from auc.risk_sets import RiskSetSpec


def test_legacy_auc_path_rejects_new_semantics_until_wired():
    spec = RiskSetSpec(control_definition="not_yet", censoring_policy="observed_at_case_time")
    with pytest.raises(NotImplementedError, match="per-case risk-set path"):
        case_control_lookup(None, [], risk_set_spec=spec)
