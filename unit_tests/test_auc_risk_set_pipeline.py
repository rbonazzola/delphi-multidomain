import pandas as pd
import torch

from auc.estimators import estimate_matched_auc_at_positions
from auc.risk_sets import risk_sets_from_legacy_lookup
from auc.scores import ForwardScoreProvider


class FakeEmbedding:
    def _get_domain_weight(self, domain):
        return torch.tensor([[1.0, 0.0]] * 8)


class FakeModel:
    embed = FakeEmbedding()


def test_legacy_positions_to_matched_auc_pipeline():
    tokens = pd.DataFrame({
        "global_idx": [0, 1, 2],
        "subject_id": [10, 10, 20],
        "age": [40.0, 50.0, 50.0],
    })
    lookup = {
        ("diseases", 7): {
            ("female", (50, 55)): ([1], [2]),
        }
    }
    risk_sets = risk_sets_from_legacy_lookup(tokens, lookup, case_offset=1)
    embeddings = torch.tensor([[[2.0, 0.0], [0.0, 0.0], [1.0, 0.0]]])
    provider = ForwardScoreProvider(FakeModel(), embeddings, block_size=3)

    result = estimate_matched_auc_at_positions(
        risk_sets,
        lambda position, disease: provider.score_at(position, disease[0], disease[1]),
    )
    assert result.estimate == 1.0
    assert result.n_cases == 1
    assert result.n_pairs == 1
