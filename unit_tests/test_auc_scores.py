import torch

from auc.scores import ForwardScoreProvider


class FakeEmbedding:
    def _get_domain_weight(self, domain):
        return torch.tensor([[1.0, 0.0], [0.0, 1.0]])


class FakeModel:
    embed = FakeEmbedding()


def test_forward_score_provider_uses_flat_positions():
    embeddings = torch.tensor([
        [[1.0, 2.0], [3.0, 4.0]],
        [[5.0, 6.0], [7.0, 8.0]],
    ])
    provider = ForwardScoreProvider(FakeModel(), embeddings, block_size=2)
    assert provider.scores_at([0, 3], "diseases", [0, 1]).tolist() == [[1.0, 2.0], [7.0, 8.0]]
