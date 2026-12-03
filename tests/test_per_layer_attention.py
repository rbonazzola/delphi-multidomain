"""
Delphi.build_attn_mask must use layer i's attention scheme for layer i
(it used to build layer 0's mask and copy it to every layer).
Needs only tokenizer.yaml files (for vocab sizes); runs on CPU.
"""
import torch

from delphi.model import Delphi, DelphiConfig, DomainConfig
from utils.ckpt_utils import _REPO_DIR

TOKEN_PATH = _REPO_DIR / "data" / "transforms" / "tokens"

CAUSAL = "all:causal(mask_ties=True)"
BIDIR_HLA = "[hla_alleles,sex]:bidirectional,all:causal(mask_ties=True)"


def _model(scheme):
    domains = {
        "padding":     DomainConfig(path=None),
        "diseases":    DomainConfig(path=TOKEN_PATH / "diseases", predict=True),
        "hla_alleles": DomainConfig(path=TOKEN_PATH / "hla_alleles"),
        "sex":         DomainConfig(path=TOKEN_PATH / "sex", at_birth=True),
    }
    cfg = DelphiConfig(n_layer=3, n_head=2, n_embd=16, domains=domains, block_size=16,
                       attention_scheme=scheme, seed=0)
    return Delphi(cfg).eval()


class _Batch:
    """Only the fields build_attn_mask reads."""
    def __init__(self, model):
        d = model.domain_to_int
        #   padding, sex, hla x2 (age 0), disease x2 (same age), disease
        self.domain_ids = torch.tensor([[d["padding"], d["sex"], d["hla_alleles"], d["hla_alleles"],
                                         d["diseases"], d["diseases"], d["diseases"]]])
        self.global_token_ids = torch.tensor([[0, 3, 5, 6, 10, 11, 12]])
        self.ages = torch.tensor([[-10000.0, 0.0, 0.0, 0.0, 9000.0, 9000.0, 15000.0]])


def _expected(model, scheme, batch):
    builder = model.transformer.attn_mask_builder[0][0].__class__(
        scheme, model.domain_to_int, {}
    )
    return builder.build(batch.domain_ids, batch.global_token_ids, batch.ages)


def test_single_scheme_same_mask_every_layer():
    model = _model(BIDIR_HLA)
    batch = _Batch(model)
    mask = model.build_attn_mask(batch)                     # [n_layer, B, n_head, T, T]
    assert mask.shape == (3, 1, 2, 7, 7)
    exp = _expected(model, BIDIR_HLA, batch)
    for i in range(3):
        for h in range(2):
            assert torch.equal(mask[i, :, h], exp)


def test_per_layer_schemes_are_used():
    schemes = [BIDIR_HLA, CAUSAL, BIDIR_HLA]
    model = _model(schemes)
    batch = _Batch(model)
    mask = model.build_attn_mask(batch)
    assert mask.shape == (3, 1, 2, 7, 7)
    for i, s in enumerate(schemes):
        exp = _expected(model, s, batch)
        for h in range(2):
            assert torch.equal(mask[i, :, h], exp), f"layer {i} head {h}"
    # The two schemes really differ on this batch (HLA tokens at age 0 see each other only
    # when bidirectional), so the test would fail with the old layer-0-only behaviour.
    assert not torch.equal(mask[0], mask[1])


def test_forward_runs_with_per_layer_schemes():
    model = _model([BIDIR_HLA, CAUSAL, BIDIR_HLA])
    single = _model(BIDIR_HLA)
    single.load_state_dict(model.state_dict())
    from data.dataset import DelphiBatch
    b = _Batch(model)
    batch = DelphiBatch(global_token_ids=b.global_token_ids, domain_ids=b.domain_ids, ages=b.ages,
                        subject_ids=torch.tensor([1]), continuous_data={}, continuous_positions={})
    with torch.no_grad():
        _, _, h_multi = model(batch, return_embeddings=True)
        _, _, h_single = single(batch, return_embeddings=True)
    assert torch.isfinite(h_multi).all()
    assert not torch.allclose(h_multi, h_single)   # layer 1 is causal-only in `model`
