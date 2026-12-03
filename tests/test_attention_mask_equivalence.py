"""
AttentionMaskBuilder.build (elementwise) must give exactly the mask of build_reference
(the previous implementation with boolean indexing and nonzero), on random batches with
padding, age ties, groups and several scheme forms. CPU only, no data files needed.
"""
import pytest
import torch

from delphi.model import AttentionMaskBuilder

DOMAIN2ID = {"diseases": 0, "sex": 1, "hla_a": 2, "hla_b": 3, "lifestyle": 4, "padding": 5, "no_event": 6}
GROUPS = {"hla_alleles": [2, 3], "core": [0, 1, 4]}
PADDING_AGE = -10000.0

SCHEMES = [
    "all:causal(mask_ties=True)",
    "all:causal",
    "all:bidirectional",
    "[hla_alleles,sex]:bidirectional,all:causal(mask_ties=True)",
    "[hla_a,sex]:bidirectional,[sex,diseases,lifestyle,hla_a,hla_b,padding]:causal(mask_ties=True)",
    "core:causal,hla_alleles:bidirectional",
    "diseases:causal(mask_ties=True)",          # rows of other domains need the fallback
]


def _random_batch(B, T, gen):
    domains = torch.randint(0, 7, (B, T), generator=gen)
    # Ages on a coarse grid, so that ties are frequent; some tokens at age 0.
    ages = torch.randint(0, 6, (B, T), generator=gen).float() * 365.0
    pad = torch.rand(B, T, generator=gen) < 0.3
    ages[pad] = PADDING_AGE
    domains[pad] = DOMAIN2ID["padding"]
    ages[0] = PADDING_AGE                       # one row all padding
    domains[0] = DOMAIN2ID["padding"]
    tokens = torch.randint(0, 100, (B, T), generator=gen)
    return domains, tokens, ages


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("B,T", [(1, 1), (3, 7), (16, 40)])
def test_build_equals_reference(scheme, B, T):
    builder = AttentionMaskBuilder(scheme, DOMAIN2ID, GROUPS)
    gen = torch.Generator().manual_seed(B * 1000 + T)
    for _ in range(5):
        domains, tokens, ages = _random_batch(B, T, gen)
        new = builder.build(domains, tokens, ages)
        ref = builder.build_reference(domains, tokens, ages)
        assert new.dtype == ref.dtype
        assert torch.equal(new, ref)


def test_unknown_domain_raises_in_build_not_init():
    builder = AttentionMaskBuilder("[nope,sex]:bidirectional", DOMAIN2ID)   # no error here
    domains, tokens, ages = _random_batch(2, 5, torch.Generator().manual_seed(0))
    with pytest.raises(KeyError):
        builder.build(domains, tokens, ages)


def test_lut_not_in_state_dict():
    builder = AttentionMaskBuilder(SCHEMES[3], DOMAIN2ID, GROUPS)
    assert "rule_lut" not in builder.state_dict()
