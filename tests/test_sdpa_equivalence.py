"""
The fused attention path (F.scaled_dot_product_attention, need_weights=False, the default)
must give the same hidden states as the explicit softmax(QK^T)V path (need_weights=True,
used by return_attention=True), for Delphi and DelphiMultiStream, in eval mode.
Needs only tokenizer.yaml files (for vocab sizes); runs on CPU.
"""
import pytest
import torch

from data.dataset import DelphiBatch
from delphi.model import Delphi, DelphiConfig, DomainConfig, MaskedSelfAttention
from delphi.multi_stream_model import DelphiMultiStream, DelphiMultiStreamConfig
from utils.ckpt_utils import _REPO_DIR

TOKEN_PATH = _REPO_DIR / "data" / "transforms" / "tokens"
SCHEME = "[hla_alleles,sex]:bidirectional,all:causal(mask_ties=True)"


def _domains():
    return {
        "padding":     DomainConfig(path=None),
        "diseases":    DomainConfig(path=TOKEN_PATH / "diseases", predict=True),
        "hla_alleles": DomainConfig(path=TOKEN_PATH / "hla_alleles"),
        "sex":         DomainConfig(path=TOKEN_PATH / "sex", at_birth=True),
    }


def _delphi():
    cfg = DelphiConfig(n_layer=3, n_head=4, n_embd=32, domains=_domains(), block_size=32,
                       attention_scheme=SCHEME, seed=1)
    return Delphi(cfg).eval()


def _multistream():
    cfg = DelphiMultiStreamConfig(domains=_domains(), block_size=32, seed=1)
    return DelphiMultiStream.from_scheme_string(
        "MultiStream([hla_alleles,sex]:(h2d16l1),[diseases,sex]:(h2d16l2)):(h2d16l1)", SCHEME, cfg,
    ).eval()


def _batch(model, B=6, T=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = model.domain_to_int
    dom = torch.full((B, T), d["diseases"])
    dom[:, 0] = d["sex"]
    dom[:, 1:5] = d["hla_alleles"]
    ages = torch.sort(torch.randint(0, 20, (B, T), generator=g).float() * 365.0, dim=1).values
    ages[:, :5] = 0.0
    pad = torch.rand(B, T, generator=g) < 0.25
    pad[:, :5] = False
    ages[pad] = -10000.0
    dom[pad] = d["padding"]
    loc = torch.zeros(B, T, dtype=torch.long)
    loc[:, 0] = torch.randint(0, 2, (B,), generator=g)
    loc[:, 1:5] = torch.randint(0, 50, (B, 4), generator=g)
    loc[:, 5:] = torch.randint(2, 300, (B, T - 5), generator=g)
    loc[pad] = 0
    off = torch.zeros(max(model.domain_offsets) + 1, dtype=torch.long)
    for k, v in model.domain_offsets.items():
        off[k] = v
    return DelphiBatch(global_token_ids=loc + off[dom], domain_ids=dom, ages=ages,
                       subject_ids=torch.arange(B), continuous_data={}, continuous_positions={})


@pytest.mark.parametrize("build", [_delphi, _multistream], ids=["delphi", "multistream"])
def test_sdpa_matches_explicit_attention(build):
    model = build()
    batch = _batch(model)
    with torch.no_grad():
        logits_f, att_f, h_fused = model(batch, return_embeddings=True)
        logits_e, att_e, h_expl = model(batch, return_attention=True, return_embeddings=True)
    assert att_f is None and att_e is not None
    assert torch.isfinite(h_fused).all()
    real = batch.ages > -1.0                               # padding rows are not compared
    torch.testing.assert_close(h_fused[real], h_expl[real], atol=1e-5, rtol=1e-5)
    for k in logits_f:
        torch.testing.assert_close(logits_f[k][real], logits_e[k][real], atol=1e-4, rtol=1e-5)


def test_attention_module_int_and_bool_masks():
    cfg = DelphiConfig(n_layer=1, n_head=2, n_embd=8, domains=_domains(), dropout=0.0)
    attn = MaskedSelfAttention(cfg).eval()
    x = torch.randn(3, 5, 8)
    m = torch.tril(torch.ones(5, 5, dtype=torch.int))[None, None].expand(3, 2, 5, 5)
    with torch.no_grad():
        y_int, _ = attn(x, m)
        y_bool, _ = attn(x, m.bool())
        y_ref, att = attn(x, m, need_weights=True)
    torch.testing.assert_close(y_int, y_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y_bool, y_ref, atol=1e-6, rtol=1e-6)
    assert att.shape == (3, 2, 5, 5)
