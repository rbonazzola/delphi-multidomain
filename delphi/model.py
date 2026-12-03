"""
Delphi model v2.

Key changes vs. the original model.py:
- forward() receives a DelphiBatch (produced by the DataLoader/CollateFn)
- Uses the new MultiDomainEmbedding with global embedding table
- All preprocessing (no-event tokens, truncation, padding, sorting,
  global ID computation) has been moved to the DataLoader collate.
- AgeSampler and all prepare_input logic removed from the model.

Components kept unchanged:
- AttentionMaskBuilder
- AgeEncoding
- Block, MaskedSelfAttention, MLP, LayerNorm
- DelphiConfig, DomainConfig
- Loss functions
"""

from __future__ import annotations

import os, sys
import math
import inspect
import logging
from pathlib import Path
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from typing import Optional, List, Tuple, Dict, Union, Mapping

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from easydict import EasyDict

from delphi.embedding import MultiDomainEmbedding

logger = logging.getLogger(__name__)

DAYS_PER_YEAR = 365.25
_DAYS_PER_MONTH = 365.25 / 12


def parse_duration(s) -> float:
    """Parse a duration string to days.

    Accepted formats: ``-20y`` (years), ``6m`` (months), ``1000d`` (days).
    A unit suffix is always required. Numeric values (int/float) are returned
    as-is (assumed to already be in days).

    Examples::
        parse_duration("-20y")  →  -7305.0
        parse_duration("6m")    →   182.625
        parse_duration("365d")  →   365.0
    """
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    _units = {"d": 1.0, "m": _DAYS_PER_MONTH, "y": DAYS_PER_YEAR}
    if not s or s[-1] not in _units:
        raise ValueError(
            f"Duration {s!r} requires a unit suffix: d (days), m (months), y (years). "
            f"Examples: '-20y', '6m', '1000d'."
        )
    return float(s[:-1]) * _units[s[-1]]


# ═══════════════════════════════════════════════════════════════════════════════
#  Config
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class DomainConfig:
    projector:  str           = "embed"
    n_layers:   Optional[int] = None
    n_hidden:   Optional[int] = None
    input_size: Optional[int] = None
    projector_rank: Optional[int] = None  # bottleneck dim for a low-rank LinearProjector; None = full rank
    pretrained_path: Optional[str] = None
    freeze: bool = False
    path: Optional[str] = None
    predict: bool = False
    age_jitter: bool = False
    age_jitter_min: float = -20 * 365.25   # days
    age_jitter_max: float =  40 * 365.25   # days
    type: str = "categorical"
    at_birth: bool = False
    n_latent_tokens: Optional[int] = None
    subdomain: Optional[Union[str, List[str]]] = None  # filter tokens by metadata (e.g. "hla_a"), or a list of values (union)
    subdomain_column: str = "locus"        # metadata column used for subdomain filtering
    token_value_column: Optional[str] = None  # collapse tokens by this metadata column (e.g. "allele_1field")
    parent: Optional[str] = None          # inherit config from this domain (resolved at load time)
    abstract: bool = False                 # template-only domain; excluded from the active config
    group: Optional[str] = None            # alias for attention mask (e.g. "hla_alleles")
    dropout_mode: Optional[str] = None    # "token" | "block" | "block_and_token"
    dropout_rate: float = 0.0             # block-drop probability (or token-drop probability for mode="token")
    token_dropout_rate: float = 0.0       # token-drop probability for mode="block_and_token" (applied to non-blocked subjects)
    no_repeat: bool = False               # mask already-seen tokens from logits (for domains where only first occurrence is recorded)

    def __post_init__(self):
        if self.at_birth and self.age_jitter:
            raise ValueError(
                "DomainConfig: at_birth and age_jitter are mutually exclusive — set only one."
            )
        object.__setattr__(self, '_initialized', True)

    _DURATION_FIELDS = frozenset({"age_jitter_min", "age_jitter_max"})

    def __setattr__(self, name, value):
        if name in DomainConfig._DURATION_FIELDS and isinstance(value, str):
            value = parse_duration(value)
        if getattr(self, '_initialized', False):
            if name == 'at_birth' and value:
                object.__setattr__(self, 'age_jitter', False)
            elif name == 'age_jitter' and value:
                object.__setattr__(self, 'at_birth', False)
        object.__setattr__(self, name, value)

    def set_age_jitter(self, value: bool, min: Optional[float] = None, max: Optional[float] = None):
        self.age_jitter = value
        if min is not None:
            self.age_jitter_min = min
        if max is not None:
            self.age_jitter_max = max
        return self

    def set_freeze(self, freeze: bool):
        self.freeze = freeze
        return self

    def unfreeze(self):
        self.set_freeze(freeze=False)

    def set_predict(self, predict: bool):
        self.predict = predict
        return self


@dataclass
class DelphiConfig:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 120
    domains: dict[str, DomainConfig] = field(default_factory=dict)
    attention_scheme: Union[str, List] = "all:causal(mask_ties=True)"
    dropout: float = 0.1
    resid_pdrop: float = 0.1
    embd_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    token_dropout: float = 0.1
    bias: bool = True
    block_size: int = 64
    no_event_token_rate: float = 5
    no_event_token_insertion_mode: str = "random"
    seed: int = 42

    def items(self):
        return asdict(self).items()

    def set_dropout(self, dropout: float):
        self.dropout = dropout
        self.resid_pdrop = dropout
        self.embd_pdrop = dropout
        self.attn_pdrop = dropout
        return self

    def set_token_dropout(self, token_dropout: float):
        self.token_dropout = token_dropout
        return self

    def set_block_size(self, block_size: int):
        self.block_size = block_size
        return self

    def set_attention_scheme(self, attention_scheme: Union[str, List]):
        self.attention_scheme = attention_scheme
        return self

    def add_domain(self, domain_name: str, embed_config: DomainConfig):
        self.domains[domain_name] = embed_config
        return self

    def remove_domain(self, domain_name: str):
        if domain_name in self.domains:
            del self.domains[domain_name]
        return self


# ═══════════════════════════════════════════════════════════════════════════════
#  Attention Mask Builder  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

class AttentionMaskBuilder(nn.Module):

    def __init__(self, scheme_str: str, domain2id: dict, group_to_ints: Dict[str, List[int]] = None):
        super().__init__()
        self.scheme = AttentionMaskBuilder._parse_scheme(scheme_str)
        self.domain2id = domain2id
        self.group_to_ints = group_to_ints or {}

        # One lookup table per rule: rule_lut[k][domain_id] = True if the domain is in rule k.
        # Non-persistent buffer: follows .to(device), not in state_dict (old checkpoints load as before).
        # An unknown domain name raises KeyError in build(), as before, not here.
        n_ids = max(list(domain2id.values()) + [i for ids in self.group_to_ints.values() for i in ids]) + 1
        self._rules = []            # [(type, mask_ties)], same order as rule_lut rows
        self._unknown = None        # first unknown domain name, raised in build()
        luts = []
        for dom_names, cfg in self.scheme.items():
            lut = torch.zeros(n_ids, dtype=torch.bool)
            if dom_names == ("all",):
                lut[list(domain2id.values())] = True
            else:
                for d in dom_names:
                    if d in self.group_to_ints:
                        lut[self.group_to_ints[d]] = True
                    elif d in domain2id:
                        lut[domain2id[d]] = True
                    elif self._unknown is None:
                        self._unknown = d
            luts.append(lut)
            self._rules.append((cfg["type"], cfg.get("mask_ties", False)))
        self.register_buffer("rule_lut", torch.stack(luts), persistent=False)   # [n_rules, n_ids]

    @staticmethod
    def _split_top_level(s: str, sep: str = ","):
        parts, buf, depth_brack, depth_paren = [], "", 0, 0
        for ch in s:
            if ch == "[":   depth_brack += 1
            elif ch == "]": depth_brack -= 1
            elif ch == "(": depth_paren += 1
            elif ch == ")": depth_paren -= 1
            if ch == sep and depth_brack == 0 and depth_paren == 0:
                parts.append(buf.strip())
                buf = ""
            else:
                buf += ch
        if buf.strip():
            parts.append(buf.strip())
        return parts

    @staticmethod
    def _parse_scheme(scheme_str: str) -> Dict[Tuple[str, ...], Dict[str, bool | str]]:
        scheme = {}
        parts = AttentionMaskBuilder._split_top_level(scheme_str)
        for part in parts:
            if ":" not in part:
                raise ValueError(f"Invalid rule fragment: {part}")
            domain_part, rule_part = part.split(":", 1)
            domain_part, rule_part = domain_part.strip(), rule_part.strip()
            if domain_part.startswith("[") and domain_part.endswith("]"):
                domains = [d.strip() for d in domain_part[1:-1].split(",")]
            else:
                domains = [domain_part]
            if rule_part.startswith("causal"):
                rule_type = "causal"
                mask_ties = "mask_ties=True" in rule_part
            elif rule_part.startswith("bidirectional"):
                rule_type = "bidirectional"
                mask_ties = False
            else:
                raise ValueError(f"Unknown rule type: {rule_part}")
            scheme[tuple(domains)] = {"type": rule_type, "mask_ties": mask_ties}
        return scheme

    def build(self, domains: torch.Tensor, local_token_ids: torch.Tensor, ages: torch.Tensor):
        """[B, T, T] int mask, 1 = row token can attend to column token.

        Elementwise only (no boolean indexing or nonzero): no host-device sync, and no
        data-dependent shapes, so torch.compile does not recompile on every batch.
        Gives the same mask as build_reference.
        """
        if self._unknown is not None:
            raise KeyError(self._unknown)
        B, L = ages.shape
        lut = self.rule_lut if self.rule_lut.device == domains.device else self.rule_lut.to(domains.device)
        age_row = ages.unsqueeze(2)
        age_col = ages.unsqueeze(1)

        mask = torch.zeros(B, L, L, dtype=torch.bool, device=ages.device)
        for k, (rule_type, mask_ties) in enumerate(self._rules):
            dom_mask  = lut[k][domains]                                   # [B, T]
            pair_mask = dom_mask.unsqueeze(2) & dom_mask.unsqueeze(1)     # [B, T, T]
            if rule_type == "bidirectional":
                mask |= pair_mask
            elif rule_type == "causal":
                mask |= pair_mask & ((age_row > age_col) if mask_ties else (age_row >= age_col))
            else:
                raise ValueError(f"Unknown attention type: {rule_type}")

        # Padding (age < 0) neither attends nor is attended to.
        is_padding = ages < 0.0
        mask &= ~(is_padding.unsqueeze(2) | is_padding.unsqueeze(1))

        # Fallback self-attention to avoid NaNs in rows with no target.
        needs_fallback = ~mask.any(dim=-1)                                # [B, T]
        eye = torch.eye(L, dtype=torch.bool, device=ages.device)
        mask |= needs_fallback.unsqueeze(2) & eye

        return mask.int()

    def build_reference(self, domains: torch.Tensor, local_token_ids: torch.Tensor, ages: torch.Tensor):
        """Previous implementation of build (boolean indexing, nonzero). Kept for tests."""
        B, L = ages.shape
        dd = {'device': ages.device}
        mask = torch.zeros(B, L, L, **dd)
        age_row = ages.unsqueeze(2)
        age_col = ages.unsqueeze(1)

        all_domain_ids = torch.tensor(list(self.domain2id.values()), **dd)

        for dom_names, cfg in self.scheme.items():
            # Resolve "all" to every domain
            if dom_names == ("all",):
                dom_ids = all_domain_ids
            else:
                ids = []
                for d in dom_names:
                    if d in self.group_to_ints:
                        ids.extend(self.group_to_ints[d])
                    else:
                        ids.append(self.domain2id[d])
                dom_ids = torch.tensor(ids, **dd)
            dom_mask = torch.isin(domains, dom_ids)
            pair_mask = dom_mask.unsqueeze(2) & dom_mask.unsqueeze(1)

            if cfg["type"] == "bidirectional":
                mask[pair_mask] = 1
            elif cfg["type"] == "causal":
                if cfg.get("mask_ties", False):
                    causal = age_row > age_col
                else:
                    causal = age_row >= age_col
                final = pair_mask & causal
                mask[final] = 1
            else:
                raise ValueError(f"Unknown attention type: {cfg['type']}")

        mask = mask.bool()
        # Padding tokens have age == PADDING_AGE (-10000); no_event tokens are a
        # distinct domain but carry real positive ages, so age-based detection
        # (rather than checking domain/local_token_ids) is what excludes only
        # true padding filler here, leaving no_event tokens attendable.
        is_padding = ages < 0.0
        mask &= ~(is_padding.unsqueeze(2) | is_padding.unsqueeze(1))
        mask = mask.int()

        # Fallback self-attention to avoid NaNs
        row_has_any = mask.any(dim=-1)
        needs_fallback = ~row_has_any
        b_idx, i_idx = needs_fallback.nonzero(as_tuple=True)
        mask[b_idx, i_idx, i_idx] = 1

        return mask

    def forward(self, domains, local_token_ids, ages):
        return self.build(domains, local_token_ids, ages)


# ═══════════════════════════════════════════════════════════════════════════════
#  Age Encoding  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

class AgeEncoding(nn.Module):

    def __init__(self, n_embd: int, norm_factor: float = 365.25, max_wavelen: float = 10000.0):
        super().__init__()
        div_term = torch.exp(
            torch.arange(0, n_embd, 2) * (-math.log(max_wavelen) / n_embd)
        )
        self.register_buffer("div_term", div_term)
        self.n_embd = n_embd
        self.linear = nn.Linear(n_embd, n_embd, bias=False)
        self.norm_factor = norm_factor

    def forward(self, age: torch.Tensor):
        age = age.float() / self.norm_factor
        if age.ndim == 0:
            age = age.view(1, 1)
        elif age.ndim == 1:
            age = age.unsqueeze(1)

        seq_len, batch_size = age.shape
        age_expanded = age.unsqueeze(-1)
        div_term = self.div_term.view(1, 1, -1)
        sin_part = torch.sin(age_expanded * div_term)
        cos_part = torch.cos(age_expanded * div_term)
        y = torch.zeros(seq_len, batch_size, self.n_embd, device=age.device)
        y[..., 0::2] = sin_part
        y[..., 1::2] = cos_part
        if batch_size == 1:
            y = y.squeeze(1)
        return self.linear(y)


# ═══════════════════════════════════════════════════════════════════════════════
#  Transformer components  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════

class LayerNorm(nn.Module):
    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class MaskedSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0, f"{config.n_embd} is not divisible by {config.n_head}"
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x, attn_mask=None, need_weights: bool = False):
        """attn_mask: [B, n_head or 1, T, T], nonzero/True = can attend.

        need_weights=False: fused F.scaled_dot_product_attention; returns (y, None).
        need_weights=True: explicit softmax(QK^T)V; returns (y, att) with att [B, n_head, T, T].
        Both need at least one allowed key per row (the mask builders add a self-attention
        fallback); a row with none gives NaN either way.
        """
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if not need_weights:
            if attn_mask is not None:
                if attn_mask.dtype != torch.bool:
                    attn_mask = attn_mask != 0
                if attn_mask.size(1) > 1 and attn_mask.stride(1) == 0:
                    attn_mask = attn_mask[:, :1]          # same mask for all heads: broadcast
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
            )
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = self.resid_dropout(self.c_proj(y))
            return y, None

        hs = k.size(-1)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))
        if attn_mask is not None:
            att = att.masked_fill(attn_mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, att


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = MaskedSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x, attn_mask, need_weights: bool = False):
        y, att = self.attn(self.ln_1(x), attn_mask, need_weights=need_weights)
        x = x + y
        x = x + self.mlp(self.ln_2(x))
        return x, att


# ═══════════════════════════════════════════════════════════════════════════════
#  Weight initialization
# ═══════════════════════════════════════════════════════════════════════════════

def initialize_weights(model: nn.Module, config: DelphiConfig):
    def _init_weights(module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    model.apply(_init_weights)
    for pn, p in model.named_parameters():
        if pn.endswith("c_proj.weight"):
            torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))


# ═══════════════════════════════════════════════════════════════════════════════
#  Delphi
# ═══════════════════════════════════════════════════════════════════════════════

class Delphi(nn.Module):

    def __init__(self, config: DelphiConfig):
        super().__init__()

        self.config = config
        self._attention_schemes = self._adapt_attention_scheme(config.attention_scheme)

        # Derive shared metadata from config.domains
        self.domain_to_int = self._build_domain_to_int(list(config.domains.keys()))
        self.int_to_domain = {v: k for k, v in self.domain_to_int.items()}
        self.domain_offsets, global_vocab_size = self._build_domain_offsets(
            self.domain_to_int, config.domains
        )
        self.global_vocab_size = global_vocab_size

        self._build_model(config)
        self.set_block_size(config.block_size)

        torch.manual_seed(config.seed)
        initialize_weights(self, config=config)

        # Re-zero placeholder rows after init (init overwrote them)
        self.embed._zero_placeholder_rows()

    # ── Domain metadata (static, reusable by dataset/collate) ─────────────

    @staticmethod
    def _build_domain_to_int(domain_names: List[str]) -> Dict[str, int]:
        """Stable mapping: all domains except padding/no_event first, then those two last.

        padding and no_event are reserved pseudo-domains, always present
        regardless of what's in config.domains: padding (id N-2) is the pure
        filler token for unused sequence slots, never predictable. no_event
        (id N-1) is the "an interval passed with no event" token inserted by
        AgeSampler at collate time -- it is a distinct domain, so it can be
        independently marked `predict: true` in the domain config YAML
        without also making the literal padding filler predictable.
        """
        reserved = ("padding", "no_event")
        ordered = [d for d in domain_names if d not in reserved] + list(reserved)
        return {name: i for i, name in enumerate(ordered)}

    @staticmethod
    def _resolve_vocab_size(cfg) -> int:
        """Get vocab size from input_size, pretrained .pt shape, or tokenizer.yaml."""
        if cfg.input_size is not None:
            return cfg.input_size
        if cfg.projector == "pretrained" and cfg.pretrained_path is not None:
            return torch.load(cfg.pretrained_path, weights_only=True).shape[0]
        tokenizer_path = Path(cfg.path) / "tokenizer.yaml"
        with open(tokenizer_path, "r") as f:
            return len(yaml.safe_load(f))

    @staticmethod
    def _build_domain_offsets(
        domain_to_int: Dict[str, int],
        domain_cfg: Dict[str, "DomainConfig"],
    ) -> tuple[Dict[int, int], int]:
        """Compute global embedding offsets. Returns (offsets, global_vocab_size)."""
        offsets = {}
        running = 0
        for dname in domain_to_int:
            d_int = domain_to_int[dname]
            cfg = domain_cfg.get(dname)

            if dname in ("padding", "no_event"):
                offsets[d_int] = running
                running += 1  # single slot each
            elif cfg is None:
                offsets[d_int] = running
            elif cfg.type == "categorical" and cfg.projector in ("embed", "Embed", "pretrained"):
                offsets[d_int] = running
                running += Delphi._resolve_vocab_size(cfg)
            else:
                # projected domain: placeholder slots
                offsets[d_int] = running
                n_slots = getattr(cfg, "n_latent_tokens", 1) or 1
                running += n_slots

        return offsets, running

    # ── Model construction ────────────────────────────────────────────────

    def _adapt_attention_scheme(self, attention_scheme):
        if isinstance(attention_scheme, str):
            attention_scheme = [attention_scheme]
        if len(attention_scheme) == 1:
            attention_scheme = self.config.n_layer * attention_scheme
        if any("at_birth" in s for s in attention_scheme):
            at_birth_names = [name for name, cfg in self.config.domains.items() if cfg.at_birth]
            if len(at_birth_names) == 1:
                at_birth = at_birth_names[0]
            else:
                at_birth = "[" + ",".join(at_birth_names) + "]"
            attention_scheme = [s.replace("at_birth", at_birth) for s in attention_scheme]
        return attention_scheme

    def _build_model(self, config):

        self.embed = MultiDomainEmbedding(
            config=config,
            domain_offsets=self.domain_offsets,
            global_vocab_size=self.global_vocab_size,
            domain_to_int=self.domain_to_int,
        )

        group_to_ints: Dict[str, List[int]] = {}
        for dname, dcfg in config.domains.items():
            alias = dcfg.group or dcfg.parent
            if alias:
                group_to_ints.setdefault(alias, []).append(self.domain_to_int[dname])

        self.transformer = nn.ModuleDict(dict(
            age_embedding=AgeEncoding(n_embd=config.n_embd),
            drop=nn.Dropout(config.dropout),
            attn_mask_builder=nn.ModuleList([
                nn.ModuleList([
                    AttentionMaskBuilder(self._attention_schemes[i], self.domain_to_int, group_to_ints)
                    for i in range(config.n_layer)
                ]) for j in range(config.n_head)
            ]),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=LayerNorm(config.n_embd, bias=config.bias),
        ))

    # ── Properties ────────────────────────────────────────────────────────

    def set_block_size(self, block_size):
        self.block_size = block_size

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def domain_cfg(self):
        return self.config.domains

    @property
    def domains(self):
        return list(self.config.domains.keys())

    @property
    def categorical_domains(self):
        return [k for k, v in self.config.domains.items() if v.type == "categorical"]

    @property
    def continuous_domains(self):
        return [k for k, v in self.config.domains.items() if v.type == "continuous"]

    @property
    def predicted_domains(self):
        return self.embed.predicted_domains

    # ── Attention mask ────────────────────────────────────────────────────

    def build_attn_mask(self, batch):
        """
        Build attention mask from a DelphiBatch.
        Returns [n_layer, B, n_head, T, T] bool (True = can attend).

        Layer i uses self._attention_schemes[i]. Each distinct scheme is built once
        (attn_mask_builder[0][i]; all heads share it). With one scheme for all layers,
        the result is an expanded view of a single [B, T, T] mask.
        """
        n_layer, n_head = self.config.n_layer, self.config.n_head
        builders = self.transformer.attn_mask_builder[0]
        masks: Dict[str, torch.Tensor] = {}
        for i, scheme in enumerate(self._attention_schemes):
            if scheme not in masks:
                masks[scheme] = builders[i].build(
                    batch.domain_ids, batch.global_token_ids, batch.ages
                )
        if len(masks) == 1:
            single_mask = next(iter(masks.values())).bool()          # [B, T, T]
            return (
                single_mask
                .unsqueeze(1).unsqueeze(1)
                .expand(-1, n_layer, n_head, -1, -1)
                .permute(1, 0, 2, 3, 4)
            )
        per_layer = torch.stack([masks[s] for s in self._attention_schemes]).bool()   # [n_layer, B, T, T]
        return per_layer.unsqueeze(2).expand(-1, -1, n_head, -1, -1)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(
        self,
        batch,
        return_attention: bool = False,
        return_embeddings: bool = False,
    ):
        """
        Parameters
        ----------
        batch : DelphiBatch
            Pre-processed batch from the DataLoader.
        return_attention : bool
            If True, return stacked attention matrices.
        return_embeddings : bool
            If True, return hidden states before logit projection.

        Returns
        -------
        logits : dict[str, Tensor]
            {domain_name: [B, T, vocab_size]} for predicted domains.
        attention : Tensor or None
            [n_layer, B, n_head, T, T] if requested.
        embeddings : Tensor or None
            [B, T, n_embd] if requested.
        """
        # 1. Embed all tokens
        emb = self.embed(batch)                          # [B, T, n_embd]

        # 2. Add age encoding
        #    AgeEncoding expects (T, B) or (T,), but batch.ages is [B, T]
        #    Transpose, encode, transpose back.
        age_emb = self.transformer.age_embedding(
            batch.ages.T                                  # [T, B]
        )                                                 # [T, B, n_embd] or [T, n_embd]
        if age_emb.ndim == 2:
            age_emb = age_emb.unsqueeze(1)                # [T, 1, n_embd]
        age_emb = age_emb.transpose(0, 1)                 # [B, T, n_embd]

        emb = emb + age_emb
        emb = self.transformer.drop(emb)

        # 3. Build attention mask
        attn_mask = self.build_attn_mask(batch)           # [n_layer, B, n_head, T, T]

        # 4. Transformer blocks
        h = emb
        att_list = []
        for i, block in enumerate(self.transformer.h):
            h, att = block(h, attn_mask=attn_mask[i], need_weights=return_attention)
            att_list.append(att)

        h = self.transformer.ln_f(h)                      # [B, T, n_embd]

        # 5. Logits (tied weights, predicted domains only)
        logits = self.embed.to_logits(h)

        # 6. Build return tuple
        attention = torch.stack(att_list) if return_attention else None

        if return_embeddings:
            return logits, attention, h
        else:
            return logits, attention

    # ── Loss functions ────────────────────────────────────────────────────

    def cross_entropy_loss(self, logits, targets, agg=None, token_weights=None):
        import pandas as pd
        n_classes = logits.size(-1)
        if agg == "per_token":
            log_softmax = F.log_softmax(logits.view(-1, n_classes), dim=-1)
            loss_ce_per_token = log_softmax[torch.arange(log_softmax.size(0)), targets.view(-1)]
            return loss_ce_per_token
        elif agg == "per_disease":
            # Returns a pd.Series indexed by token_id with mean log-probability per token.
            # Negative log-prob = CE loss; more negative = harder to predict.
            # Uses scatter_add on GPU to avoid a pandas groupby round-trip.
            flat_targets = targets.view(-1)
            log_softmax = F.log_softmax(logits.view(-1, n_classes), dim=-1)
            log_p = log_softmax[torch.arange(flat_targets.size(0), device=logits.device), flat_targets]

            unique_ids, inverse, counts = torch.unique(
                flat_targets, return_inverse=True, return_counts=True
            )
            sum_log_p = torch.zeros(unique_ids.size(0), dtype=log_p.dtype, device=logits.device)
            sum_log_p.scatter_add_(0, inverse, log_p)
            mean_log_p = sum_log_p / counts.float()

            result = pd.Series(
                mean_log_p.detach().cpu().numpy(),
                index=unique_ids.cpu().numpy(),
                name="log_p",
            )
            result.index.name = "token_id"
            return result
        elif agg is None:
            w = token_weights.to(dtype=logits.dtype, device=logits.device) if token_weights is not None else None
            loss_ce = F.cross_entropy(
                logits.reshape(-1, n_classes),
                targets.reshape(-1),
                ignore_index=-1,
                weight=w,
            )
        else:
            raise ValueError(f"agg should be in [None, 'per_token', 'per_disease']")
        return loss_ce

    def time_to_event_loss(self, logits, time_to_next, t_min, agg=None, pos_weights=None):
        lse = torch.logsumexp(logits, -1)
        lse = -torch.log(torch.exp(-lse) + t_min)
        dt = torch.clamp(time_to_next, min=1.0)
        log_dt = -torch.log(dt + t_min).view(-1)
        loss_dt = -(lse.reshape(-1) - torch.exp(lse.reshape(-1) - log_dt.reshape(-1)))

        if agg is None:
            pass
        elif agg == "mean":
            if pos_weights is not None:
                w = pos_weights.to(dtype=loss_dt.dtype, device=loss_dt.device)
                loss_dt = (loss_dt * w).sum() / w.sum()
            else:
                loss_dt = loss_dt.mean()
        elif agg == "sum":
            loss_dt = loss_dt.sum()
        else:
            raise NotImplementedError
        return loss_dt

    # ── Inference convenience ─────────────────────────────────────────────

    def run_inference(self, dataloader, block_size=None, return_token_df=False):
        """
        Run inference over an entire dataloader.
        The dataloader should use DelphiCollateFn.
        """
        if return_token_df:
            raise NotImplementedError

        if block_size is not None:
            logger.warning(f"Temporarily changing block_size from {self.block_size} to {block_size}")
            old_block_size = self.block_size
            self.set_block_size(block_size)

        all_logits = []
        for batch in dataloader:
            batch = batch.to(self.device)
            with torch.no_grad():
                logits_dict, _ = self(batch)

            logits_all_domains = []
            for dom in self.predicted_domains:
                assert dom in logits_dict
                logits_all_domains.append(logits_dict[dom])
            logits_all_domains = torch.cat(logits_all_domains, dim=-1)
            all_logits.append(logits_all_domains)

        logits = torch.cat(all_logits, dim=0)

        if block_size is not None:
            self.set_block_size(old_block_size)

        return logits

    @torch.no_grad()
    def generate(
        self,
        batch: "DelphiBatch",
        max_new_tokens: int = 100,
        max_age: float = 85 * 365.25,
        termination_domain: Optional[str] = "death",
        apply_no_repeat: bool = True,
    ) -> "DelphiBatch":
        """
        Autoregressively extend `batch` with sampled future events.

        Matches the competing-exponential-risks process implied by
        `time_to_event_loss`: at each step, every class across all
        predicted domains gets an independent candidate time-to-event
        sampled from Exponential(rate=exp(logit)) via inverse-CDF
        (t = -exp(-logit) * log(U)); the minimum-time class wins and
        becomes the next real event, at age + t.

        Only predicted domains are grown -- `at_birth` conditioning
        domains (sex, genetic_pcs, ...) are taken from `batch` as-is and
        never regenerated, since they're not part of the sampled softmax
        unless explicitly marked `predict: true`. A row stops advancing
        once it samples a token from `termination_domain` (e.g. "death")
        or its next sampled age would exceed `max_age`; positions from
        that point on are set back to padding, matching the dataset's own
        convention (domain=padding, token=0, age=-10000).

        The full growing sequence is used as context at every step (no
        block_size cropping), since cropping to the last N positions
        could silently drop at_birth conditioning tokens near the start
        of the sequence. Keep `max_new_tokens` reasonable accordingly.
        """
        from data.dataset import DelphiBatch

        device = self.device
        batch = batch.to(device)

        global_token_ids = batch.global_token_ids.clone()
        domain_ids = batch.domain_ids.clone()
        ages = batch.ages.clone()
        B = batch.batch_size

        padding_int = self.domain_to_int["padding"]
        term_int = self.domain_to_int[termination_domain] if termination_domain else None

        # Rows whose conditioning sequence already ended (already contains
        # the termination token, or is already past max_age) generate nothing.
        terminated = ages.max(dim=1).values > max_age
        if term_int is not None:
            terminated = terminated | (domain_ids == term_int).any(dim=1)

        # Precompute, once, the mapping from a slot in the concatenated
        # predicted-domain softmax back to (domain_int, global offset).
        predicted_domains = self.predicted_domains
        vocab_sizes = [self.embed._domain_vocab_sizes[d] for d in predicted_domains]
        boundaries = [0]
        for v in vocab_sizes:
            boundaries.append(boundaries[-1] + v)
        boundaries_t = torch.tensor(boundaries, device=device)
        domain_int_per_slot = torch.tensor(
            [self.domain_to_int[d] for d in predicted_domains], device=device
        )
        offset_per_slot = torch.tensor(
            [self.domain_offsets[self.domain_to_int[d]] for d in predicted_domains], device=device
        )

        for _ in range(max_new_tokens):
            if terminated.all():
                break

            cur_batch = DelphiBatch(
                global_token_ids=global_token_ids,
                domain_ids=domain_ids,
                ages=ages,
                subject_ids=batch.subject_ids,
                continuous_data=batch.continuous_data,
                continuous_positions=batch.continuous_positions,
                eval_mask=None,
            )
            logits_dict, _ = self(cur_batch)
            if apply_no_repeat:
                logits_dict = mask_seen_token_logits(self, cur_batch, logits_dict)

            last_logits = torch.cat(
                [logits_dict[d][:, -1, :] for d in predicted_domains], dim=-1
            )  # [B, V_total]

            # Competing exponentials: sample a candidate time per class,
            # the minimum wins (both which class, and when it happens).
            u = torch.rand_like(last_logits).clamp_min(1e-12)
            t_candidate = -torch.exp(-last_logits) * u.log()
            t_next, winner = t_candidate.min(dim=-1)  # [B], [B]

            dom_slot = torch.bucketize(winner, boundaries_t[1:], right=True)
            new_domain_ids_raw = domain_int_per_slot[dom_slot]
            new_global_ids_raw = offset_per_slot[dom_slot] + (winner - boundaries_t[dom_slot])
            new_ages_raw = ages[:, -1] + t_next

            should_pad = terminated | (new_ages_raw > max_age)
            new_global_ids = torch.where(should_pad, torch.zeros_like(new_global_ids_raw), new_global_ids_raw)
            new_domain_ids = torch.where(should_pad, torch.full_like(new_domain_ids_raw, padding_int), new_domain_ids_raw)
            new_ages = torch.where(should_pad, torch.full_like(new_ages_raw, -10000.0), new_ages_raw)

            global_token_ids = torch.cat([global_token_ids, new_global_ids.unsqueeze(1)], dim=1)
            domain_ids = torch.cat([domain_ids, new_domain_ids.unsqueeze(1)], dim=1)
            ages = torch.cat([ages, new_ages.unsqueeze(1)], dim=1)

            just_terminated = (new_domain_ids == term_int) if term_int is not None else should_pad
            terminated = terminated | just_terminated | should_pad

        return DelphiBatch(
            global_token_ids=global_token_ids,
            domain_ids=domain_ids,
            ages=ages,
            subject_ids=batch.subject_ids,
            continuous_data=batch.continuous_data,
            continuous_positions=batch.continuous_positions,
            eval_mask=None,
        )

    # ── Checkpoint loading ────────────────────────────────────────────────

    @classmethod
    def from_checkpoint(cls, ckpt_path, device=None):
        """
        Load a model from a checkpoint.
        domain_to_int, offsets and global_vocab_size are derived
        automatically from config.domains.
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

        sig = inspect.signature(DelphiConfig.__init__)
        valid_keys = set(sig.parameters.keys()) - {"self"}
        conf_dict = {k: v for k, v in checkpoint["model_args"].items() if k in valid_keys}
        conf = DelphiConfig(**conf_dict)

        model = cls(config=conf)

        state_dict = checkpoint["model"]
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict, strict=False)
        model = model.to(device)

        return model


# ═══════════════════════════════════════════════════════════════════════════════
#  Post-forward utilities
# ═══════════════════════════════════════════════════════════════════════════════

def mask_seen_token_logits(
    model: Delphi,
    batch: "DelphiBatch",
    logits_dict: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    For domains with no_repeat=True, set logits of already-seen tokens to -inf.

    At each prediction position t, any token that appeared in the input context
    (positions 0..t) is masked out before the loss is computed. This prevents
    the model from learning to suppress tokens that cannot recur by construction
    of the dataset (e.g. diseases recorded only at first diagnosis).
    """
    no_repeat_domains = [
        dname for dname, cfg in model.config.domains.items()
        if cfg.no_repeat and dname in logits_dict
    ]
    if not no_repeat_domains:
        return logits_dict

    B, T = batch.domain_ids.shape
    logits_dict = dict(logits_dict)  # shallow copy

    for dname in no_repeat_domains:
        d_int = model.domain_to_int[dname]
        d_offset = model.domain_offsets[d_int]
        domain_logits = logits_dict[dname]        # [B, T, D_vocab]
        D_vocab = domain_logits.shape[-1]

        # Use domain_ids to identify positions
        is_domain = (batch.domain_ids == d_int)                       # [B, T]
        b_idx, t_idx = is_domain.nonzero(as_tuple=True)
        local_ids = batch.global_token_ids[b_idx, t_idx] - d_offset  # guaranteed in [0, D_vocab-1]

        # one_hot[b, t, d] = True iff position t in sequence b is local token d
        one_hot = torch.zeros(B, T, D_vocab, device=batch.domain_ids.device, dtype=torch.bool)
        one_hot[b_idx, t_idx, local_ids] = True

        # seen_up_to[b, t, d] = True iff token d appeared in positions 0..t
        seen_up_to = one_hot.cumsum(dim=1).bool()  # [B, T, D_vocab]

        # logits[:, t, :] predicts the next token after position t;
        # the context available at that step is exactly positions 0..t.
        logits_dict[dname] = domain_logits.masked_fill(seen_up_to, float('-inf'))

    return logits_dict
