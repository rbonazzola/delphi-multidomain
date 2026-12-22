"""Score providers backed by a Delphi forward pass."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


class ForwardScoreProvider:
    """Read token scores from output embeddings collected by one forward pass.

    Positions are flat ``subject_idx * block_size + timestep`` indices, the
    same convention used by ``auc.aucs``.  This class deliberately does not
    decide which positions belong to cases or controls.
    """

    def __init__(self, model, embeddings: torch.Tensor, block_size: int, logit_offsets=None):
        if embeddings.ndim != 3:
            raise ValueError(f"embeddings must have shape [subjects, time, dim], got {embeddings.shape}")
        self.model = model
        self.embeddings = embeddings
        self.block_size = int(block_size)
        self.logit_offsets = logit_offsets

    def scores_at(self, positions, domain_name: str, token_ids) -> np.ndarray:
        """Return scores with shape ``[len(positions), len(token_ids)]``."""
        positions = np.asarray(positions, dtype=np.int64)
        token_ids = list(token_ids)
        if np.any(positions < 0) or np.any(positions >= self.embeddings.shape[0] * self.block_size):
            raise IndexError("score position is outside the forward-pass embedding array")
        rows = torch.from_numpy(positions // self.block_size).to(self.embeddings.device)
        cols = torch.from_numpy(positions % self.block_size).to(self.embeddings.device)
        h = self.embeddings[rows, cols]
        weights = self.model.embed._get_domain_weight(domain_name)[token_ids]
        if h.device.type == "cpu":
            scores = h.float() @ weights.float().T
        else:
            scores = h @ weights.half().T
        if self.logit_offsets is not None and domain_name in self.logit_offsets:
            scores = scores + self.logit_offsets[domain_name][rows][:, token_ids]
        return scores.detach().float().cpu().numpy()

    def score_at(self, position: int, domain_name: str, token_id: int) -> float:
        return float(self.scores_at([position], domain_name, [token_id])[0, 0])
