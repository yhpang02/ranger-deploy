"""Visual pedestrian latents and auxiliary future prediction for FLUX."""

from __future__ import annotations

import torch
from torch import nn


class VisualPedestrianInteraction(nn.Module):
    def __init__(
        self,
        token_dim: int = 384,
        num_queries: int = 4,
        future_steps: int = 24,
        heads: int = 8,
    ):
        super().__init__()
        self.token_dim, self.num_queries, self.future_steps = (
            token_dim,
            num_queries,
            future_steps,
        )
        self.ped_queries = nn.Parameter(torch.randn(num_queries, token_dim) * 0.02)
        self.ped_cross_attention = nn.MultiheadAttention(
            token_dim, heads, batch_first=True
        )
        self.ped_norm = nn.LayerNorm(token_dim)
        self.ped_delta_head = nn.Sequential(
            nn.Linear(token_dim, 256), nn.GELU(), nn.Linear(256, future_steps * 2)
        )
        self.ped_current_head = nn.Sequential(
            nn.Linear(token_dim, 256), nn.GELU(), nn.Linear(256, 2)
        )
        # A stationary initial trajectory avoids random-walk growth from
        # summing randomly initialized per-step displacements.
        nn.init.zeros_(self.ped_delta_head[-1].weight)
        nn.init.zeros_(self.ped_delta_head[-1].bias)
        self.ped_exist_head = nn.Linear(token_dim, 1)

    def predict_pedestrians(self, visual_tokens):
        q = self.ped_queries.unsqueeze(0).expand(visual_tokens.size(0), -1, -1)
        ped, _ = self.ped_cross_attention(q, visual_tokens, visual_tokens)
        ped = self.ped_norm(ped + q)
        current = self.ped_current_head(ped).float()
        delta = (
            self.ped_delta_head(ped)
            .view(-1, self.num_queries, self.future_steps, 2)
            .float()
        )
        pred = {
            "current": current,
            "delta": delta,
            "future": current[:, :, None] + delta.cumsum(dim=2),
        }
        exist = self.ped_exist_head(ped).squeeze(-1)
        return ped, pred, exist

    def forward(self, visual_tokens):
        ped, pred, exist = self.predict_pedestrians(visual_tokens)
        # Direct decoder conditioning: no goal projection or interaction block.
        # Existence is an auxiliary prediction, not a gate or attention mask.
        return ped, pred, exist, ped
