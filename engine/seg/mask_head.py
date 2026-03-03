"""
Mask head for query-based instance segmentation.
"""

import torch
import torch.nn as nn

from ..core import register


@register()
class MaskHead(nn.Module):
    def __init__(self, hidden_dim=256, mask_dim=256, num_layers=3):
        super().__init__()
        layers = []
        in_dim = hidden_dim
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, mask_dim))
        self.query_proj = nn.Sequential(*layers)

    def forward(self, query_feats: torch.Tensor, mask_features: torch.Tensor) -> torch.Tensor:
        """
        query_feats: [B, Q, C]
        mask_features: [B, C, H, W]
        returns: [B, Q, H, W]
        """
        mask_embed = self.query_proj(query_feats)
        return torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
