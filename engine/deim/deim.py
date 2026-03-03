"""
Copyright (c) 2024 The DEIM Authors. All Rights Reserved.
"""

import torch.nn as nn
import torch.nn.functional as F

from ..core import register


__all__ = ['DEIM', ]


@register()
class DEIM(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', 'mask_head']

    def __init__(self, \
        backbone: nn.Module,
        encoder: nn.Module,
        decoder: nn.Module,
        mask_head: nn.Module=None,
        return_masks: bool=False,
        mask_in_feature_idx: int=0,
        mask_feat_dim: int=256,
    ):
        super().__init__()
        self.backbone = backbone
        self.decoder = decoder
        self.encoder = encoder
        self.return_masks = return_masks
        self.mask_in_feature_idx = mask_in_feature_idx

        if self.return_masks:
            if mask_head is None:
                raise ValueError("`mask_head` must be provided when `return_masks=True`.")
            mask_in_channels = self.encoder.in_channels[self.mask_in_feature_idx]
            num_groups = min(32, mask_feat_dim)
            while mask_feat_dim % num_groups != 0 and num_groups > 1:
                num_groups -= 1
            self.mask_feature_proj = nn.Sequential(
                nn.Conv2d(mask_in_channels, mask_feat_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.GroupNorm(num_groups, mask_feat_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(mask_feat_dim, mask_feat_dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(num_groups, mask_feat_dim),
                nn.ReLU(inplace=True),
            )
            self.mask_head = mask_head
        else:
            self.mask_feature_proj = None
            self.mask_head = None

    def forward(self, x, targets=None):
        feats = self.backbone(x)

        mask_features = None
        if self.return_masks:
            c2 = feats[self.mask_in_feature_idx]
            mask_features = self.mask_feature_proj(c2)
            mask_features = F.interpolate(mask_features, scale_factor=2.0, mode='bilinear', align_corners=False)

        feats = self.encoder(feats)
        out = self.decoder(feats, targets)

        if self.return_masks and mask_features is not None:
            if 'query_feats' in out:
                out['pred_masks'] = self.mask_head(out['query_feats'], mask_features)

            if 'aux_outputs' in out:
                for aux in out['aux_outputs']:
                    if 'query_feats' in aux:
                        aux['pred_masks'] = self.mask_head(aux['query_feats'], mask_features)

        return out

    def deploy(self, ):
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
