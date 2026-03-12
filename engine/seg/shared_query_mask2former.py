"""
Mask2Former-style mask decoder that reuses external detection queries.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from ..backbone.dinov3.eval.segmentation.models.heads.mask2former_transformer_decoder import (
    FFNLayer,
    MLP,
    CrossAttentionLayer,
    SelfAttentionLayer,
)
from ..backbone.dinov3.eval.segmentation.models.heads.pixel_decoder import MSDeformAttnPixelDecoder
from ..backbone.dinov3.eval.segmentation.models.utils.position_encoding import PositionEmbeddingSine


class SharedQueryMaskedTransformerDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 256,
        nheads: int = 8,
        dim_feedforward: int = 2048,
        dec_layers: int = 3,
        mask_dim: int = 256,
    ):
        super().__init__()
        self.num_heads = nheads
        self.num_layers = dec_layers
        self.num_feature_levels = 3

        self.pe_layer = PositionEmbeddingSine(hidden_dim // 2, normalize=True)
        self.level_embed = nn.Embedding(self.num_feature_levels, hidden_dim)

        self.input_proj = nn.ModuleList()
        for _ in range(self.num_feature_levels):
            if in_channels != hidden_dim:
                self.input_proj.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1))
            else:
                self.input_proj.append(nn.Identity())

        self.transformer_self_attention_layers = nn.ModuleList()
        self.transformer_cross_attention_layers = nn.ModuleList()
        self.transformer_ffn_layers = nn.ModuleList()
        for _ in range(dec_layers):
            self.transformer_self_attention_layers.append(
                SelfAttentionLayer(d_model=hidden_dim, nhead=nheads, dropout=0.0, normalize_before=False)
            )
            self.transformer_cross_attention_layers.append(
                CrossAttentionLayer(d_model=hidden_dim, nhead=nheads, dropout=0.0, normalize_before=False)
            )
            self.transformer_ffn_layers.append(
                FFNLayer(d_model=hidden_dim, dim_feedforward=dim_feedforward, dropout=0.0, normalize_before=False)
            )

        self.post_norm = nn.LayerNorm(hidden_dim)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.query_pos_embed = MLP(4, hidden_dim, hidden_dim, 3)

    def forward_prediction_heads(self, output, mask_features, attn_mask_target_size):
        decoder_output = self.post_norm(output).transpose(0, 1)
        mask_embed = self.mask_embed(decoder_output)
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)

        attn_mask = F.interpolate(outputs_mask, size=attn_mask_target_size, mode="bilinear", align_corners=False)
        attn_mask = (
            attn_mask.sigmoid().flatten(2).unsqueeze(1).repeat(1, self.num_heads, 1, 1).flatten(0, 1) < 0.5
        ).bool()
        attn_mask = attn_mask.detach()
        return outputs_mask, attn_mask

    def forward(self, x, mask_features, query_feats, query_boxes=None):
        assert len(x) == self.num_feature_levels

        src = []
        pos = []
        size_list = []
        for i in range(self.num_feature_levels):
            size_list.append(x[i].shape[-2:])
            pos_i = self.pe_layer(x[i], None).flatten(2).permute(2, 0, 1)
            src_i = self.input_proj[i](x[i]).flatten(2)
            src_i = src_i + self.level_embed.weight[i][None, :, None]
            src_i = src_i.permute(2, 0, 1)
            pos.append(pos_i)
            src.append(src_i)

        output = query_feats.transpose(0, 1)
        if query_boxes is None:
            query_pos = torch.zeros_like(output)
        else:
            query_pos = self.query_pos_embed(query_boxes.detach()).transpose(0, 1)

        outputs_mask, attn_mask = self.forward_prediction_heads(output, mask_features, size_list[0])
        predictions_mask = [outputs_mask]

        for i in range(self.num_layers):
            level_index = i % self.num_feature_levels
            attn_mask[torch.where(attn_mask.sum(-1) == attn_mask.shape[-1])] = False

            output = self.transformer_cross_attention_layers[i](
                output,
                src[level_index],
                memory_mask=attn_mask,
                memory_key_padding_mask=None,
                pos=pos[level_index],
                query_pos=query_pos,
            )
            output = self.transformer_self_attention_layers[i](
                output, tgt_mask=None, tgt_key_padding_mask=None, query_pos=query_pos
            )
            output = self.transformer_ffn_layers[i](output)

            outputs_mask, attn_mask = self.forward_prediction_heads(
                output, mask_features, size_list[(i + 1) % self.num_feature_levels]
            )
            predictions_mask.append(outputs_mask)

        return {
            "pred_masks": predictions_mask[-1],
            "aux_outputs": [{"pred_masks": mask} for mask in predictions_mask[:-1]],
        }


@register()
class SharedQueryMask2FormerHead(nn.Module):
    def __init__(
        self,
        input_shape: Dict[str, Tuple[int]],
        hidden_dim: int = 256,
        mask_dim: int = 256,
        transformer_nheads: int = 8,
        transformer_dim_feedforward: int = 2048,
        transformer_enc_layers: int = 6,
        dec_layers: int = 3,
        common_stride: int = 4,
    ):
        super().__init__()
        self.pixel_decoder = MSDeformAttnPixelDecoder(
            input_shape=input_shape,
            transformer_dropout=0.0,
            transformer_nheads=transformer_nheads,
            transformer_dim_feedforward=transformer_dim_feedforward,
            transformer_enc_layers=transformer_enc_layers,
            conv_dim=hidden_dim,
            mask_dim=mask_dim,
            norm="GN",
            transformer_in_features=["1", "2", "3", "4"],
            common_stride=common_stride,
        )
        self.predictor = SharedQueryMaskedTransformerDecoder(
            in_channels=hidden_dim,
            hidden_dim=hidden_dim,
            nheads=transformer_nheads,
            dim_feedforward=transformer_dim_feedforward,
            dec_layers=dec_layers,
            mask_dim=mask_dim,
        )

    def forward(self, features, query_feats, query_boxes=None):
        mask_features, _, multi_scale_features = self.pixel_decoder.forward_features(features)
        return self.predictor(multi_scale_features, mask_features, query_feats, query_boxes)
