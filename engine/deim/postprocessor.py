"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision

from ..core import register


__all__ = ['PostProcessor']


def mod(a, b):
    out = a - a // b * b
    return out


@register()
class PostProcessor(nn.Module):
    __share__ = [
        'num_classes',
        'use_focal_loss',
        'num_top_queries',
        'remap_mscoco_category',
        'return_masks',
    ]

    def __init__(
        self,
        num_classes=80,
        use_focal_loss=True,
        num_top_queries=300,
        remap_mscoco_category=False,
        return_masks=False,
        mask_threshold=None,
        score_threshold=None,
    ) -> None:
        super().__init__()
        self.use_focal_loss = use_focal_loss
        self.num_top_queries = num_top_queries
        self.num_classes = int(num_classes)
        self.remap_mscoco_category = remap_mscoco_category
        self.return_masks = return_masks
        self.mask_threshold = mask_threshold
        self.score_threshold = score_threshold
        self.deploy_mode = False

    def extra_repr(self) -> str:
        return f'use_focal_loss={self.use_focal_loss}, num_classes={self.num_classes}, num_top_queries={self.num_top_queries}'

    # def forward(self, outputs, orig_target_sizes):
    def forward(self, outputs, orig_target_sizes: torch.Tensor):
        if orig_target_sizes.ndim != 2 or orig_target_sizes.shape[1] != 2:
            raise ValueError(f"`orig_target_sizes` must have shape [B,2], got {tuple(orig_target_sizes.shape)}")
        logits, boxes = outputs['pred_logits'], outputs['pred_boxes']
        masks = outputs.get('pred_masks', None)
        # orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)

        bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
        # `orig_target_sizes` is expected in [W, H] order.
        scale_fct = torch.stack(
            [
                orig_target_sizes[:, 0],
                orig_target_sizes[:, 1],
                orig_target_sizes[:, 0],
                orig_target_sizes[:, 1],
            ],
            dim=1,
        )
        bbox_pred *= scale_fct.unsqueeze(1)

        if self.use_focal_loss:
            scores = F.sigmoid(logits)
            scores, index = torch.topk(scores.flatten(1), self.num_top_queries, dim=-1)
            # labels = index % self.num_classes
            labels = mod(index, self.num_classes)
            query_index = index // self.num_classes
            boxes = bbox_pred.gather(dim=1, index=query_index.unsqueeze(-1).repeat(1, 1, bbox_pred.shape[-1]))

        else:
            scores = F.softmax(logits)[:, :, :-1]
            scores, labels = scores.max(dim=-1)
            if scores.shape[1] > self.num_top_queries:
                scores, query_index = torch.topk(scores, self.num_top_queries, dim=-1)
                labels = torch.gather(labels, dim=1, index=query_index)
                boxes = torch.gather(bbox_pred, dim=1, index=query_index.unsqueeze(-1).tile(1, 1, bbox_pred.shape[-1]))
            else:
                boxes = bbox_pred
                query_index = torch.arange(scores.shape[1], device=scores.device).unsqueeze(0).repeat(scores.shape[0], 1)

        if self.deploy_mode:
            return labels, boxes, scores

        if self.remap_mscoco_category:
            from ..data.dataset import mscoco_label2category
            labels = torch.tensor([mscoco_label2category[int(x.item())] for x in labels.flatten()])\
                .to(boxes.device).reshape(labels.shape)

        results = []
        if masks is not None and self.return_masks:
            selected_masks = masks.gather(
                dim=1,
                index=query_index.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, masks.shape[-2], masks.shape[-1])
            )
        else:
            selected_masks = None

        for i, (lab, box, sco) in enumerate(zip(labels, boxes, scores)):
            if self.score_threshold is not None:
                keep = sco >= self.score_threshold
                lab = lab[keep]
                box = box[keep]
                sco = sco[keep]
            else:
                keep = None

            result = dict(labels=lab, boxes=box, scores=sco)
            if selected_masks is not None:
                mask_probs = selected_masks[i]
                if keep is not None:
                    mask_probs = mask_probs[keep]

                # `orig_size` is stored as [W, H] by CocoDetection.
                target_w = int(orig_target_sizes[i, 0].item())
                target_h = int(orig_target_sizes[i, 1].item())
                mask_logits = mask_probs.unsqueeze(1)
                mask_probs = F.interpolate(mask_logits, size=(target_h, target_w), mode='bilinear', align_corners=False)
                if self.mask_threshold is not None:
                    mask_probs = (mask_probs.sigmoid() > self.mask_threshold).to(mask_probs.dtype)
                else:
                    mask_probs = mask_probs.sigmoid()
                result['masks'] = mask_probs[:, 0]
            results.append(result)

        return results


    def deploy(self, ):
        self.eval()
        self.deploy_mode = True
        return self
