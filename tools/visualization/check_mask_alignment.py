"""
Save transformed samples with box + mask overlays for alignment checks.

Example:
python3 tools/visualization/check_mask_alignment.py \
  --config configs/deimv2/deimv2_hgnetv2_s_coco_instance_seg.yml \
  --split train --num-samples 16 --out-dir ./outputs/debug_mask_alignment
"""

import argparse
import os
import random

import numpy as np
from PIL import Image, ImageDraw

import torch

import engine
from engine.core import YAMLConfig


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    x = img.detach().cpu()
    if x.ndim == 3 and x.shape[0] in (1, 3):
        x = x.permute(1, 2, 0)
    x = x.float().clamp(0.0, 1.0).numpy()
    x = (x * 255.0).astype(np.uint8)
    if x.shape[-1] == 1:
        x = x[..., 0]
    return Image.fromarray(x)


def boxes_to_xyxy(boxes: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b = boxes.detach().cpu().float()
    if b.numel() == 0:
        return b.reshape(0, 4)
    if b.max() <= 1.5:
        # normalized cxcywh -> absolute xyxy
        cx, cy, bw, bh = b.unbind(-1)
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        b = torch.stack([x1, y1, x2, y2], dim=-1)
    return b


def overlay_masks(base: Image.Image, masks: torch.Tensor) -> Image.Image:
    if masks.numel() == 0:
        return base

    rng = random.Random(0)
    arr = np.array(base).astype(np.float32)
    masks_np = masks.detach().cpu().numpy().astype(np.uint8)
    for m in masks_np:
        color = np.array([rng.randint(64, 255), rng.randint(64, 255), rng.randint(64, 255)], dtype=np.float32)
        alpha = (m > 0).astype(np.float32)[..., None] * 0.35
        arr = arr * (1.0 - alpha) + color * alpha
    return Image.fromarray(arr.astype(np.uint8))


def draw_boxes(img: Image.Image, boxes: torch.Tensor, labels: torch.Tensor) -> Image.Image:
    d = ImageDraw.Draw(img)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        d.rectangle([x1, y1, x2, y2], outline=(255, 255, 0), width=2)
        if labels is not None and i < len(labels):
            d.text((x1 + 2, y1 + 2), str(int(labels[i])), fill=(255, 255, 0))
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--num-samples", default=16, type=int)
    parser.add_argument("--out-dir", default="./outputs/debug_mask_alignment", type=str)
    parser.add_argument("--seed", default=0, type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = YAMLConfig(args.config)
    dataset = cfg.train_dataloader.dataset if args.split == "train" else cfg.val_dataloader.dataset

    max_n = min(args.num_samples, len(dataset))
    for i in range(max_n):
        img, target = dataset[i]
        pil = tensor_to_pil(img)
        h, w = img.shape[-2], img.shape[-1]

        boxes = target.get("boxes", torch.zeros((0, 4)))
        labels = target.get("labels", None)
        masks = target.get("masks", torch.zeros((0, h, w), dtype=torch.uint8))

        boxes_xyxy = boxes_to_xyxy(boxes, h=h, w=w)
        vis = overlay_masks(pil, masks)
        vis = draw_boxes(vis, boxes_xyxy, labels)

        image_id = int(target["image_id"].item()) if "image_id" in target else i
        out_path = os.path.join(args.out_dir, f"{args.split}_{i:04d}_id{image_id}.jpg")
        vis.save(out_path)

    print(f"saved {max_n} samples to {args.out_dir}")


if __name__ == "__main__":
    main()
