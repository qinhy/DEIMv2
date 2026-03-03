# DEIMv2: Run + Fast Test Guide

This file gives copy-paste commands for:
- checking what changed today
- setting up and running
- doing a fast test

## Environment Setup

```bash
cd /mnt/d/github/DEIMv2
uv python install 3.11
uv sync
```

## Quickest Functional Test (Single Image Inference)

Replace `model.pth` with your checkpoint path.

```bash
uv run python tools/inference/torch_inf.py \
  -c configs/deimv2/deimv2_dinov3_s_coco.yml \
  -r model.pth \
  --input example.jpg \
  --device cuda:0
```

## Fast Validation Test (8-sample Debug Config)

This uses the overfit config to validate quickly on a tiny subset.

Before running, verify dataset paths in:
`configs/deimv2/deimv2_dinov3_s_coco_instance_seg_overfit8.yml`

This repo is now prepared with a real COCO mini subset at:
- `/mnt/d/github/DEIMv2/data/coco_overfit8/train2017/`
- `/mnt/d/github/DEIMv2/data/coco_overfit8/annotations/instances_overfit8_train2017.json`

The config keys already point to those paths:
- `coco_train_img`
- `coco_train_ann`

Then verify they exist:

```bash
ls -ld /mnt/d/github/DEIMv2/data/coco_overfit8/train2017/
ls -l /mnt/d/github/DEIMv2/data/coco_overfit8/annotations/instances_overfit8_train2017.json
```

Quick check from the config itself:

```bash
rg -n "coco_train_img|coco_train_ann" configs/deimv2/deimv2_dinov3_s_coco_instance_seg_overfit8.yml
```

```bash
CUDA_VISIBLE_DEVICES=0 uv run torchrun --master_port=7777 --nproc_per_node=1 \
  train.py -c configs/deimv2/deimv2_dinov3_s_coco_instance_seg_overfit8.yml \
  --test-only -r model.pth
```

## Full Validation (Slower)

```bash
CUDA_VISIBLE_DEVICES=0 uv run torchrun --master_port=7777 --nproc_per_node=1 \
  train.py -c configs/deimv2/deimv2_hgnetv2_s_coco.yml \
  --test-only -r model.pth
```
