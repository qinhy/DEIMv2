from dataclasses import dataclass
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from engine.backbone.dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
from engine.backbone.dinov3.vision_transformer import DinoVisionTransformer
from engine.data import (
    BatchImageCollateFunction,
    CocoDetection,
    CocoEvaluator,
    DataLoader,
    SubsetDetDataset,
    get_coco_api_from_dataset,
)
from engine.data.transforms import (
    Compose,
    ConvertBoxes,
    ConvertPILImage,
    Normalize,
    RandomHorizontalFlip,
    RandomPhotometricDistort,
    Resize,
    SanitizeBoundingBoxes,
)
from engine.deim import DEIMCriterion, DEIMTransformer, HungarianMatcher, PostProcessor
from engine.deim.hybrid_encoder import HybridEncoder
from engine.seg import SharedQueryMask2FormerHead
from engine.solver.det_engine import evaluate, train_one_epoch


@dataclass
class ScratchConfig:
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = torch.cuda.is_available()

    image_size: int = 640
    num_classes: int = 80
    num_queries: int = 100
    num_top_queries: int = 50
    mask_topk_queries: int = 50
    mask_dim: int = 512
    num_denoising: int = 0

    train_img: str = "./data/coco_overfit8/train2017/"
    train_ann: str = "./data/coco_overfit8/annotations/instances_overfit8_train2017.json"
    val_img: str = "./data/coco_overfit8/train2017/"
    val_ann: str = "./data/coco_overfit8/annotations/instances_overfit8_train2017.json"

    batch_size: int = 2
    num_workers: int = 4
    epochs: int = 30
    repeats: int = 200
    print_freq: int = 1

    lr: float = 2e-4
    weight_decay: float = 1e-4
    clip_max_norm: float = 0.1

    score_threshold: float = 0.3
    output_dir: str = "./outputs/scratch_train_hybrid_overfit8"

    dinov3_hub_repo: str = "../dinov3"
    dinov3_hub_model: str = "dinov3_vitl16"
    dinov3_hub_weights: str = "../BitNetCNN/data/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"


CFG = ScratchConfig()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parameter_to_buffer(
    module: nn.Module,
    name: str,
    *,
    clone: bool = True,
    persistent: bool = True,
):
    p = getattr(module, name)

    if not isinstance(p, nn.Parameter):
        raise TypeError(f"{name!r} is not an nn.Parameter")

    t = p.detach()
    if clone:
        t = t.clone()

    # Remove from registered parameters
    delattr(module, name)

    # Re-register under the same name as a buffer
    module.register_buffer(name, t, persistent=persistent)
    return module


def freeze_module_as_buffers(
    module: nn.Module,
    *,
    clone: bool = True,
    persistent: bool = True,
):
    """
    Convert every parameter in `module` (including all child submodules)
    into a buffer under the same attribute name.

    Returns:
        list[str]: parameter names (relative to `module`) that were converted
    """
    # Snapshot names first, because we are going to mutate registrations
    names = [name for name, _ in module.named_parameters(recurse=True)]

    for full_name in names:
        *parts, leaf = full_name.split(".")
        submod = module
        for part in parts:
            submod = getattr(submod, part)
        parameter_to_buffer(submod, leaf, clone=clone, persistent=persistent)

    return names


class DINOv3STAs(DINOv3_Adapter):
    def __init__(
        self,
        backbone,
        interaction_indexes=[9, 19, 29, 39],
        pretrain_size=512,
        conv_inplane=64,
        n_points=4,
        deform_num_heads=16,
        drop_path_rate=0.3,
        init_values=0.0,
        with_cffn=True,
        cffn_ratio=0.25,
        deform_ratio=0.5,
        add_vit_feature=True,
        use_extra_extractor=True,
        with_cp=True,
    ):
        super().__init__(
            backbone,
            interaction_indexes,
            pretrain_size,
            conv_inplane,
            n_points,
            deform_num_heads,
            drop_path_rate,
            init_values,
            with_cffn,
            cffn_ratio,
            deform_ratio,
            add_vit_feature,
            use_extra_extractor,
            with_cp,
        )

    def forward(self, x):
        return super().forward(x)


class DEIMv2(nn.Module, PyTorchModelHubMixin):
    def __init__(
        self,
        image_size=640,
        num_queries=100,
        num_top_queries=50,
        mask_topk_queries=50,
        mask_dim=512,
        num_classes=80,
        score_threshold=0.3,
        num_denoising=0,
        dinov3_hub_repo="../dinov3",
        dinov3_hub_model="dinov3_vitl16",
        dinov3_hub_weights="../BitNetCNN/data/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    ):
        super().__init__()
        self.mask_topk_queries = mask_topk_queries

        self.backbone_dinov3: DinoVisionTransformer = torch.hub.load(
            dinov3_hub_repo,
            dinov3_hub_model,
            source="local",
            weights=dinov3_hub_weights,
        )
        freeze_module_as_buffers(self.backbone_dinov3)

        embed_dim = self.backbone_dinov3.embed_dim
        interaction_indexes = {
            12: [2, 5, 8, 11],
            24: [4, 11, 17, 23],
            40: [9, 19, 29, 39],
        }[len(self.backbone_dinov3.blocks)]

        self.backbone = DINOv3STAs(
            backbone=self.backbone_dinov3,
            interaction_indexes=interaction_indexes,
            pretrain_size=image_size,
        )
        self.encoder = HybridEncoder(
            in_channels=[embed_dim, embed_dim, embed_dim],
            feat_strides=[8, 16, 32],
            hidden_dim=256,
            use_encoder_idx=[2],
            num_encoder_layers=1,
            nhead=8,
            dim_feedforward=1024,
            dropout=0.0,
            enc_act="gelu",
            expansion=1.25,
            depth_mult=1.37,
            act="silu",
            version="deim",
            csp_type="csp2",
            fuse_op="sum",
        )
        self.decoder = DEIMTransformer(
            num_classes=num_classes,
            feat_channels=[256, 256, 256],
            feat_strides=[8, 16, 32],
            hidden_dim=256,
            num_levels=3,
            num_layers=6,
            eval_idx=-1,
            num_queries=num_queries,
            num_denoising=num_denoising,
            label_noise_ratio=0.5,
            box_noise_scale=1.0,
            reg_max=32,
            reg_scale=4,
            layer_scale=1,
            num_points=[3, 6, 3],
            cross_attn_method="default",
            query_select_method="default",
            activation="silu",
            mlp_act="silu",
            dim_feedforward=2048,
            eval_spatial_size=[image_size, image_size],
        )
        self.postprocessor = PostProcessor(
            num_classes=num_classes,
            num_top_queries=num_top_queries,
            return_masks=True,
            remap_mscoco_category=True,
            mask_threshold=None,
            score_threshold=score_threshold,
        )

        patch_size = self.backbone_dinov3.patch_size
        self.mask_decoder = SharedQueryMask2FormerHead(
            input_shape={
                "1": [embed_dim, patch_size * 2**2, patch_size * 2**2, 4],
                "2": [embed_dim, patch_size * 2**1, patch_size * 2**1, 4],
                "3": [embed_dim, patch_size * 2**0, patch_size * 2**0, 4],
                "4": [embed_dim, patch_size * 2**-1, patch_size * 2**-1, 4],
            },
            hidden_dim=256,
            mask_dim=mask_dim,
            transformer_nheads=8,
            transformer_dim_feedforward=2048,
            transformer_enc_layers=6,
            dec_layers=3,
        )

    def forward_backbone(self, x):
        return self.backbone(x)

    def _select_topk_queries(self, out):
        topk = self.mask_topk_queries
        if topk is None or out["pred_logits"].shape[1] <= topk:
            return out

        scores = out["pred_logits"].sigmoid().max(dim=-1).values
        _, topk_idx = torch.topk(scores, k=topk, dim=1)

        def gather_queries(x):
            return x.gather(dim=1, index=topk_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))

        filtered = dict(out)
        filtered["pred_logits"] = gather_queries(out["pred_logits"])
        filtered["pred_boxes"] = gather_queries(out["pred_boxes"])
        filtered["query_feats"] = gather_queries(out["query_feats"])
        return filtered

    def forward(self, x, targets=None):
        backbone_feats = self.forward_backbone(x)
        feats_enc = self.encoder([backbone_feats["2"], backbone_feats["3"], backbone_feats["4"]])
        out = self.decoder(feats_enc, targets)

        if not self.training:
            out = self._select_topk_queries(out)

        mask_out = self.mask_decoder(
            backbone_feats,
            query_feats=out["query_feats"],
            query_boxes=out.get("pred_boxes"),
        )
        out["pred_masks"] = mask_out["pred_masks"]

        if self.training and "aux_outputs" in out:
            num_aux = len(out["aux_outputs"])
            aux_masks = mask_out["aux_outputs"][-num_aux:] if num_aux > 0 else []
            for aux_out, aux_mask in zip(out["aux_outputs"], aux_masks):
                aux_out["pred_masks"] = aux_mask["pred_masks"]

        return out

    @torch.no_grad()
    def predict(self, x, orig_target_sizes):
        self.eval()
        return self.postprocessor(self(x), orig_target_sizes)


def build_transforms(cfg: ScratchConfig):
    train_transforms = Compose(
        [
            RandomPhotometricDistort(p=0.5),
            RandomHorizontalFlip(),
            Resize((cfg.image_size, cfg.image_size)),
            SanitizeBoundingBoxes(min_size=1),
            ConvertPILImage(dtype="float32", scale=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ConvertBoxes(fmt="cxcywh", normalize=True),
        ],
        policy={"name": "default"},
        mosaic_prob=0.0,
    )
    val_transforms = Compose(
        [
            Resize((cfg.image_size, cfg.image_size)),
            ConvertPILImage(dtype="float32", scale=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ],
        policy={"name": "default"},
        mosaic_prob=0.0,
    )
    return train_transforms, val_transforms


def build_dataloaders(cfg: ScratchConfig):
    train_transforms, val_transforms = build_transforms(cfg)

    train_dataset = SubsetDetDataset(
        dataset=CocoDetection(
            img_folder=cfg.train_img,
            ann_file=cfg.train_ann,
            transforms=train_transforms,
            return_masks=True,
            remap_mscoco_category=True,
        ),
        start=0,
        num_samples=8,
        repeats=cfg.repeats,
    )
    val_dataset = SubsetDetDataset(
        dataset=CocoDetection(
            img_folder=cfg.val_img,
            ann_file=cfg.val_ann,
            transforms=val_transforms,
            return_masks=True,
            remap_mscoco_category=True,
        ),
        start=0,
        num_samples=8,
        repeats=1,
    )

    train_collate = BatchImageCollateFunction(
        stop_epoch=None,
        ema_restart_decay=0.9999,
        base_size=cfg.image_size,
        base_size_repeat=None,
        mixup_prob=0.0,
        mixup_epochs=[0, 0],
        copyblend_prob=0.0,
        copyblend_epochs=[0, 0],
    )
    val_collate = BatchImageCollateFunction(
        stop_epoch=None,
        ema_restart_decay=0.9999,
        base_size=cfg.image_size,
        base_size_repeat=None,
        mixup_prob=0.0,
        mixup_epochs=[0, 0],
        copyblend_prob=0.0,
        copyblend_epochs=[0, 0],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        drop_last=False,
        shuffle=True,
        collate_fn=train_collate,
    )
    train_loader.shuffle = True

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        drop_last=False,
        shuffle=False,
        collate_fn=val_collate,
    )
    val_loader.shuffle = False

    return train_loader, val_loader


def build_criterion(cfg: ScratchConfig):
    matcher = HungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
        change_matcher=True,
        iou_order_alpha=4.0,
        matcher_change_epoch=20,
    )
    criterion = DEIMCriterion(
        matcher=matcher,
        weight_dict={
            "loss_mal": 1.0,
            "loss_bbox": 5.0,
            "loss_giou": 2.0,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
            "loss_mask_bce": 5.0,
            "loss_mask_dice": 5.0,
        },
        losses=["mal", "boxes", "local", "masks"],
        alpha=0.75,
        gamma=1.5,
        num_classes=cfg.num_classes,
        reg_max=32,
        use_uni_set=True,
    )
    return criterion


def build_optimizer(model: nn.Module, cfg: ScratchConfig):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best_metric: float):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "best_metric": best_metric,
        },
        path,
    )


def main():
    cfg = CFG
    set_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg.device)
    model = DEIMv2(
        image_size=cfg.image_size,
        num_queries=cfg.num_queries,
        num_top_queries=cfg.num_top_queries,
        mask_topk_queries=cfg.mask_topk_queries,
        mask_dim=cfg.mask_dim,
        num_classes=cfg.num_classes,
        score_threshold=cfg.score_threshold,
        num_denoising=cfg.num_denoising,
        dinov3_hub_repo=cfg.dinov3_hub_repo,
        dinov3_hub_model=cfg.dinov3_hub_model,
        dinov3_hub_weights=cfg.dinov3_hub_weights,
    ).to(device)

    criterion = build_criterion(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    train_loader, val_loader = build_dataloaders(cfg)
    evaluator = CocoEvaluator(get_coco_api_from_dataset(val_loader.dataset), ["bbox", "segm"])

    best_metric = -1.0
    for epoch in range(cfg.epochs):
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)

        train_stats = train_one_epoch(
            False,
            scheduler,
            model,
            criterion,
            train_loader,
            optimizer,
            device,
            epoch,
            max_norm=cfg.clip_max_norm,
            print_freq=cfg.print_freq,
            ema=None,
            scaler=scaler if cfg.use_amp and device.type == "cuda" else None,
            lr_warmup_scheduler=None,
            writer=None,
        )

        scheduler.step()

        test_stats, coco_evaluator = evaluate(
            model,
            criterion,
            model.postprocessor,
            val_loader,
            evaluator,
            device,
        )

        segm_ap = test_stats.get("coco_eval_masks", [0.0])[0]
        bbox_ap = test_stats.get("coco_eval_bbox", [0.0])[0]
        metric = max(segm_ap, bbox_ap)

        save_checkpoint(output_dir / "last.pth", model, optimizer, scheduler, epoch, best_metric)
        if metric > best_metric:
            best_metric = metric
            save_checkpoint(output_dir / "best.pth", model, optimizer, scheduler, epoch, best_metric)

        print(
            f"epoch={epoch} "
            f"train_loss={train_stats.get('loss', 0.0):.4f} "
            f"bbox_ap={bbox_ap:.4f} segm_ap={segm_ap:.4f} best={best_metric:.4f}"
        )


if __name__ == "__main__":
    main()
