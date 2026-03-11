import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from engine.backbone.dinov3.eval.segmentation.models.backbone.dinov3_adapter import DINOv3_Adapter
from engine.backbone.dinov3.eval.segmentation.models.heads.mask2former_head import Mask2FormerHead
from engine.backbone.dinov3.vision_transformer import DinoVisionTransformer
from engine.deim import DEIMTransformer
from engine.deim.hybrid_encoder import HybridEncoder
from engine.deim.postprocessor import PostProcessor


class DINOv3STAs(DINOv3_Adapter):
    def __init__(self, 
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
        super().__init__(backbone, interaction_indexes, pretrain_size, conv_inplane,
                         n_points, deform_num_heads, drop_path_rate, init_values,
                         with_cffn, cffn_ratio, deform_ratio, add_vit_feature, use_extra_extractor, with_cp)

    def forward(self, x):
        # {"1": f1, "2": f2, "3": f3, "4": f4}
        res = super().forward(x)
        f4, f8, f16, f32 = res["1"], res["2"], res["3"], res["4"]
        return [f4, f8, f16, f32]


class DEIMv2(nn.Module, PyTorchModelHubMixin):
    def __init__(self,
            image_size=640,
            m2f_hidden_dim=2048,
            num_classes=150,
        ):
        super().__init__()
        # self.backbone_dinov3:DinoVisionTransformer = torch.hub.load('../dinov3', 'dinov3_vitb16', source='local',
        #                             weights='../BitNetCNN/data/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth')
        self.backbone_dinov3:DinoVisionTransformer = torch.hub.load('../dinov3', 'dinov3_vitl16', source='local',
                                    weights='../BitNetCNN/data/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')

        embed_dim=self.backbone_dinov3.embed_dim

        # ViT/S (12 blocks): [2, 5, 8, 11]
        # ViT/B (12 blocks): [2, 5, 8, 11]
        # ViT/L (24 blocks): [4, 11, 17, 23] (used in the paper)
        # ViT/g (40 blocks): [9, 19, 29, 39]
        interaction_indexes={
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
                    feat_strides=[8,16,32],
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
                    fuse_op="sum"
        )
        self.decoder = DEIMTransformer(
                    feat_channels=[256,256,256],
                    feat_strides=[8,16,32],
                    hidden_dim=256,
                    num_levels=3,
                    num_layers=6,
                    eval_idx=-1,
                    num_queries=300,
                    num_denoising=100,
                    label_noise_ratio=0.5,
                    box_noise_scale=1.0,
                    reg_max=32,
                    reg_scale=4,
                    layer_scale=1,
                    num_points=[3,6,3],
                    cross_attn_method="default",
                    query_select_method="default",
                    activation="silu",
                    mlp_act="silu",
                    dim_feedforward=2048,
                    eval_spatial_size=[640,640]
        )
        self.postprocessor = PostProcessor(
                    num_top_queries=300,
                    return_masks=True,
                    mask_threshold=None,
        )

        # mask2former
        embed_dim = self.backbone_dinov3.embed_dim
        patch_size = self.backbone_dinov3.patch_size
        self.m2f_decoder = Mask2FormerHead(
            input_shape={
                "1": [embed_dim, patch_size * 4, patch_size * 4, 4],
                "2": [embed_dim, patch_size * 2, patch_size * 2, 4],
                "3": [embed_dim, patch_size, patch_size, 4],
                "4": [embed_dim, int(patch_size / 2), int(patch_size / 2), 4],
            },
            hidden_dim=m2f_hidden_dim,
            num_classes=num_classes,
            ignore_value=255,
        )

    def forward_backbone(self, x, dict=False):
        f4, f8, f16, f32 = self.backbone(x)
        return [f4, f8, f16, f32] if not dict else {"1": f4, "2": f8, "3": f16, "4": f32}

    def forward_seg(self, x):
        return self.m2f_decoder(self.forward_backbone(x,dict=True))
        
    def forward_deim(self, x, targets=None, orig_target_sizes=None):
        f4, f8, f16, f32 = self.forward_backbone(x)
        feats_enc = self.encoder([f8, f16, f32])
        out = self.decoder(feats_enc, targets)
        if self.training:
            return out
        return self.postprocessor(out, orig_target_sizes)

model = DEIMv2(
            image_size=640,
            m2f_hidden_dim=512,
            num_classes=10)
model.eval().cuda()
x = torch.randn(1, 3, 640, 640).cuda()
orig_target_sizes = torch.tensor([[640, 640]]).cuda()
feats = model.forward_backbone(x)
print([f.shape for f in feats])
print(model.forward_deim(x,orig_target_sizes=orig_target_sizes))
print(model.forward_seg(x))