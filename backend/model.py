import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm import create_model


# =========================================================
# 🌋 SWIN + DINOv2 BACKBONE
# =========================================================

class SwinDinoV2Backbone(nn.Module):

    def __init__(self):

        super().__init__()

        # -------------------------------------------------
        # 8 BAND → RGB ADAPTER
        # -------------------------------------------------

        self.spectral_adapter = nn.Sequential(

            nn.Conv2d(
                8,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.GELU(),

            nn.Conv2d(
                32,
                3,
                kernel_size=1
            ),

            nn.BatchNorm2d(3),

            nn.GELU()

        )

        # -------------------------------------------------
        # SWIN TRANSFORMER
        # -------------------------------------------------

        self.backbone = create_model(

            'swin_tiny_patch4_window7_224',

            pretrained=True,

            features_only=True,

            img_size=224

        )

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):

        x = x.contiguous()

        x = self.spectral_adapter(x)

        feat1, feat2, feat3, feat4 = self.backbone(x)

        if feat1.shape[1] != 96:
            feat1 = feat1.permute(0,3,1,2)
        
        if feat2.shape[1] != 192:
            feat2 = feat2.permute(0,3,1,2)
        
        if feat3.shape[1] != 384:
            feat3 = feat3.permute(0,3,1,2)
        
        if feat4.shape[1] != 768:
            feat4 = feat4.permute(0,3,1,2)

        return feat1, feat2, feat3, feat4
    


# =========================================================
# 🌋 ASPP
# =========================================================

class ASPP(nn.Module):

    def __init__(self, in_channels):

        super().__init__()

        self.a1 = nn.Conv2d(
            in_channels,
            256,
            1
        )

        self.a2 = nn.Conv2d(
            in_channels,
            256,
            3,
            padding=2,
            dilation=2
        )

        self.a3 = nn.Conv2d(
            in_channels,
            256,
            3,
            padding=4,
            dilation=4
        )

        self.a4 = nn.Conv2d(
            in_channels,
            256,
            3,
            padding=6,
            dilation=6
        )

        self.project = nn.Conv2d(
            1024,
            256,
            1
        )

    def forward(self, x):

        x1 = F.gelu(self.a1(x))
        x2 = F.gelu(self.a2(x))
        x3 = F.gelu(self.a3(x))
        x4 = F.gelu(self.a4(x))

        x = torch.cat([
            x1,x2,x3,x4
        ], dim=1)

        x = self.project(x)

        return x
    




# =========================================================
# 🌋 FULL SEGMENTATION MODEL
# =========================================================

class BurnSegmentationModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = SwinDinoV2Backbone()

        self.aspp = ASPP(768)

        # -------------------------------------------------
        # DECODER
        # -------------------------------------------------

        self.up1 = nn.Conv2d(
            256 + 384,
            256,
            3,
            padding=1
        )

        self.up2 = nn.Conv2d(
            256 + 192,
            128,
            3,
            padding=1
        )

        self.up3 = nn.Conv2d(
            128 + 96,
            64,
            3,
            padding=1
        )

        self.final = nn.Sequential(

            nn.Conv2d(
                64,
                32,
                3,
                padding=1
            ),

            nn.GELU(),

            nn.Dropout2d(0.25),

            nn.Conv2d(
                32,
                1,
                1
            )

        )

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):

        feat1, feat2, feat3, feat4 = self.backbone(x)

        x = self.aspp(feat4)

        # -------------------------------------------------
        # 4 → 8
        # -------------------------------------------------

        x = F.interpolate(
            x,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

        x = torch.cat([
            x,
            feat3
        ], dim=1)

        x = F.gelu(self.up1(x))

        # -------------------------------------------------
        # 8 → 16
        # -------------------------------------------------

        x = F.interpolate(
            x,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

        x = torch.cat([
            x,
            feat2
        ], dim=1)

        x = F.gelu(self.up2(x))

        # -------------------------------------------------
        # 16 → 32
        # -------------------------------------------------

        x = F.interpolate(
            x,
            scale_factor=2,
            mode='bilinear',
            align_corners=False
        )

        x = torch.cat([
            x,
            feat1
        ], dim=1)

        x = F.gelu(self.up3(x))

        # -------------------------------------------------
        # 32 → 128
        # -------------------------------------------------

        x = F.interpolate(
            x,
            scale_factor=4,
            mode='bilinear',
            align_corners=False
        )

        x = self.final(x)

        x = torch.sigmoid(x)

        return x