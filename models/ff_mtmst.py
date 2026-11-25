"""Feedforward MT–MST motion completion and shared reconstruction decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from models.common import ConvBlock, validate_channels
from models.mt import MTEncoder
from models.mst import MSTEncoder


@dataclass(frozen=True)
class MTMSTOutput:
    prediction: torch.Tensor
    global_prediction: torch.Tensor
    mt_features: torch.Tensor
    mst_features: torch.Tensor


class MotionDecoder(nn.Module):
    """Predict globally from MST and refine using a high-resolution MT feature."""

    def __init__(self, mt_channels=32, mst_channels=128, fusion_channels=32):
        super().__init__()
        validate_channels((mt_channels, mst_channels, fusion_channels), 3)
        self.global_projection = nn.Sequential(
            nn.Conv2d(mst_channels, fusion_channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.global_head = nn.Conv2d(fusion_channels, 2, kernel_size=3, padding=1)
        self.fusion = ConvBlock(mt_channels + fusion_channels, fusion_channels)
        self.residual_head = nn.Conv2d(fusion_channels, 2, kernel_size=3, padding=1)

    def predict_global(self, mst_features, output_size):
        """Obtain full-resolution global features and a two-channel prediction."""
        projected = self.global_projection(mst_features)
        # 粗尺度 MST 表征投影并上采样到 MT 尺寸，供全局预测及后续反馈共用。
        global_features = F.interpolate(projected, size=output_size,
                                        mode="bilinear", align_corners=False)
        global_prediction = self.global_head(global_features)
        return global_features, global_prediction

    def fuse(self, mt_features, global_features, global_prediction):
        # MT 提供空间细节，MST 提供全局结构；全局预测也通过最终损失获得梯度。
        fused = self.fusion(torch.cat((mt_features, global_features), dim=1))
        return global_prediction + self.residual_head(fused)

    def forward(self, mt_features, mst_features, return_global=False):
        global_features, global_prediction = self.predict_global(
            mst_features, mt_features.shape[-2:])
        prediction = self.fuse(mt_features, global_features, global_prediction)
        return (prediction, global_prediction) if return_global else prediction


class FFMTMST(nn.Module):
    """Model C: hierarchical MT–MST completion with one feedforward pass."""

    def __init__(self, mt_channels=32, mst_channels=(64, 96, 128), fusion_channels=32):
        super().__init__()
        self.mt = MTEncoder(mt_channels)
        self.mst = MSTEncoder(mt_channels, mst_channels)
        self.decoder = MotionDecoder(mt_channels, self.mst.channels[-1], fusion_channels)

    def forward(self, x, return_intermediates=False):
        # 前馈结构只执行一次 MT 编码、MST 整合和融合解码，便于后续隔离反馈贡献。
        mt_features = self.mt(x)
        mst_features = self.mst(mt_features)
        if return_intermediates:
            prediction, global_prediction = self.decoder(
                mt_features, mst_features, return_global=True)
            return MTMSTOutput(prediction, global_prediction, mt_features, mst_features)
        return self.decoder(mt_features, mst_features)