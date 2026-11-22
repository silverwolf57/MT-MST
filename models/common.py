"""Shared encoder-decoder blocks for masked optical flow completion."""

from math import gcd

import torch
from torch import nn
from torch.nn import functional as F


def validate_input(x):
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 2:
        raise ValueError("Expected input with shape [B, 3, H, W], H and W >= 2")


def validate_channels(channels, levels):
    channels = tuple(channels)
    if len(channels) != levels or any(
        type(channel) is not int or channel < 2 for channel in channels
    ):
        raise ValueError(f"Expected {levels} channel widths, each an integer >= 2")
    return channels


def conv_norm_relu(in_channels, out_channels, stride=1, dilation=1):
    # GroupNorm 不依赖 batch 统计量，对小 batch 的科研验证也保持一致。
    groups = gcd(8, out_channels)
    if groups == out_channels:
        groups = max(1, groups // 2)
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride,
                  padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__(
            conv_norm_relu(in_channels, out_channels, stride=stride),
            conv_norm_relu(out_channels, out_channels),
        )


class FlowEncoder(nn.Module):
    """Build multiscale feature maps, retaining fine details for the decoder."""

    def __init__(self, channels):
        super().__init__()
        self.stages = nn.ModuleList(
            ConvBlock(in_channels, out_channels, stride=1 if index == 0 else 2)
            for index, (in_channels, out_channels) in enumerate(
                zip((3, *channels[:-1]), channels))
        )

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class FlowDecoder(nn.Module):
    """Restore full spatial resolution with encoder skip connections."""

    def __init__(self, channels):
        super().__init__()
        self.stages = nn.ModuleList(
            ConvBlock(in_channels + out_channels, out_channels)
            for in_channels, out_channels in zip(channels[:0:-1], channels[-2::-1])
        )
        # 有符号的水平和垂直速度使用线性输出层，避免 ReLU 截断负速度。
        self.output = nn.Conv2d(channels[0], 2, kernel_size=3, padding=1)

    def forward(self, x, skip_features):
        for stage, skip in zip(self.stages, reversed(skip_features)):
            # 对齐编码器特征的实际尺寸，使奇数和非方形分辨率也能正确重构。
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                              align_corners=False)
            x = stage(torch.cat((x, skip), dim=1))
        return self.output(x)