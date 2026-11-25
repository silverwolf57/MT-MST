"""Hierarchical global motion encoder inspired by visual area MST."""

from torch import nn

from models.common import ConvBlock, conv_norm_relu, validate_channels


class MSTEncoder(nn.Module):
    """Aggregate MT features at multiple scales and expand the receptive field."""

    def __init__(self, mt_channels=32, channels=(64, 96, 128)):
        super().__init__()
        (self.mt_channels,) = validate_channels((mt_channels,), 1)
        self.channels = validate_channels(channels, 3)
        # 逐级下采样整合局部运动，再用扩张卷积扩大粗尺度运动表征的感受野。
        self.stages = nn.Sequential(
            *(ConvBlock(in_width, out_width, stride=2)
              for in_width, out_width in zip(
                  (self.mt_channels, *self.channels[:-1]), self.channels))
        )
        self.context = conv_norm_relu(self.channels[-1], self.channels[-1], dilation=2)

    def forward(self, mt_features):
        if mt_features.ndim != 4 or mt_features.shape[1] != self.mt_channels:
            raise ValueError("Unexpected MST input shape")
        return self.context(self.stages(mt_features))