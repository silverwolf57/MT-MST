"""Model A: multiscale feedforward convolutional baseline."""

from torch import nn

from models.common import FlowDecoder, FlowEncoder, conv_norm_relu, validate_channels, validate_input


class CNNBaseline(nn.Module):
    """Map masked flow and visibility mask to a complete two-channel field."""

    def __init__(self, channels=(32, 64, 96, 128)):
        super().__init__()
        channels = validate_channels(channels, 4)
        self.encoder = FlowEncoder(channels)
        # 瓶颈扩张卷积扩大感受野，避免前馈基线只能依赖局部邻域。
        self.context = conv_norm_relu(channels[-1], channels[-1], dilation=2)
        self.decoder = FlowDecoder(channels)

    def forward(self, x):
        validate_input(x)
        features = self.encoder(x)
        context = self.context(features[-1])
        return self.decoder(context, features[:-1])