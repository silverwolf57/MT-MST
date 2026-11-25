"""High-resolution local motion encoder inspired by visual area MT."""

from torch import nn

from models.common import validate_channels, validate_input


class MTEncoder(nn.Module):
    """Encode local observed motion and visibility with a 5×5 receptive field."""

    def __init__(self, channels=32):
        super().__init__()
        (self.channels,) = validate_channels((channels,), 1)
        # 使用局部卷积保持空间分辨率；避免跨空间位置的归一化破坏局部感受野。
        self.local = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        validate_input(x)
        return self.local(x)