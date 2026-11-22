"""Model B: parameter-shared ConvGRU for within-field recurrent completion."""

from dataclasses import dataclass

import torch
from torch import nn

from models.common import FlowDecoder, FlowEncoder, validate_channels, validate_input


@dataclass(frozen=True)
class RecurrentOutput:
    prediction: torch.Tensor
    predictions: tuple[torch.Tensor, ...]
    hidden_states: tuple[torch.Tensor, ...]


def validate_iterations(iterations):
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")


class ConvGRUCell(nn.Module):
    """A single convolutional GRU update with spatially aligned hidden state."""

    def __init__(self, input_channels, hidden_channels):
        super().__init__()
        if min(input_channels, hidden_channels) < 1:
            raise ValueError("Channel widths must be positive")
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        combined = input_channels + hidden_channels
        self.gates = nn.Conv2d(combined, 2 * hidden_channels, 3, padding=1)
        self.candidate = nn.Conv2d(combined, hidden_channels, 3, padding=1)

    def forward(self, x, hidden=None):
        if x.ndim != 4 or x.shape[1] != self.input_channels:
            raise ValueError("Unexpected ConvGRUCell input shape")
        expected_shape = (x.shape[0], self.hidden_channels, *x.shape[-2:])
        if hidden is None:
            hidden = x.new_zeros(expected_shape)
        elif hidden.shape != expected_shape:
            raise ValueError("ConvGRUCell hidden state shape mismatch")

        # reset 门决定旧状态参与候选表征的程度；update 门控制写入的新信息比例。
        reset, update = self.gates(torch.cat((x, hidden), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.candidate(torch.cat((x, reset * hidden), dim=1)).tanh()
        return (1 - update) * hidden + update * candidate


class ConvGRUBaseline(nn.Module):
    """Encode once, iteratively refine one field, and reconstruct its full flow."""

    def __init__(self, channels=(32, 64, 96), iterations=4):
        super().__init__()
        channels = validate_channels(channels, 3)
        validate_iterations(iterations)
        self.iterations = iterations
        self.encoder = FlowEncoder(channels)
        self.cell = ConvGRUCell(channels[-1], channels[-1])
        self.decoder = FlowDecoder(channels)

    def forward(self, x, iterations=None, return_intermediates=False):
        validate_input(x)
        steps = self.iterations if iterations is None else iterations
        validate_iterations(steps)
        features = self.encoder(x)
        encoded = features[-1]
        hidden = None
        predictions, hidden_states = [], []

        # 每次循环读取同一个已编码的运动场，并调用同一组 GRU 权重。
        # 隐状态仅在本次前向传播中迭代，不跨样本或视频帧保留。
        for _ in range(steps):
            hidden = self.cell(encoded, hidden)
            if return_intermediates:
                hidden_states.append(hidden)
                predictions.append(self.decoder(hidden, features[:-1]))

        # 常规训练只解码最后一步，避免为不用的中间输出增加计算开销。
        if return_intermediates:
            return RecurrentOutput(predictions[-1], tuple(predictions), tuple(hidden_states))
        return self.decoder(hidden, features[:-1])