"""Predictive recurrent MT–MST for masked optical flow completion."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from models.common import conv_norm_relu, validate_channels
from models.ff_mtmst import FFMTMST
from models.convgru import ConvGRUCell


@dataclass(frozen=True)
class PredictiveStep:
    """The state at k, before feedback update k or at the final reconstruction."""
    mt_features: torch.Tensor
    mst_features: torch.Tensor
    global_prediction: torch.Tensor
    prediction_error: torch.Tensor
    reconstruction: torch.Tensor


@dataclass(frozen=True)
class PredictiveOutput:
    prediction: torch.Tensor
    global_prediction: torch.Tensor
    prediction_error: torch.Tensor
    mt_features: torch.Tensor
    mst_features: torch.Tensor
    steps: tuple[PredictiveStep, ...]


def validate_iterations(iterations):
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")


def visible_prediction_error(observed_flow, prediction, visibility_mask):
    """Compute e=M*(Y-P) using only observed motion, with a binary mask."""
    # 仅可见位置提供观测误差；遮挡位置的零填充值不作为真实速度监督。
    return visibility_mask * (observed_flow - prediction)


class FeedbackUpdate(nn.Module):
    """Shared, bounded top-down residual update of the MT representation."""

    def __init__(self, mt_channels=32, scale=0.25):
        super().__init__()
        (self.mt_channels,) = validate_channels((mt_channels,), 1)
        if not math.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError("feedback scale must be finite and in (0, 1]")
        self.scale = float(scale)
        # 两份 MT 特征加 P、e 和 M：默认 32+32+2+2+1=69 个输入通道。
        self.features = conv_norm_relu(2 * mt_channels + 5, mt_channels)
        self.residual = nn.Conv2d(mt_channels, mt_channels, 3, padding=1)
        # 小权重初始化使早期预测循环接近前馈网络，同时保留反馈分支的梯度。
        nn.init.normal_(self.residual.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.residual.bias)

    def forward(self, mt_features, initial_mt, prediction, error, visibility_mask):
        inputs = torch.cat((mt_features, initial_mt, prediction, error, visibility_mask), dim=1)
        # tanh 约束每步残差幅值，防止多次反馈导致特征幅值快速累积。
        return self.scale * self.residual(self.features(inputs)).tanh()


class LocalMST(nn.Sequential):
    """Pointwise control replacing global integration while preserving the 8x8 grid."""

    def __init__(self, mt_channels, mst_channels):
        layers = []
        for input_width, output_width in zip((mt_channels, *mst_channels[:-1]), mst_channels):
            # 逐点投影与步长采样保留接口，避免跨空间位置的 MST 整合和归一化。
            layers.extend((nn.Conv2d(input_width, output_width, 1, stride=2), nn.ReLU(inplace=True)))
        super().__init__(*layers)


class PRMTMST(FFMTMST):
    """Model D: shared MT–MST hierarchy with explicit recurrent prediction error."""

    def __init__(self, mt_channels=32, mst_channels=(64, 96, 128), fusion_channels=32,
                 iterations=4, feedback_scale=0.25, ablation="full"):
        super().__init__(mt_channels, mst_channels, fusion_channels)
        validate_iterations(iterations)
        self.iterations = iterations
        if ablation not in ("full", "no_error", "local_mst", "generic_update"):
            raise ValueError(f"Unknown ablation: {ablation}")
        self.ablation = ablation
        if ablation == "local_mst":
            self.mst = LocalMST(mt_channels, tuple(mst_channels))
        self.feedback = (ConvGRUCell(mt_channels, mt_channels) if ablation == "generic_update"
                         else FeedbackUpdate(mt_channels, feedback_scale))

    def forward(self, x, iterations=None, return_intermediates=False):
        steps = self.iterations if iterations is None else iterations
        validate_iterations(steps)

        # m(0) 由同一份遮挡观测生成，之后所有循环都使用相同的输入和共享权重。
        initial_mt = self.mt(x)
        mt_features = initial_mt
        observed_flow, visibility_mask = x[:, :2], x[:, 2:3]
        output_size = initial_mt.shape[-2:]
        history = []

        for _ in range(steps):
            if self.ablation == "generic_update" and not return_intermediates:
                mt_features = self.feedback(initial_mt, mt_features)
                continue
            mst_features = self.mst(mt_features)
            global_features, prediction = self.decoder.predict_global(mst_features, output_size)
            error = visible_prediction_error(observed_flow, prediction, visibility_mask)
            if return_intermediates:
                reconstruction = self.decoder.fuse(mt_features, global_features, prediction)
                history.append(PredictiveStep(mt_features, mst_features, prediction,
                                              error, reconstruction))

            # MST 预测及显式误差共同驱动 MT 残差更新；不跨步或跨样本保存外部状态。
            if self.ablation == "generic_update":
                mt_features = self.feedback(initial_mt, mt_features)
            else:
                # no_error 保留反馈通道与参数预算，仅将显式误差输入置零。
                feedback_error = torch.zeros_like(error) if self.ablation == "no_error" else error
                mt_features = mt_features + self.feedback(
                    mt_features, initial_mt, prediction, feedback_error, visibility_mask)

        # K 次更新后必须重新使用 m(K) 计算 MST，最后一步反馈才能影响最终输出。
        mst_features = self.mst(mt_features)
        global_features, global_prediction = self.decoder.predict_global(mst_features, output_size)
        prediction = self.decoder.fuse(mt_features, global_features, global_prediction)
        if return_intermediates:
            error = visible_prediction_error(observed_flow, global_prediction, visibility_mask)
            history.append(PredictiveStep(mt_features, mst_features, global_prediction,
                                          error, prediction))
            return PredictiveOutput(prediction, global_prediction, error, mt_features,
                                    mst_features, tuple(history))
        return prediction