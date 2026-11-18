"""Pixelwise optical-flow losses shared by all comparison models."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class LossBreakdown:
    total: torch.Tensor
    visible: torch.Tensor
    occluded: torch.Tensor


def validate_flow_shapes(prediction, target, visibility_mask):
    if prediction.ndim != 4 or prediction.shape[1] != 2:
        raise ValueError("prediction must have shape [B, 2, H, W]")
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shapes")
    if visibility_mask.shape != (prediction.shape[0], 1, *prediction.shape[2:]):
        raise ValueError("visibility_mask must have shape [B, 1, H, W]")


def flow_error_map(prediction, target, kind="epe", epsilon=1e-3):
    """Compute a [B,1,H,W] loss map in pixel/frame units."""
    # 半精度相减和平方容易丢失精度，损失至少使用 float32 计算。
    dtype = torch.promote_types(prediction.dtype, target.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    delta = prediction.to(dtype) - target.to(dtype)
    if kind == "epe":
        # vector_norm 在完全匹配时具有有限、为零的反向梯度。
        return torch.linalg.vector_norm(delta, dim=1, keepdim=True)
    if kind == "mse":
        return delta.square().mean(dim=1, keepdim=True)
    if kind == "l1":
        return delta.abs().mean(dim=1, keepdim=True)
    if kind == "charbonnier":
        squared = delta.square().sum(dim=1, keepdim=True)
        return torch.sqrt(squared + epsilon ** 2) - epsilon
    raise ValueError(f"Unknown loss: {kind}")


def masked_mean(values, mask):
    # 空区域以零贡献参与训练，且保留可微计算图。
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1)


class MaskedFlowLoss(nn.Module):
    """Weighted visible and missing-region means, each normalized separately."""

    KINDS = ("epe", "mse", "l1", "charbonnier")

    def __init__(self, kind="epe", lambda_visible=1.0, lambda_occluded=2.0,
                 epsilon=1e-3):
        super().__init__()
        if kind not in self.KINDS:
            raise ValueError(f"Unknown loss: {kind}")
        if lambda_visible < 0 or lambda_occluded < 0 or epsilon <= 0:
            raise ValueError("Invalid loss weights or epsilon")
        self.kind = kind
        self.lambda_visible = lambda_visible
        self.lambda_occluded = lambda_occluded
        self.epsilon = epsilon

    def breakdown(self, prediction, target, visibility_mask):
        validate_flow_shapes(prediction, target, visibility_mask)
        errors = flow_error_map(prediction, target, self.kind, self.epsilon)
        visible = visibility_mask == 1
        occluded = ~visible
        visible_loss = masked_mean(errors, visible)
        occluded_loss = masked_mean(errors, occluded)
        total = self.lambda_visible * visible_loss + self.lambda_occluded * occluded_loss
        return LossBreakdown(total, visible_loss, occluded_loss)

    def forward(self, prediction, target, visibility_mask):
        return self.breakdown(prediction, target, visibility_mask).total