"""Shared train/validation epoch loop for all optical flow models."""

import math

import torch
from torch.nn.utils import clip_grad_norm_

from utils.metrics import FlowMetricAccumulator


class EpochLossAccumulator:
    def __init__(self, criterion):
        self.criterion = criterion
        self.visible_sum = self.occluded_sum = 0.0
        self.visible_count = self.occluded_count = 0

    def update(self, breakdown, mask):
        visible = int((mask == 1).sum().item())
        occluded = mask.numel() - visible
        self.visible_sum += breakdown.visible.detach().item() * visible
        self.occluded_sum += breakdown.occluded.detach().item() * occluded
        self.visible_count += visible
        self.occluded_count += occluded

    def compute(self):
        # 按区域像素数累加，避免最后一个小 batch 或不同遮挡率导致日志平均偏差。
        visible = self.visible_sum / max(self.visible_count, 1)
        occluded = self.occluded_sum / max(self.occluded_count, 1)
        return {"loss": self.criterion.lambda_visible * visible + self.criterion.lambda_occluded * occluded,
                "visible_loss": visible, "occluded_loss": occluded}


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None,
              amp=False, gradient_clip=1.0):
    training = optimizer is not None
    if training and scaler is None:
        raise ValueError("Training requires a GradScaler (enabled or disabled)")
    model.train(training)
    losses = EpochLossAccumulator(criterion)
    metrics = FlowMetricAccumulator()
    optimizer_steps = skipped_steps = 0
    for batch in loader:
        # 真值只进入损失和评价；四种模型收到完全相同的三通道遮挡观测。
        x, target, mask = (batch[key].to(device, non_blocking=device.type == "cuda")
                          for key in ("input", "full_flow", "visibility_mask"))
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                prediction = model(x)
                breakdown = criterion.breakdown(prediction, target, mask)
            if not torch.isfinite(breakdown.total):
                raise FloatingPointError("Nonfinite loss")
            if training:
                scaler.scale(breakdown.total).backward()
                # AMP 必须先解除梯度缩放再裁剪；GradScaler 在溢出时跳过优化器更新。
                scaler.unscale_(optimizer)
                max_norm = gradient_clip if gradient_clip > 0 else math.inf
                clip_grad_norm_(model.parameters(), max_norm,
                                error_if_nonfinite=not scaler.is_enabled())
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < previous_scale:
                    skipped_steps += 1
                else:
                    optimizer_steps += 1
        losses.update(breakdown, mask)
        metrics.update(prediction.detach(), target, mask)
    result = {**losses.compute(), **metrics.compute(), **{
        f"{name}_pixels": count for name, count in metrics.counts().items()
    }}
    if training:
        result.update(optimizer_steps=optimizer_steps, skipped_steps=skipped_steps)
    return result


def selection_score(validation):
    # 仅当整个验证集确实没有遮挡像素时退回 Overall EPE；NaN 不是零误差。
    key = "overall_epe" if validation["occluded_epe_pixels"] == 0 else "occluded_epe"
    score = validation[key]
    if not math.isfinite(score):
        raise FloatingPointError(f"Nonfinite validation selection metric: {key}")
    return key, score


def create_scheduler(optimizer, config):
    if config["kind"] == "none":
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config["factor"], patience=config["patience"],
        min_lr=config["min_lr"])